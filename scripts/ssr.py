#!/usr/bin/env python3
"""
ssr.py - Semantic Similarity Rating (SSR) for synthetic consumer panels.

Implements the elicitation method of Maier et al. 2025, "LLMs Reproduce Human
Purchase Intent via Semantic Similarity Elicitation of Likert Ratings"
(arXiv:2510.08338): a free-text answer is mapped to a probability mass function
(pmf) over a 5-point Likert scale by its embedding similarity to anchor
statements, one per scale point, averaged across several anchor sets.

    per set i:   p_i(r) = [g(r) - g_min + eps*[r == argmin]] / sum_r(...)
    response:    p(r)   = mean_i p_i(r)          then optional  p^(1/T), renormalised
    survey:      P(r)   = mean over respondents of p(r)
    mean score:  sum_r r * P(r)

Only numpy is required. Embedding backends are optional:
  --backend openai   OpenAI text-embedding-3-small (the paper's encoder; needs `openai` + OPENAI_API_KEY)
  --backend st       sentence-transformers, local and free (needs `sentence-transformers`); default
                     BAAI/bge-base-en-v1.5. Avoid all-MiniLM-L6-v2: it barely separates "would buy" from
                     "would not buy" and failed the anchor check in testing.
  --backend judged   no embeddings: similarities judged by Claude and supplied via --sims (see references/prompts.md)

Subcommands
  score           responses.jsonl -> scored.jsonl (adds sims, pmf, expected score)
  summarize       scored.jsonl -> report.json + report.md (distributions, CIs, ranking, segments)
  validate        compare scored synthetic data with real human survey data (KS similarity,
                  correlation attainment) and optionally tune temperature / epsilon
  anchors-check   test that an anchor file separates the five scale points with your encoder
  selftest        offline checks of the maths

Run `python ssr.py <subcommand> -h` for options. Python 3.9+.
"""

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import defaultdict

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("ssr.py needs numpy: pip install numpy")

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ANCHORS = os.path.join(HERE, "..", "assets", "anchors.json")
POINTS = np.arange(1, 6, dtype=float)
ST_DEFAULT = "BAAI/bge-base-en-v1.5"

# Attributes the paper found LLM personas reproduce poorly (sec. 4.3 and limitations).
LOW_TRUST_ATTRIBUTES = {"gender", "sex", "region", "location", "dwelling_region", "ethnicity", "race", "state", "city"}


# --------------------------------------------------------------------------- io

def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                sys.exit("%s line %d is not valid JSON: %s" % (path, n, e))
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_anchors(path, question):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    qs = data.get("questions", data)
    if question not in qs:
        sys.exit("question '%s' not in %s (have: %s)" % (question, path, ", ".join(sorted(qs))))
    sets = qs[question]["sets"]
    for name, stmts in sets.items():
        if len(stmts) != 5:
            sys.exit("anchor set '%s' for '%s' must have exactly 5 statements" % (name, question))
    return sets


def response_key(row, i):
    return str(row.get("id") or row.get("response_id") or "%s|%s|%s|%s" % (
        row.get("respondent_id", i), row.get("concept_id", ""), row.get("question", ""), row.get("sample", 0)))


# --------------------------------------------------------------------------- maths

def similarities_to_pmf(sims, epsilon=0.0):
    """Eq. 8 of the paper for one anchor set. sims: length-5 array of similarities."""
    s = np.asarray(sims, dtype=float)
    lo = int(np.argmin(s))
    num = s - s[lo]
    if epsilon > 0:
        num[lo] += epsilon
    den = num.sum()
    if not np.isfinite(den) or den <= 0:  # all similarities equal: no information
        return np.full(5, 0.2)
    return num / den


def apply_temperature(pmf, temperature):
    """Eq. 9. T=1 is the identity; T<1 sharpens, T>1 flattens; T=0 -> one-hot argmax."""
    p = np.asarray(pmf, dtype=float)
    if temperature == 1.0:
        return p
    if temperature == 0.0:
        if np.allclose(p, p[0]):
            return p
        out = np.zeros(5)
        out[int(np.argmax(p))] = 1.0
        return out
    q = np.power(np.clip(p, 0, None), 1.0 / temperature)
    s = q.sum()
    return q / s if s > 0 else np.full(5, 0.2)


def sims_to_response_pmf(sims_by_set, epsilon=0.0, temperature=1.0, use_sets=None):
    names = [n for n in sims_by_set if (use_sets is None or n in use_sets)]
    if not names:
        raise ValueError("no anchor sets to score against")
    pmfs = [similarities_to_pmf(sims_by_set[n], epsilon) for n in names]
    return apply_temperature(np.mean(pmfs, axis=0), temperature)


def expected(p):
    return float(np.dot(POINTS, p))


def cdf(p):
    return np.cumsum(p)


def ks_similarity(p, q):
    """Eq. 3: 1 - max |F_p(r) - F_q(r)| over the five points."""
    return float(1.0 - np.max(np.abs(cdf(p) - cdf(q))))


def cosine(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a.dot(b) / d) if d else 0.0


def pearson(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def pct(a, q):
    return float(np.percentile(a, q))


# --------------------------------------------------------------------------- embeddings

def embed(texts, backend, model=None, batch=256):
    texts = [t if t.strip() else "(no answer)" for t in texts]
    if backend == "openai":
        try:
            from openai import OpenAI
        except ImportError:
            sys.exit("backend 'openai' needs: pip install openai  (and OPENAI_API_KEY set)")
        client = OpenAI()
        model = model or "text-embedding-3-small"
        out = []
        for i in range(0, len(texts), batch):
            resp = client.embeddings.create(model=model, input=texts[i:i + batch])
            out.extend(d.embedding for d in resp.data)
        vecs = np.asarray(out, dtype=float)
    elif backend == "st":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            sys.exit("backend 'st' needs: pip install sentence-transformers")
        m = SentenceTransformer(model or ST_DEFAULT)
        vecs = np.asarray(m.encode(texts, batch_size=64, show_progress_bar=False), dtype=float)
    else:
        sys.exit("embedding backend must be 'openai' or 'st' (got %r)" % backend)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def embedding_sims(texts, anchor_sets, backend, model):
    """Return list (per text) of {set_name: [5 cosine similarities]}."""
    names = list(anchor_sets)
    flat = [s for n in names for s in anchor_sets[n]]
    uniq = sorted(set(texts))
    vecs = embed(flat + uniq, backend, model)
    a_vecs, t_vecs = vecs[:len(flat)], vecs[len(flat):]
    index = {t: i for i, t in enumerate(uniq)}
    sim = t_vecs.dot(a_vecs.T)  # (n_unique, 5 * n_sets)
    out = []
    for t in texts:
        row = sim[index[t]]
        out.append({n: [round(float(v), 6) for v in row[k * 5:(k + 1) * 5]] for k, n in enumerate(names)})
    return out


# --------------------------------------------------------------------------- score

UNSCORED = {"open_ended", "likes", "dislikes", "comments"}


def cmd_score(a):
    allrows = read_jsonl(a.responses)
    allrows = [r for r in allrows if r.get("question", "purchase_intent") not in UNSCORED and str(r.get("text", "")).strip()]
    questions = [a.question] if a.question else sorted({r.get("question", "purchase_intent") for r in allrows})
    if not allrows or not questions:
        sys.exit("no scoreable responses (open-ended answers and empty texts are skipped)")
    out = []
    for q in questions:
        rows = [r for r in allrows if r.get("question", "purchase_intent") == q]
        if rows:
            out += score_question(a, q, rows)
    write_jsonl(a.out, out)


def score_question(a, question, rows):
    keys = [response_key(r, i) for i, r in enumerate(rows)]
    texts = [str(r.get("text", "")) for r in rows]

    if a.backend == "judged":
        if not a.sims:
            sys.exit("--backend judged needs --sims <file.jsonl> with {\"id\": ..., \"sims\": {set: [5 numbers]}} per response")
        given = {str(r["id"]): r["sims"] for r in read_jsonl(a.sims)}
        missing = [k for k in keys if k not in given]
        if missing:
            sys.exit("%d responses have no judged similarities, e.g. %s" % (len(missing), missing[:3]))
        sims = [given[k] for k in keys]
        anchor_names = sorted({n for s in sims for n in s})
    else:
        anchor_sets = load_anchors(a.anchors, question)
        if a.sets:
            keep = a.sets.split(",")
            anchor_sets = {k: v for k, v in anchor_sets.items() if k in keep}
        sims = embedding_sims(texts, anchor_sets, a.backend, a.model)
        anchor_names = list(anchor_sets)

    out = []
    for r, k, s in zip(rows, keys, sims):
        p = sims_to_response_pmf(s, a.epsilon, a.temperature)
        r = dict(r)
        r.update({
            "id": k, "question": question, "sims": s,
            "pmf": [round(float(x), 6) for x in p],
            "expected": round(expected(p), 4),
            "scoring": {"backend": a.backend, "model": a.model or ("text-embedding-3-small" if a.backend == "openai" else
                        ST_DEFAULT if a.backend == "st" else "claude-judged"),
                        "epsilon": a.epsilon, "temperature": a.temperature, "anchor_sets": anchor_names},
        })
        out.append(r)
    allp = np.mean([r["pmf"] for r in out], axis=0)
    print("scored %d responses (%s) -> %s" % (len(out), question, a.out))
    print("  pooled distribution 1..5: %s   mean %.2f" % (" ".join("%.2f" % x for x in allp), expected(allp)))
    return out


# --------------------------------------------------------------------------- summarize

def respondent_pmfs(rows):
    """Average a respondent's repeated samples into one pmf (the respondent is the unit)."""
    by = defaultdict(list)
    meta = {}
    for r in rows:
        rid = str(r.get("respondent_id", r["id"]))
        by[rid].append(r["pmf"])
        meta[rid] = r.get("persona") or {}
    return {rid: np.mean(v, axis=0) for rid, v in by.items()}, meta


def describe(pmfs, boots, rng):
    arr = np.asarray(list(pmfs.values()))
    n = len(arr)
    dist = arr.mean(axis=0)
    res = {
        "n": n,
        "distribution": [round(float(x), 4) for x in dist],
        "mean": round(expected(dist), 3),
        "top2box": round(float(dist[3] + dist[4]), 4),
        "top_box": round(float(dist[4]), 4),
        "bottom2box": round(float(dist[0] + dist[1]), 4),
    }
    if n >= 2 and boots:
        means, t2b = [], []
        for _ in range(boots):
            idx = rng.integers(0, n, n)
            d = arr[idx].mean(axis=0)
            means.append(expected(d))
            t2b.append(d[3] + d[4])
        res["mean_ci95"] = [round(pct(means, 2.5), 3), round(pct(means, 97.5), 3)]
        res["top2box_ci95"] = [round(pct(t2b, 2.5), 4), round(pct(t2b, 97.5), 4)]
    return res


def bar(dist, width=20):
    return " ".join("%d:%s" % (i + 1, "#" * int(round(x * width))) for i, x in enumerate(dist))


def flatten_persona(p, prefix=""):
    out = {}
    for k, v in (p or {}).items():
        if isinstance(v, dict):
            out.update(flatten_persona(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


def cmd_summarize(a):
    rows = read_jsonl(a.scored)
    rng = np.random.default_rng(a.seed)
    questions = sorted({r.get("question", "purchase_intent") for r in rows})
    by_fields = [f for f in (a.by.split(",") if a.by else []) if f]
    report = {"source": a.scored, "questions": {}}
    md = ["# Synthetic panel results", ""]
    scoring = rows[0].get("scoring", {})
    md.append("Scoring: SSR, backend `%s` (%s), anchor sets: %s, epsilon %s, temperature %s." % (
        scoring.get("backend"), scoring.get("model"), len(scoring.get("anchor_sets", [])),
        scoring.get("epsilon"), scoring.get("temperature")))
    md.append("")

    for q in questions:
        qrows = [r for r in rows if r.get("question", "purchase_intent") == q]
        concepts = sorted({str(r.get("concept_id", "concept")) for r in qrows})
        qrep = {"concepts": {}, "ranking": [], "segments": {}}
        per_concept_pmfs = {}
        md += ["## %s" % q, "", "| Concept | n | Mean (95% CI) | Top-2-box (95% CI) | Distribution 1..5 |", "|---|---|---|---|---|"]
        for c in concepts:
            crow = [r for r in qrows if str(r.get("concept_id", "concept")) == c]
            pm, meta = respondent_pmfs(crow)
            per_concept_pmfs[c] = (pm, meta)
            d = describe(pm, a.boots, rng)
            qrep["concepts"][c] = d
            ci = d.get("mean_ci95", [float("nan")] * 2)
            tci = d.get("top2box_ci95", [float("nan")] * 2)
            md.append("| %s | %d | %.2f (%.2f-%.2f) | %.0f%% (%.0f-%.0f%%) | %s |" % (
                c, d["n"], d["mean"], ci[0], ci[1], 100 * d["top2box"], 100 * tci[0], 100 * tci[1],
                " / ".join("%.0f%%" % (100 * x) for x in d["distribution"])))
        md.append("")

        # Ranking with bootstrap probability of being best and pairwise P(A > B).
        if len(concepts) > 1 and a.boots:
            arrs = {c: np.asarray(list(per_concept_pmfs[c][0].values())) for c in concepts}
            draws = {c: [] for c in concepts}
            for _ in range(a.boots):
                for c in concepts:
                    arr = arrs[c]
                    idx = rng.integers(0, len(arr), len(arr))
                    draws[c].append(expected(arr[idx].mean(axis=0)))
            M = np.asarray([draws[c] for c in concepts])  # concepts x boots
            best = np.bincount(M.argmax(axis=0), minlength=len(concepts)) / a.boots
            order = sorted(range(len(concepts)), key=lambda i: -qrep["concepts"][concepts[i]]["mean"])
            md += ["Ranking (probability each concept is truly the best, from %d bootstrap draws):" % a.boots, ""]
            for rank, i in enumerate(order, 1):
                c = concepts[i]
                qrep["ranking"].append({"rank": rank, "concept": c, "mean": qrep["concepts"][c]["mean"], "p_best": round(float(best[i]), 3)})
                md.append("%d. **%s** mean %.2f, P(best) %.0f%%" % (rank, c, qrep["concepts"][c]["mean"], 100 * best[i]))
            pair = {}
            for i in range(len(concepts)):
                for j in range(len(concepts)):
                    if i != j:
                        pair["%s>%s" % (concepts[i], concepts[j])] = round(float((M[i] > M[j]).mean()), 3)
            qrep["pairwise_p_greater"] = pair
            if len(order) >= 2:
                i, j = order[0], order[1]
                p = (M[i] > M[j]).mean()
                verdict = "clear" if p >= 0.95 else "probable" if p >= 0.8 else "not separable"
                md += ["", "Top vs runner-up: P(%s > %s) = %.0f%% (%s)." % (concepts[i], concepts[j], 100 * p, verdict)]
            md.append("")

        # Segments.
        for field in by_fields:
            seg_md = ["### By %s" % field, ""]
            if field.split(".")[-1].lower() in LOW_TRUST_ATTRIBUTES:
                seg_md += ["> Low-trust attribute: the source paper found synthetic personas did not reliably reproduce differences by gender, region or ethnicity. Treat this breakdown as a hypothesis, not a finding.", ""]
            seg_md += ["| Concept | %s | n | Mean (95%% CI) | Top-2-box |" % field, "|---|---|---|---|---|"]
            qrep["segments"][field] = {}
            for c in concepts:
                pm, meta = per_concept_pmfs[c]
                groups = defaultdict(dict)
                for rid, p in pm.items():
                    val = flatten_persona(meta.get(rid)).get(field, "(missing)")
                    groups[str(val)][rid] = p
                qrep["segments"][field][c] = {}
                for val in sorted(groups):
                    d = describe(groups[val], a.boots, rng)
                    qrep["segments"][field][c][val] = d
                    ci = d.get("mean_ci95", [float("nan")] * 2)
                    flag = " (small n)" if d["n"] < 30 else ""
                    seg_md.append("| %s | %s | %d%s | %.2f (%.2f-%.2f) | %.0f%% |" % (
                        c, val, d["n"], flag, d["mean"], ci[0], ci[1], 100 * d["top2box"]))
            md += seg_md + [""]
        report["questions"][q] = qrep

    md += ["---", "", "Synthetic respondents simulated by an LLM and scored with Semantic Similarity Rating "
           "(Maier et al. 2025). These are model estimates, not human survey data: use them to screen and rank "
           "concepts and to generate hypotheses, then confirm decisions with real customers."]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(a.md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nwrote %s and %s" % (a.out, a.md))


# --------------------------------------------------------------------------- validate

def load_human(path):
    """CSV with either (concept_id, rating) per respondent, or (concept_id, p1..p5[, n]) aggregates."""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("human file is empty")
    cols = set(rows[0])
    ratings, dists = defaultdict(list), {}
    if "rating" in cols:
        for r in rows:
            try:
                v = int(float(r["rating"]))
            except ValueError:
                continue
            if 1 <= v <= 5:
                ratings[str(r["concept_id"])].append(v)
        for c, v in ratings.items():
            dists[c] = np.bincount(v, minlength=6)[1:] / len(v)
    elif {"p1", "p2", "p3", "p4", "p5"} <= cols:
        for r in rows:
            p = np.asarray([float(r["p%d" % i]) for i in range(1, 6)])
            dists[str(r["concept_id"])] = p / p.sum()
    else:
        sys.exit("human CSV needs columns concept_id + rating, or concept_id + p1..p5")
    return ratings, dists


def synthetic_by_concept(rows, epsilon, temperature, use_sets=None):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        p = sims_to_response_pmf(r["sims"], epsilon, temperature, use_sets)
        by[str(r.get("concept_id", "concept"))][str(r.get("respondent_id", r["id"]))].append(p)
    return {c: np.asarray([np.mean(v, axis=0) for v in resp.values()]) for c, resp in by.items()}


def evaluate(syn, ratings, dists, iters, rng):
    common = sorted(set(syn) & set(dists))
    ks = [ks_similarity(syn[c].mean(axis=0), dists[c]) for c in common]
    syn_means = [expected(syn[c].mean(axis=0)) for c in common]
    hum_means = [expected(dists[c]) for c in common]
    res = {"concepts": len(common), "K_xy": float(np.mean(ks)) if ks else float("nan"),
           "R_xy_full": pearson(hum_means, syn_means),
           "per_concept": {c: {"ks_sim": round(k, 3), "human_mean": round(h, 3), "synthetic_mean": round(s, 3)}
                           for c, k, h, s in zip(common, ks, hum_means, syn_means)}}
    usable = [c for c in common if len(ratings.get(c, [])) >= 4]
    if len(usable) >= 3 and iters:
        rxx, rxy = [], []
        for _ in range(iters):
            ht, hc, st = [], [], []
            for c in usable:
                v = np.asarray(ratings[c])
                perm = rng.permutation(len(v))
                half = len(v) // 2
                t, ctl = v[perm[:half]], v[perm[half:]]
                ht.append(t.mean())
                hc.append(ctl.mean())
                arr = syn[c]
                idx = rng.integers(0, len(arr), max(half, 1))
                st.append(expected(arr[idx].mean(axis=0)))
            a1, a2 = pearson(ht, hc), pearson(ht, st)
            if not (math.isnan(a1) or math.isnan(a2)):
                rxx.append(a1)
                rxy.append(a2)
        if rxx:
            res["R_xx_test_retest"] = float(np.mean(rxx))
            res["R_xy_split"] = float(np.mean(rxy))
            res["correlation_attainment"] = float(np.mean(rxy) / np.mean(rxx)) if np.mean(rxx) > 0 else float("nan")
    return res


def cmd_validate(a):
    rows = read_jsonl(a.scored)
    if a.question:
        rows = [r for r in rows if r.get("question") == a.question]
    ratings, dists = load_human(a.human)
    rng = np.random.default_rng(a.seed)
    base = evaluate(synthetic_by_concept(rows, a.epsilon, a.temperature), ratings, dists, a.iters, rng)
    out = {"settings": {"epsilon": a.epsilon, "temperature": a.temperature}, "result": base}
    print("Concepts matched: %d" % base["concepts"])
    print("Distribution similarity K (mean KS sim, 1 = identical): %.3f   [paper: SSR ~0.80-0.88, direct rating 0.26-0.39]" % base["K_xy"])
    print("Pearson r of concept means (all respondents): %.3f" % base["R_xy_full"])
    if "correlation_attainment" in base:
        print("Human test-retest ceiling R_xx: %.3f   synthetic R_xy: %.3f" % (base["R_xx_test_retest"], base["R_xy_split"]))
        print("Correlation attainment rho: %.0f%%   [paper: SSR ~90%%, direct rating ~80%%]" % (100 * base["correlation_attainment"]))
    else:
        print("(correlation attainment needs per-respondent human ratings for >= 3 concepts)")
    if base["concepts"] < 8:
        print("Warning: fewer than 8 concepts; correlations are unstable at this size.")

    if a.tune:
        temps = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0]
        epss = [0.0, 0.02, 0.05, 0.1, 0.2]
        grid = []
        for T in temps:
            for e in epss:
                r = evaluate(synthetic_by_concept(rows, e, T), ratings, dists, max(200, a.iters // 5), rng)
                score = r["K_xy"] + (r.get("correlation_attainment", r["R_xy_full"]) or 0)
                grid.append({"temperature": T, "epsilon": e, "K_xy": r["K_xy"],
                             "rho": r.get("correlation_attainment"), "R_xy": r["R_xy_full"], "objective": score})
        grid.sort(key=lambda g: -g["objective"])
        out["tuning_grid"] = grid
        b = grid[0]
        print("\nBest settings on this data: temperature %.2f, epsilon %.2f (K %.3f, rho %s)" % (
            b["temperature"], b["epsilon"], b["K_xy"], "%.0f%%" % (100 * b["rho"]) if b["rho"] is not None else "n/a"))
        print("Tuned on the same concepts it is scored on, so this is optimistic. Confirm on held-out concepts before relying on it.")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote %s" % a.out)


# --------------------------------------------------------------------------- anchors-check

def cmd_anchors_check(a):
    sets = load_anchors(a.anchors, a.question)
    names = list(sets)
    if len(names) < 2:
        sys.exit("need at least 2 anchor sets to cross-check")
    probes = [s for n in names for s in sets[n]]
    truth = [i + 1 for n in names for i in range(5)]
    owner = [n for n in names for _ in range(5)]
    sims = embedding_sims(probes, sets, a.backend, a.model)
    hits, by_point = 0, defaultdict(list)
    print("Each anchor statement is scored against the OTHER sets; it should land on its own point.\n")
    for text, t, own, s in zip(probes, truth, owner, sims):
        others = {k: v for k, v in s.items() if k != own}
        p = sims_to_response_pmf(others)
        e = expected(p)
        top = int(np.argmax(p)) + 1
        hits += top == t
        by_point[t].append(e)
        mark = "ok " if top == t else "MISS"
        print("%s point %d -> argmax %d, expected %.2f  %s" % (mark, t, top, e, text))
    print("\nArgmax accuracy: %d/%d" % (hits, len(probes)))
    means = [float(np.mean(by_point[i])) for i in range(1, 6)]
    print("Mean expected score by true point: " + "  ".join("%d:%.2f" % (i + 1, m) for i, m in enumerate(means)))
    mono = all(means[i] < means[i + 1] for i in range(4))
    spread = means[4] - means[0]
    acc = hits / float(len(probes))
    print("Monotonic: %s   spread (point5 - point1): %.2f" % ("yes" if mono else "NO", spread))
    # SSR pmfs are deliberately broad, so expected scores of even clear anchors sit well inside 1..5.
    # Reference points from testing: bge-base on the bundled purchase-intent sets gives 73% accuracy,
    # spread ~2.0; all-MiniLM-L6-v2 gives 43%, non-monotonic, spread ~0.7 (unusable).
    if mono and acc >= 0.5 and spread >= 1.0:
        print("Verdict: usable. Also score 10 hand-written answers of known stance and check their order.")
    else:
        print("Verdict: weak. Rewrite the statements that miss, make neighbouring points more distinct, or use a stronger encoder.")


# --------------------------------------------------------------------------- selftest

def cmd_selftest(_):
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name)
        ok = ok and cond

    p = similarities_to_pmf([0.50, 0.55, 0.60, 0.70, 0.80])
    check("pmf sums to 1", abs(p.sum() - 1) < 1e-9)
    check("min-similarity point gets 0 when eps=0", p[0] == 0)
    check("monotone similarities give monotone pmf", all(p[i] <= p[i + 1] for i in range(4)))
    check("expected score is high for high-end similarity", expected(p) > 3.5)
    pe = similarities_to_pmf([0.50, 0.55, 0.60, 0.70, 0.80], epsilon=0.1)
    check("eps puts mass on the minimum point", pe[0] > 0 and abs(pe.sum() - 1) < 1e-9)
    check("flat similarities -> uniform", np.allclose(similarities_to_pmf([0.7] * 5), 0.2))
    # Affine invariance: (1+cos)/2 as in the reference package gives the same pmf as raw cosine.
    raw = np.asarray([0.31, 0.42, 0.40, 0.55, 0.61])
    check("affine-invariant to (1+cos)/2", np.allclose(similarities_to_pmf(raw), similarities_to_pmf((1 + raw) / 2)))
    sharp = apply_temperature(p, 0.5)
    check("T<1 sharpens", sharp.max() > p.max())
    flat = apply_temperature(p, 2.0)
    check("T>1 flattens", flat.max() < p.max())
    check("T=0 is one-hot", apply_temperature(p, 0.0).max() == 1.0)
    check("KS identical = 1", abs(ks_similarity(p, p) - 1) < 1e-12)
    check("KS opposite = 0", abs(ks_similarity([1, 0, 0, 0, 0], [0, 0, 0, 0, 1])) < 1e-12)
    avg = sims_to_response_pmf({"a": [0.1, 0.2, 0.3, 0.4, 0.5], "b": [0.5, 0.4, 0.3, 0.2, 0.1]})
    check("averaging opposite sets is symmetric", abs(expected(avg) - 3.0) < 1e-9)
    print("\nall checks passed" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


# --------------------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="map free-text responses to Likert pmfs")
    s.add_argument("--responses", required=True, help="responses.jsonl (fields: respondent_id, concept_id, question, text, persona)")
    s.add_argument("--out", default="scored.jsonl")
    s.add_argument("--backend", choices=["openai", "st", "judged"], required=True)
    s.add_argument("--model", help="embedding model (default text-embedding-3-small / BAAI/bge-base-en-v1.5)")
    s.add_argument("--sims", help="judged similarities jsonl (backend judged)")
    s.add_argument("--anchors", default=DEFAULT_ANCHORS)
    s.add_argument("--question", help="question key in the anchors file (default: from responses)")
    s.add_argument("--sets", help="comma-separated subset of anchor sets to use")
    s.add_argument("--epsilon", type=float, default=0.0)
    s.add_argument("--temperature", type=float, default=1.0)
    s.set_defaults(func=cmd_score)

    m = sub.add_parser("summarize", help="distributions, confidence intervals, ranking, segments")
    m.add_argument("--scored", required=True)
    m.add_argument("--by", help="comma-separated persona fields to break down by, e.g. age_band,income_band")
    m.add_argument("--boots", type=int, default=2000, help="bootstrap draws (0 to skip)")
    m.add_argument("--seed", type=int, default=7)
    m.add_argument("--out", default="report.json")
    m.add_argument("--md", default="report.md")
    m.set_defaults(func=cmd_summarize)

    v = sub.add_parser("validate", help="compare with real human survey results; optionally tune T and epsilon")
    v.add_argument("--scored", required=True)
    v.add_argument("--human", required=True, help="CSV: concept_id,rating (one row per respondent) or concept_id,p1..p5")
    v.add_argument("--question")
    v.add_argument("--epsilon", type=float, default=0.0)
    v.add_argument("--temperature", type=float, default=1.0)
    v.add_argument("--iters", type=int, default=2000, help="split-half iterations (paper: 2000)")
    v.add_argument("--tune", action="store_true")
    v.add_argument("--seed", type=int, default=7)
    v.add_argument("--out", default="validation.json")
    v.set_defaults(func=cmd_validate)

    c = sub.add_parser("anchors-check", help="check anchor sets separate the five points with an encoder")
    c.add_argument("--anchors", default=DEFAULT_ANCHORS)
    c.add_argument("--question", default="purchase_intent")
    c.add_argument("--backend", choices=["openai", "st"], required=True)
    c.add_argument("--model")
    c.set_defaults(func=cmd_anchors_check)

    t = sub.add_parser("selftest", help="offline maths checks")
    t.set_defaults(func=cmd_selftest)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
