#!/usr/bin/env python3
"""
run_panel.py - collect free-text answers from synthetic respondents with the Claude API.

Every (persona x concept x question x sample) is its own independent API call, so
no respondent sees another's answer: the highest-fidelity way to run the method.

  python run_panel.py --personas personas.jsonl --concepts concepts.json \
      --questions purchase_intent --open-ended --samples 2 --out responses.jsonl --dry-run
  (then the same command without --dry-run)

concepts.json: a list of
  {"concept_id": "c1", "text": "Product name, description, benefits, price, pack size",
   "image": "optional/path/to/concept-board.png"}
An image of the concept board (as a respondent would see it) is the paper's
preferred stimulus; text-only works but scored mildly worse in the paper.

Options worth knowing:
  --model        default claude-opus-5-5. Lower-cost choices: claude-sonnet-5-5, claude-haiku-5-5.
  --batch        use the Message Batches API: 50% cheaper, results within ~1 hour (max 24 h).
  --workers      parallel requests in direct mode (default 8).
  --dry-run      print the first prompt, the number of calls and stop. Always do this first.
Resumable: rows already in --out are skipped.

Needs: pip install anthropic, and credentials (ANTHROPIC_API_KEY or `ant auth login`).
Python 3.9+.
"""

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ANCHORS = os.path.join(HERE, "..", "assets", "anchors.json")

SYSTEM_TEMPLATE = (
    "You are taking part in a consumer research survey about product ideas. "
    "Answer as the person described below would: from their own situation, budget, habits and point of view, "
    "in their own everyday words.\n\n"
    "{persona_text}\n\n"
    "Reply briefly to any questions posed to you: one to three sentences, in your own words, "
    "without using a rating scale or numbers to rate the product."
)
NO_PERSONA_SYSTEM = (
    "You are taking part in a consumer research survey about product ideas.\n\n"
    "Reply briefly to any questions posed to you: one to three sentences, in your own words, "
    "without using a rating scale or numbers to rate the product."
)
OPEN_ENDED = ("open_ended", "What, if anything, do you like or dislike about this product? Explain briefly why.")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def image_block(path):
    media = mimetypes.guess_type(path)[0] or "image/png"
    if media not in ("image/png", "image/jpeg", "image/gif", "image/webp"):
        sys.exit("unsupported image type for %s (use png, jpeg, gif or webp)" % path)
    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def build_jobs(personas, concepts, questions, samples, concepts_dir):
    jobs = []
    images = {}
    for c in concepts:
        if c.get("image"):
            p = c["image"] if os.path.isabs(c["image"]) else os.path.join(concepts_dir, c["image"])
            images[c["concept_id"]] = image_block(p)
    for per in personas:
        for c in concepts:
            for qkey, qtext in questions:
                for s in range(samples):
                    rid = "%s__%s__%s__s%d" % (per["respondent_id"], c["concept_id"], qkey, s)
                    content = []
                    if c["concept_id"] in images:
                        content.append(images[c["concept_id"]])
                        if c.get("text"):
                            content.append({"type": "text", "text": "Product concept (shown above):\n" + c["text"]})
                    else:
                        content.append({"type": "text", "text": "Product concept:\n" + c["text"]})
                    content.append({"type": "text", "text": qtext})
                    system = (SYSTEM_TEMPLATE.format(persona_text=per["persona_text"])
                              if per.get("persona_text") else NO_PERSONA_SYSTEM)
                    jobs.append({"id": rid, "respondent_id": per["respondent_id"], "concept_id": c["concept_id"],
                                 "question": qkey, "question_text": qtext, "sample": s,
                                 "persona": per.get("persona", {}), "system": system,
                                 "messages": [{"role": "user", "content": content}]})
    return jobs


def text_of(msg):
    return " ".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


def run_direct(client, jobs, a, out_path):
    import anthropic
    lock = threading.Lock()
    use_fallback = [not a.no_fallback]
    done = [0]

    def call(job):
        for attempt in range(6):
            try:
                kwargs = dict(model=a.model, max_tokens=a.max_tokens, system=job["system"],
                              messages=job["messages"], output_config={"effort": a.effort})
                if use_fallback[0]:
                    msg = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                      fallbacks="default", **kwargs)
                else:
                    msg = client.messages.create(**kwargs)
                return msg
            except anthropic.BadRequestError as e:
                if use_fallback[0] and "fallback" in str(e).lower():
                    use_fallback[0] = False  # platform or model without server-side fallbacks
                    continue
                raise
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError):
                time.sleep(min(60, 2 ** attempt * 2))
        raise RuntimeError("gave up after retries: %s" % job["id"])

    with open(out_path, "a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(call, j): j for j in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                msg = fut.result()
            except Exception as e:  # keep going; the row can be retried by re-running
                print("error %s: %s" % (job["id"], e), file=sys.stderr)
                continue
            row = {k: job[k] for k in ("id", "respondent_id", "concept_id", "question", "sample", "persona")}
            row.update({"text": text_of(msg), "stop_reason": msg.stop_reason, "model": getattr(msg, "model", a.model)})
            if msg.stop_reason == "refusal":
                row["text"] = ""
            with lock:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                done[0] += 1
                if done[0] % 25 == 0 or done[0] == len(jobs):
                    print("%d/%d" % (done[0], len(jobs)), file=sys.stderr)


def safe_id(s, i):
    s = re.sub(r"[^a-zA-Z0-9_-]", "_", s)
    return s[-56:] + "_%d" % i if len(s) > 56 else s + "_%d" % i


def run_batch(client, jobs, a, out_path):
    idmap = {}
    requests = []
    for i, j in enumerate(jobs):
        cid = safe_id(j["id"], i)
        idmap[cid] = j
        requests.append({"custom_id": cid, "params": {
            "model": a.model, "max_tokens": a.max_tokens, "system": j["system"],
            "messages": j["messages"], "output_config": {"effort": a.effort}}})
    batches = []
    for k in range(0, len(requests), 10000):
        b = client.messages.batches.create(requests=requests[k:k + 10000])
        batches.append(b.id)
        print("submitted batch %s (%d requests)" % (b.id, len(requests[k:k + 10000])), file=sys.stderr)
    with open(out_path, "a", encoding="utf-8") as out:
        for bid in batches:
            while True:
                b = client.messages.batches.retrieve(bid)
                if b.processing_status == "ended":
                    break
                print("batch %s: %s, processing %d" % (bid, b.processing_status, b.request_counts.processing), file=sys.stderr)
                time.sleep(60)
            for res in client.messages.batches.results(bid):
                job = idmap.get(res.custom_id)
                if job is None:
                    continue
                if res.result.type != "succeeded":
                    print("batch item %s: %s" % (res.custom_id, res.result.type), file=sys.stderr)
                    continue
                msg = res.result.message
                row = {k: job[k] for k in ("id", "respondent_id", "concept_id", "question", "sample", "persona")}
                row.update({"text": "" if msg.stop_reason == "refusal" else text_of(msg),
                            "stop_reason": msg.stop_reason, "model": a.model})
                out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--personas", required=True)
    ap.add_argument("--concepts", required=True)
    ap.add_argument("--questions", default="purchase_intent",
                    help="comma-separated question keys from the anchors file")
    ap.add_argument("--anchors", default=DEFAULT_ANCHORS)
    ap.add_argument("--open-ended", action="store_true", help="also ask what they like/dislike (qualitative, not scored)")
    ap.add_argument("--samples", type=int, default=2, help="answers per respondent per question (paper: 2)")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--no-fallback", action="store_true", help="do not send server-side refusal fallbacks")
    ap.add_argument("--no-persona", action="store_true", help="ablation: drop persona text (expect worse ranking)")
    ap.add_argument("--limit", type=int, help="only the first N jobs (pilot)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="responses.jsonl")
    a = ap.parse_args()

    personas = read_jsonl(a.personas)
    if a.no_persona:
        for p in personas:
            p["persona_text"] = ""
    concepts = json.load(open(a.concepts, encoding="utf-8"))
    if isinstance(concepts, dict):
        concepts = concepts.get("concepts", [concepts])
    anchors = json.load(open(a.anchors, encoding="utf-8"))["questions"]
    questions = []
    for q in [x.strip() for x in a.questions.split(",") if x.strip()]:
        if q not in anchors:
            sys.exit("question '%s' not in anchors file (have: %s)" % (q, ", ".join(anchors)))
        questions.append((q, anchors[q]["question"]))
    if a.open_ended:
        questions.append(OPEN_ENDED)

    jobs = build_jobs(personas, concepts, questions, a.samples, os.path.dirname(os.path.abspath(a.concepts)))
    done = {r["id"] for r in read_jsonl(a.out)}
    jobs = [j for j in jobs if j["id"] not in done]
    if a.limit:
        jobs = jobs[:a.limit]

    print("%d personas x %d concepts x %d questions x %d samples -> %d calls to run (%d already done)" % (
        len(personas), len(concepts), len(questions), a.samples, len(jobs), len(done)), file=sys.stderr)
    if a.dry_run or not jobs:
        if jobs:
            j = jobs[0]
            print("\n--- system ---\n%s\n--- user ---" % j["system"])
            for b in j["messages"][0]["content"]:
                print("[image]" if b["type"] == "image" else b["text"])
            print("\nmodel %s, effort %s, %s mode" % (a.model, a.effort, "batch" if a.batch else "direct"))
        return

    try:
        import anthropic
    except ImportError:
        sys.exit("needs: pip install anthropic")
    client = anthropic.Anthropic(max_retries=5)
    if a.batch:
        run_batch(client, jobs, a, a.out)
    else:
        run_direct(client, jobs, a, a.out)
    print("wrote %s" % a.out, file=sys.stderr)


if __name__ == "__main__":
    main()
