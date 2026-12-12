#!/usr/bin/env python3
"""
make_panel.py - build a synthetic respondent panel (personas.jsonl).

Two ways to build it:
  1. From market marginals (assets/markets.json): quota sampling, so every
     attribute matches its target shares exactly, combined at random.
       python make_panel.py --market india_urban --n 300 --out personas.jsonl
  2. From a real respondent file (best: mirrors a real sample one-to-one, as the paper did):
       python make_panel.py --from-csv respondents.csv --out personas.jsonl
     Each CSV column becomes a persona attribute. Columns named age, gender,
     income_band, region, city, occupation, ... are rendered into the persona text.

Options:
  --fix age_band=25-34,gender=woman     restrict the panel to a target audience
  --screener "uses hair oil at least weekly"   a qualifying behaviour every respondent shares
  --extra "occupation=student:0.2,salaried:0.5,self-employed:0.3"   add an attribute with shares

Each output line: {"respondent_id", "persona": {...}, "persona_text": "..."}.
Python 3.9+, standard library only.
"""

import argparse
import csv
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MARKETS = os.path.join(HERE, "..", "assets", "markets.json")


def quota(shares, n, rng):
    """Largest-remainder allocation of n draws to categories, then shuffled."""
    total = sum(shares.values())
    raw = {k: n * v / total for k, v in shares.items()}
    counts = {k: int(v) for k, v in raw.items()}
    left = n - sum(counts.values())
    for k in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[:left]:
        counts[k] += 1
    out = [k for k, c in counts.items() for _ in range(c)]
    rng.shuffle(out)
    return out


def age_from_band(band, rng):
    try:
        lo, hi = band.replace("+", "-90").split("-")[:2]
        return rng.randint(int(lo), int(hi))
    except ValueError:
        return None


def render(p, income_statements, screener, currency=None):
    """Plain second-person persona text. Keep it factual: no adjectives about personality."""
    parts = []
    age = p.get("age")
    gender = p.get("gender")
    who = "You are"
    if age and gender:
        who += " a %s-year-old %s" % (age, gender)
    elif age:
        who += " %s years old" % age
    elif gender:
        who += " a %s" % gender
    else:
        who += " an adult consumer"
    place = [p[k] for k in ("city", "city_tier", "area") if p.get(k)]
    if place:
        who += " living in %s" % place[0]
    if p.get("region"):
        who += " in %s" % p["region"] if place else " living in %s" % p["region"]
    parts.append(who + ".")
    if p.get("household"):
        parts.append("You live %s." % p["household"])
    if p.get("ethnicity"):
        parts.append("Your background is %s." % p["ethnicity"])
    if p.get("occupation"):
        parts.append("Your occupation: %s." % p["occupation"])
    if p.get("education"):
        parts.append("Your education: %s." % p["education"])
    inc = p.get("income_band") or p.get("income")
    if inc:
        parts.append("Your household income is %s." % inc)
        if income_statements and inc in income_statements:
            parts.append(income_statements[inc])
    skip = {"age", "age_band", "gender", "city", "city_tier", "area", "region", "household", "ethnicity",
            "occupation", "education", "income_band", "income", "respondent_id", "id"}
    for k, v in p.items():
        if k not in skip and v not in (None, ""):
            parts.append("%s: %s." % (k.replace("_", " ").capitalize(), v))
    if screener:
        parts.append("You %s." % screener.rstrip(".") if not screener.lower().startswith("you ") else screener)
    return " ".join(parts)


def parse_kv(s):
    out = {}
    for part in (s or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--market", help="market key in markets.json (us, india_urban, uk, ...)")
    ap.add_argument("--markets", default=DEFAULT_MARKETS)
    ap.add_argument("--from-csv", help="build one persona per row of a real respondent file")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--fix", help="attr=value,... restrict attributes to one value")
    ap.add_argument("--extra", action="append", default=[],
                    help='add an attribute: "name=valueA:0.3,valueB:0.7" (repeatable)')
    ap.add_argument("--screener", help="qualifying behaviour shared by all respondents")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="personas.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    fixed = parse_kv(a.fix)
    statements, currency = {}, None

    people = []
    if a.from_csv:
        with open(a.from_csv, encoding="utf-8-sig") as f:
            for i, row in enumerate(csv.DictReader(f), 1):
                p = {k.strip(): (v or "").strip() for k, v in row.items() if k}
                p.update(fixed)
                people.append(p)
        if a.market:
            m = json.load(open(a.markets, encoding="utf-8"))["markets"][a.market]
            statements = m.get("income_statements", {})
    else:
        if not a.market:
            sys.exit("give --market or --from-csv")
        data = json.load(open(a.markets, encoding="utf-8"))["markets"]
        if a.market not in data:
            sys.exit("unknown market '%s' (have: %s)" % (a.market, ", ".join(data)))
        m = data[a.market]
        statements, currency = m.get("income_statements", {}), m.get("currency")
        attrs = dict(m["attributes"])
        for spec in a.extra:
            name, rest = spec.split("=", 1)
            attrs[name.strip()] = {k.strip(): float(v) for k, v in (x.rsplit(":", 1) for x in rest.split(","))}
        columns = {}
        for name, shares in attrs.items():
            if name in fixed:
                if fixed[name] not in shares:
                    sys.exit("--fix %s=%s is not a category of %s (have: %s)" % (name, fixed[name], name, ", ".join(shares)))
                columns[name] = [fixed[name]] * a.n
            else:
                columns[name] = quota(shares, a.n, rng)
        for i in range(a.n):
            p = {name: col[i] for name, col in columns.items()}
            if "age_band" in p:
                p["age"] = age_from_band(p["age_band"], rng)
            people.append(p)

    with open(a.out, "w", encoding="utf-8") as f:
        for i, p in enumerate(people, 1):
            rid = p.get("respondent_id") or p.get("id") or "r%04d" % i
            row = {"respondent_id": str(rid), "persona": p, "persona_text": render(p, statements, a.screener, currency)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("wrote %d personas to %s" % (len(people), a.out))
    if people:
        print("example: " + render(people[0], statements, a.screener, currency))


if __name__ == "__main__":
    main()
