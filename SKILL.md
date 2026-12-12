---
name: synthetic-consumer-panel
description: Run synthetic consumer research - simulate a panel of LLM "respondents" built from real demographics, show them product concepts, collect free-text reactions, and turn them into realistic 5-point Likert distributions (purchase intent, appeal, relevance, value, uniqueness, believability, recommend) with Semantic Similarity Rating (SSR), the method from Maier et al. 2025 (arXiv:2510.08338) that reached ~90% of human test-retest reliability on 57 real surveys. Use this whenever someone wants to test, screen, rank or compare product ideas, concepts, packaging, claims, names, prices, flavours, features or ad messages before spending on a real survey; asks "would people buy this", "which version will customers prefer", "what will my target audience think"; wants a concept test, purchase-intent survey, synthetic respondents, AI focus group, persona panel, digital twins of customers, or a market-research simulation - even if they never say "SSR" or "synthetic panel".
---

# Synthetic Consumer Panel (SSR method)

This skill runs a concept test on simulated consumers the way the paper that validated it did, and reports it with the honesty a research buyer needs. The core insight of the paper is simple and is the whole reason this works:

> **Don't ask an LLM for a number. Ask it to answer like a person, in words, then map the words onto the scale.**

When an LLM is asked "rate 1-5", it hugs "3", rarely says 1 or 5, and its distributions look nothing like real people (KS similarity 0.26-0.39). When it answers in its own words as a specific persona and that text is mapped to the scale by semantic similarity to anchor statements, it reproduced real distributions (KS similarity ~0.88) and ranked 57 real products almost as consistently as a second human panel would (correlation attainment ~90%). Everything below protects those two ingredients: **a real persona per respondent** and **free text scored by SSR**.

## When this is the right tool, and when it is not

Good fits: screening many early concepts down to a shortlist; comparing variants (names, claims, prices, pack sizes, flavours); spotting which audience segment a concept lands with by age and income; generating the likely objections and value propositions before writing a human questionnaire; sanity-checking a launch idea quickly and cheaply.

Be candid when it fits poorly, and say so to the user:
- **Final go/no-go or forecasting sales volume.** Synthetic panels rank and screen; real money decisions need real customers. Recommend a human follow-up on the shortlist.
- **Categories the model knows little about** (a brand-new kind of product, niche B2B purchases, very local markets). The paper warns the method "will not conjure valid consumer preferences" where training data is thin. It was validated on US personal-care products.
- **Subgroup claims by gender, region or ethnicity.** The paper found personas did *not* reliably reproduce these differences. Age and income did replicate. Report other splits as hypotheses only.
- **Absolute levels.** Synthetic means spread more widely than human means and the method was tuned for ranking. Trust order and relative gaps more than "3.8 out of 5 means 38% will buy".

## The workflow

Follow these steps in order. Steps 1-2 are a short conversation with the user; do not skip them, because a vague brief produces a vague panel.

### 1. Frame the study

Get, or propose sensible defaults for:
- **Concepts**: each one written the way a real respondent would see it - name, one-line idea, 2-4 benefits/reasons to believe, format/pack size, **price**. Missing price makes purchase intent meaningless; propose one if the user has none. If they have a concept board image, use it (the image stimulus scored better than text in the paper). Keep concepts comparable in length and detail, otherwise you measure copywriting effort, not the idea.
- **Target audience**: market (US, urban India, UK, or custom), and who qualifies (e.g. "women 25-45 who buy face serums at least monthly"). This becomes the screener.
- **Questions**: purchase intent is the default and the one the paper validated. Optional scored questions with ready anchors: `relevance`, `appeal`, `uniqueness`, `believability`, `value_for_money`, `recommend`. Add the open-ended likes/dislikes question for qualitative insight; it costs little and is usually the most useful part for the user.
- **Panel size**: 150-400 respondents per concept matches the paper's surveys. 100 is a workable minimum for one concept; for comparing close variants use 200+. Two samples per respondent per question (the paper's n=2).
- **Is there real data to calibrate against?** Past survey results or even 20-50 real answers let you check and tune the method (Step 6). Ask; it changes how confident the report can be.

### 2. Pick the run mode (fidelity tier)

Choose the highest tier the environment allows and **tell the user which tier the results come from**, because it changes how much weight they can carry.

| Tier | Respondents generated by | Scored with | When |
|---|---|---|---|
| **A - paper-faithful** | `scripts/run_panel.py`: one independent Claude API call per respondent x concept x question x sample | `ssr.py score --backend openai` (the paper's encoder) or `--backend st` (local) | Claude Code / terminal with an API key (`ANTHROPIC_API_KEY` or `ant auth login`). Best. |
| **B - agent panel** | Subagents in Claude Code, each answering a small batch (5-10) of personas it sees only one at a time, writing JSONL | Embeddings if available, else judged similarity | No API key, but subagents available |
| **C - in-conversation** | You, role-playing personas in small batches inside this chat | Judged similarity (`--backend judged`) | Claude.ai chat / Design, no API or embeddings. Directional only: one context writing every answer makes them more alike than real people. Don't compensate by hand; label the tier. |

Before any paid run, show the user the call count and a cost estimate from `--dry-run`, and get a go-ahead. Default model is `claude-opus-5-5`; offer `claude-sonnet-5-5` or `claude-haiku-5-5` as cheaper options and `--batch` (50% cheaper, ~1 hour) for big panels, but let the user choose. Rough cost: each call is ~400-700 input tokens (more with an image) and ~60-150 output tokens plus a little thinking at effort `low`.

### 3. Build the panel

```bash
python scripts/make_panel.py --market india_urban --n 300 --screener "buy face serum at least once a month" --out personas.jsonl
python scripts/make_panel.py --from-csv real_respondents.csv --out personas.jsonl   # best: mirror a real sample 1:1
```

Persona rules that matter (details in `references/personas.md`):
- **Every respondent gets a persona.** Removing demographics collapsed ranking accuracy from ~92% to ~50% in the paper: answers became uniformly positive (mean 4.0) and stopped reflecting the product. This is the single biggest lever.
- **Age and a concrete financial situation are the attributes that carried real signal.** The income tier is rendered as a budget sentence ("you manage the household budget carefully and buy new products mainly on discount"); the paper saw purchase intent respond strongly to that wording, so keep the statements matter-of-fact and not dramatic.
- Use quota sampling so the panel's marginals match the target exactly; replace the bundled market shares with the user's real audience when they have it. Keep personas factual (demographics, situation, category usage). Do not add personality adjectives like "skeptical" or "trend-loving" unless the user explicitly wants a segment simulated; they push answers in ways the paper never validated.

### 4. Collect free-text answers

Tier A:
```bash
python scripts/run_panel.py --personas personas.jsonl --concepts concepts.json \
    --questions purchase_intent --open-ended --samples 2 --out responses.jsonl --dry-run
python scripts/run_panel.py ... (same, without --dry-run; add --batch for large runs)
```

Tiers B and C: use the exact respondent prompt in `references/prompts.md`. The essentials, which the script also uses:
- Persona in the system prompt; concept (image + text) and one question in the user turn; **one question per independent answer**, so an earlier answer cannot anchor a later one.
- The paper's question wording: *"How likely are you to purchase the product?"* and the instruction *"Reply briefly to any questions posed to you."*
- Ask for words, not numbers. If an answer contains a rating ("I'd say 4/5"), regenerate it; SSR must score language.
- Do not tell respondents to be negative, harsh or "realistic about not buying". The persona supplies realism; nudging the tone over-corrects (the paper saw exactly this when it pushed models toward extreme ratings).

Read 10-20 answers before scoring. Check they sound like different people, mention price/budget where it matters, and contain no numbers. Fix the prompt now, not after the report.

### 5. Score with SSR

```bash
python scripts/ssr.py selftest                                   # once, offline
python scripts/ssr.py score --responses responses.jsonl --backend openai --out scored.jsonl
#   or --backend st  (pip install sentence-transformers; local, free; default encoder BAAI/bge-base-en-v1.5.
#                     Don't use all-MiniLM-L6-v2: in testing it could not separate "would" from "wouldn't buy")
#   or --backend judged --sims sims.jsonl   (Tier C: similarities judged by Claude, see references/prompts.md)
python scripts/ssr.py summarize --scored scored.jsonl --by age_band,income_band --out report.json --md report.md
```

What scoring does (full maths in `references/method.md`): each answer is compared with five anchor statements per set (point 1 "I definitely would not buy this" ... point 5 "I would definitely buy this"); within a set, the least similar anchor is subtracted out and the rest normalised into a pmf; pmfs from six anchor sets are averaged; respondents are averaged into the concept's distribution; mean = sum of r x p(r). Keep the paper's defaults, epsilon 0 and temperature 1, unless Step 6 tunes them on real data.

If the user writes a custom question (say "How likely are you to switch from your current brand?"), write new anchor sets for it following `references/anchors.md` and run `ssr.py anchors-check` before trusting them; bad anchors are the main way SSR goes wrong.

### 6. Validate against real data (whenever any exists)

```bash
python scripts/ssr.py validate --scored scored.jsonl --human human.csv [--tune]
```
`human.csv` has `concept_id,rating` (one row per real respondent) or `concept_id,p1..p5`. It reports distribution similarity K (paper: ~0.8-0.9 for SSR) and correlation attainment rho, the ratio of synthetic-human agreement to human-human split-half agreement (paper: ~90%). `--tune` searches temperature/epsilon; tuning on the same concepts is optimistic, so confirm on held-out concepts. With fewer than ~8 real concepts, treat correlations as rough. If there is no real data, say plainly in the report that the results are unvalidated for this category.

### 7. Analyse and report

Read `references/analysis.md` and write the report in the structure it gives. The non-negotiables:
- **Lead with the decision**: which concepts to advance, which to drop, and how sure (bootstrap P(best), and whether the top two are separable).
- Show for each concept: n, mean with 95% CI, top-2-box with CI, and the full 1-5 distribution. Distributions are where SSR beats naive rating; show them.
- **Why**: mine the open-ended answers (and the purchase-intent texts) for drivers and barriers per concept, with counts and 2-3 short representative quotes each, tied to the segments where they concentrate. This is often the most valuable output.
- Segments: age and income with CIs; gender/region/ethnicity flagged as low-confidence; small groups (n<30) flagged.
- **Method and caveats box**: tier, model, encoder, anchors, panel source, validation status, and the sentence "These are simulated respondents, not real customers." Never present synthetic results as if they came from a human survey, in the report or in anything you draft from it (decks, emails, investor material).
- Close with the recommended next real-world step (e.g. a 200-person human test of the top 2 concepts, with the questions this run showed matter).

## Files

- `scripts/make_panel.py` - quota-sampled personas from `assets/markets.json` (us, india_urban, uk) or from a real respondent CSV.
- `scripts/run_panel.py` - independent Claude API calls per respondent; direct or Message Batches; resumable; `--dry-run`.
- `scripts/ssr.py` - SSR scoring (OpenAI / sentence-transformers / judged similarities), summaries with bootstrap CIs, ranking, segments, validation vs human data, tuning, anchor checking, selftest. numpy only.
- `assets/anchors.json` - six purchase-intent anchor sets and three sets each for relevance, appeal, uniqueness, believability, value_for_money, recommend.
- `references/method.md` - the paper in implementable detail: formulas, settings, results, limitations. Read when explaining the method or departing from defaults.
- `references/prompts.md` - respondent, judged-similarity and theme-coding prompts, plus Tier B/C procedures.
- `references/personas.md` - building panels, screeners, attributes, pitfalls.
- `references/anchors.md` - writing and testing anchor sets for new questions.
- `references/analysis.md` - analysis steps, interpretation thresholds, report template.

## Common mistakes to avoid

| Mistake | Why it hurts | Do instead |
|---|---|---|
| Asking respondents for a 1-5 number | Reproduces the narrow, centre-heavy distributions SSR exists to avoid | Free text, scored by SSR |
| No persona, or the same persona for all | Positivity bias; ranking accuracy roughly halves | Quota-sampled demographic persona per respondent |
| Several questions in one conversation | Earlier answers anchor later ones | One independent call per question |
| Concepts of very different length or polish | Measures copy quality, not the idea | Same template and detail for every concept |
| No price | Purchase intent without price is near meaningless | Always state price and pack size |
| Reporting gender/region gaps as findings | The paper found these unreliable | Flag as hypotheses |
| Reading "mean 3.9" as a market forecast | Method validated for ranking and distribution shape | Talk in ranks, gaps and P(best) |
| Tuning T/epsilon on 3 concepts | Overfits noise | Tune only with ~8+ real concepts, confirm on held-out ones |
| Hiding the tier | Tier C is directional only | State tier and validation status up front |
