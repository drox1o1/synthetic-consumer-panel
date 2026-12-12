# Prompts and run procedures

## Contents
1. Respondent prompt (all tiers)
2. Concept presentation
3. Tier B: subagent panel procedure
4. Tier C: in-conversation procedure
5. Judged-similarity prompt (no embeddings available)
6. Theme-coding prompt for open-ended answers
7. Quality checks on collected answers

## 1. Respondent prompt (all tiers)

System prompt, one per respondent (this is what `run_panel.py` sends):

```
You are taking part in a consumer research survey about product ideas. Answer as the person described below would: from their own situation, budget, habits and point of view, in their own everyday words.

{persona_text}

Reply briefly to any questions posed to you: one to three sentences, in your own words, without using a rating scale or numbers to rate the product.
```

User turn (one question per independent answer):

```
[concept image, if available]
Product concept:
{concept text}

{question}
```

Questions (from `assets/anchors.json`):
- purchase_intent: "How likely are you to purchase the product?" (the paper's wording)
- relevance: "How relevant is this product to you?"
- appeal: "Overall, how much do you like this product idea?"
- uniqueness: "How new and different is this product compared with what you can buy today?"
- believability: "How believable are the claims made about this product?"
- value_for_money: "Considering the price, how would you rate the value for money?"
- recommend: "How likely would you be to recommend this product to a friend?"
- open_ended (not scored): "What, if anything, do you like or dislike about this product? Explain briefly why."

Why it is written this way: the persona carries the realism; the instruction "reply briefly" is the paper's; banning numbers keeps the answer in language SSR can score; nothing tells the respondent to be positive or negative, because tone nudges were what made the paper's models over-correct.

## 2. Concept presentation

Write every concept with the same template so the test measures the idea, not the copy:

```
{Product name}
{One-sentence idea}
- {Benefit or reason to believe 1}
- {Benefit 2}
- {Benefit 3, optional}
{Format / pack size}. Price: {price in local currency}. Available at: {channel, optional}.
```

Use the price the user would actually charge. If testing price itself, make price the only thing that differs between concepts.

## 3. Tier B: subagent panel procedure (Claude Code without an API key)

1. Build `personas.jsonl` with `make_panel.py` and `concepts.json` as for Tier A.
2. Split personas into batches of 5-10. For each batch, spawn a subagent with this brief (run several in parallel):

```
You will role-play survey respondents, one at a time. For each persona in the list below and each concept, answer the question exactly as that person would, using the respondent instructions. Treat each persona as a separate person: do not compare personas, and do not let one answer influence the next. Write 2 independent answers per persona per question (sample 0 and 1), phrased afresh each time.

Respondent instructions: <system prompt from section 1, with {persona_text} filled per persona>
Concepts: <concepts>
Questions: <question keys and texts>
Personas: <the batch, respondent_id + persona_text + persona>

Append one JSON object per answer to <path>/responses_batch_<k>.jsonl:
{"id": "<respondent_id>__<concept_id>__<question>__s<sample>", "respondent_id": ..., "concept_id": ..., "question": ..., "sample": 0|1, "persona": {...}, "text": "..."}
Reply with only the number of lines written.
```

3. Concatenate the batch files into `responses.jsonl` and score (embeddings if available, otherwise section 5).

## 4. Tier C: in-conversation procedure (Claude.ai chat, Design)

You generate the answers yourself. Keep them as independent as one context allows:
- Work in batches of about 10 personas. For each persona, re-read only that persona's text, then write the answer. Shuffle concept order across personas.
- Answer one question at a time per persona; do not write the purchase-intent answer and the open-ended answer as a single paragraph.
- Vary vocabulary naturally the way different people talk: a budget-stretched 58-year-old and a comfortable 29-year-old should not sound alike. Do not force a target distribution; never decide the rating first and write text to match.
- Keep the JSONL format of section 3 so the scoring script can run if code execution is available. If no code execution is available, apply the section 5 judging and the SSR formula by hand for a small panel (30-60 respondents) and say so.
- Label the results Tier C (directional) in the report.

## 5. Judged-similarity prompt (no embedding model available)

This keeps SSR's mapping (min-subtraction, normalisation, averaging across anchor sets) but replaces cosine similarity with a semantic-similarity judgment by Claude. Judge blind: give the judge only the answer text and anchors, never the persona or concept, so the judgment is about meaning alone. Use at least 3 anchor sets.

```
Rate how similar in meaning each response is to each reference statement, on a 0-100 scale (100 = says the same thing, 0 = unrelated or opposite). Judge the stance the person expresses about buying/using the product, not wording or length. Score every statement independently; similar statements may get similar scores.

Reference sets (each lists statements for points 1..5):
<set name>: ["...", "...", "...", "...", "..."]
...

Responses:
<id>: "<text>"
...

Return JSONL only, one line per response:
{"id": "<id>", "sims": {"<set name>": [s1, s2, s3, s4, s5], ...}}
```

Then: `python scripts/ssr.py score --responses responses.jsonl --backend judged --sims sims.jsonl --out scored.jsonl`.

By hand (no code): for each set, subtract the smallest of the five scores from each, divide by their sum; average the sets; average respondents; mean = sum r x p(r).

## 6. Theme-coding prompt for open-ended answers

```
Below are answers from simulated respondents about concept {concept_id}. Build a codebook of drivers (reasons to buy) and barriers (reasons not to), 4-8 of each, each a short label plus a one-line definition. Then assign each answer to every code that applies. Return:
1. The codebook.
2. A table: code, type (driver/barrier), count, share of answers, the segments where it is most over-represented (by age_band and income_band), and 2-3 short verbatim quotes.
3. One paragraph on what would most raise purchase intent for this concept.
Answers (respondent_id | persona summary | text):
...
```

Code the purchase-intent texts too: they usually state the main reason in one clause ("too pricey for me", "I already have one I like").

## 7. Quality checks on collected answers

Before scoring, sample 20 answers and check:
- No numeric ratings in the text (regenerate any that have them).
- Voices differ with persona; price and budget come up for low-income personas where relevant.
- No assistant-speak ("As an AI...", "Great question!"); no refusals. Empty or refused rows are skipped by `ssr.py score`.
- Answers address the concept shown, not a generic product.
- Spread of stances: if nearly every answer is enthusiastic, check the personas actually reached the prompt (the paper's no-persona failure looks exactly like this).
