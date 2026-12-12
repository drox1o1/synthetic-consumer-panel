# Anchor statements: using, writing and testing them

Anchors are the scale's vocabulary: SSR places an answer on the 1-5 scale by how much more it resembles one anchor than the others. The paper's authors call anchor design the method's main sensitivity, and averaging several sets its main remedy.

## Bundled sets

`assets/anchors.json` holds six purchase-intent sets (plain, likelihood, casual, interest, conditional, feeling) and three sets each for relevance, appeal, uniqueness, believability, value_for_money and recommend. They were written for this skill following the paper's description, since the paper's own sets were not published. Run `anchors-check` with the encoder you will use before a big study.

## Rules for writing a set

1. **Exactly five statements, ordered 1 to 5.** Point 1 clear rejection, 3 genuine indifference or uncertainty, 5 clear intent; 2 and 4 between their neighbours.
2. **Short, first-person, everyday language**, the way a respondent's brief answer sounds ("I'd probably pass on this one."). Long or formal anchors match long or formal answers, not meaning.
3. **Generic, not product-specific.** No product names, benefits or prices: anchors must work for every concept, or they bias toward concepts that share their words.
4. **One dimension per question.** Purchase-intent anchors talk about buying; don't mix in liking ("I love it") unless the set is meant to capture that blend (the bundled `pi_f_feeling` set does, on purpose, as one of six).
5. **Several sets that differ in style but not meaning**: 3 minimum, 6 for the main question. Vary register (plain, casual, conditional, formal) so whatever way respondents talk, some set matches their style.
6. **Watch negation.** Embeddings treat "I would buy" and "I would not buy" as close. Make the negative points lexically distinct too ("No way, this isn't for me", "I'd pass").

## Writing anchors for a new question

Example: "How likely are you to switch from your current brand to this one?"

```json
"switching": {
  "question": "How likely are you to switch from your current brand to this one?",
  "scale_labels": ["Definitely would not switch", "Probably would not switch", "Might or might not switch", "Probably would switch", "Definitely would switch"],
  "sets": {
    "sw_a": ["I'm sticking with my current brand, no question.", "I'd probably stay with what I use now.", "I might try it, but I'm not sure I'd switch.", "I'd probably switch to this.", "I'd switch to this straight away."],
    "sw_b": ["Nothing here would make me change brands.", "It's not enough to make me change.", "I could go either way on changing.", "This could well make me change brands.", "This would definitely make me change brands."],
    "sw_c": ["I'm happy with what I've got.", "I don't see much reason to change.", "I'd need to try it to decide.", "It looks better than what I use now.", "It's clearly better than what I use now."]
  }
}
```

Add it to `assets/anchors.json` (or a copy passed with `--anchors`), ask the question in `run_panel.py --questions switching`, then check it.

## Testing a set: `anchors-check`

```bash
python scripts/ssr.py anchors-check --question switching --backend openai
```

Every anchor statement is treated as a respondent answer and scored against the other sets. A usable file:
- argmax accuracy of at least ~50% (adjacent-point misses are normal; 1 <-> 5 misses are not),
- mean expected score strictly increasing from point 1 to point 5,
- spread (point 5 minus point 1) of at least ~1.0. SSR pmfs are deliberately broad, so even a clear "definitely" anchor lands around 4, not 5.

Then a practical test: write 10 realistic answers by hand, from clear "no" to clear "yes", score them, and check the correlation between your intended stance and the expected score (aim for r >= 0.8). Rewrite the statements that miss and rerun.

**The encoder matters as much as the anchors.** Measured when this skill was built, on the bundled purchase-intent sets:

| Encoder | anchors-check accuracy | Monotonic | Spread | r on 10 realistic answers |
|---|---|---|---|---|
| BAAI/bge-base-en-v1.5 (local default) | 22/30 | yes | 1.98 | 0.92 |
| all-mpnet-base-v2 | 18/30 | yes | 1.62 | not run |
| all-MiniLM-L6-v2 | 13/30 | **no** | 0.74 | weak, near-flat |

MiniLM (the reference package's default) mostly fails to tell "I would buy" from "I wouldn't buy"; don't use it. OpenAI `text-embedding-3-small` is the paper's encoder and the first choice when available; run `anchors-check` with it too. The weakest spot for every encoder is mild negation ("probably not"), which is why several anchor sets are averaged and why a colloquial set (`pi_c_casual`) is included.

## When to tune anchors on real data

With real survey results for 8+ concepts, you can compare which sets agree best with the human data (`ssr.py score --sets ...` then `validate`). Keep at least three sets; selecting one "best" set overfits, which the paper shows: single sets ranged widely in accuracy while their average was stable.
