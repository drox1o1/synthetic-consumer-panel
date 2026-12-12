# synthetic-consumer-panel

A Claude skill that runs a product concept test on simulated customers. You give it two or more ideas with prices and an audience. It builds a panel of people, shows each person the idea, collects what they say in their own words, and turns those words into a 1 to 5 rating with a ranking and the reasons behind it.

It follows the Semantic Similarity Rating (SSR) method from Maier et al. 2025, [LLMs Reproduce Human Purchase Intent via Semantic Similarity Elicitation of Likert Ratings](https://arxiv.org/abs/2510.08338). The paper tested SSR on 57 real consumer surveys with 9,300 human answers and reached about 90% of human test-retest reliability on ranking.

The people in the panel are simulated. Use the results to decide which ideas deserve a real survey.

I wrote about the paper and how this was built here: [duku.design/blogs/synthetic-consumer-panel-skill](https://duku.design/blogs/synthetic-consumer-panel-skill)

## Install

With the skills CLI:

```bash
npx skills add drox1o1/synthetic-consumer-panel -g
```

Or clone it into your Claude Code skills folder:

```bash
git clone https://github.com/drox1o1/synthetic-consumer-panel ~/.claude/skills/synthetic-consumer-panel
```

For the Claude app, zip this folder with the name `synthetic-consumer-panel` and upload it under Settings, Capabilities, Skills.

## Use

Type the skill name and say what you want to test:

```text
/synthetic-consumer-panel Test these two face serum ideas for urban Indian women
25 to 44 who buy serum online. A is 30 ml at Rs 499. B is a 12 ml trial at Rs 299.
Which one should I put in front of real customers?
```

Always include the price. Write every concept at the same length and level of detail, otherwise you are testing the copy.

## Three ways to run it

| Tier | Who answers | What you need |
|---|---|---|
| A | One separate Claude API call per person, per question | An Anthropic API key. Closest to the paper. |
| B | Claude Code subagents, a few people each | Claude Code, no API key |
| C | Claude, inside one chat | Nothing extra. Directional only. |

The skill tells you which tier produced your results. Before a paid run it shows the number of calls and an estimated cost, and waits for your go-ahead.

Status: I have run tier B with 40 simulated buyers and 600 answers. The tier A runner has been checked with a dry run only, so start with a small `--limit` when you use it with your key.

## Try the scoring without an API key

`examples/answers.jsonl` has four answers I wrote by hand, from a clear no to a clear yes.

```bash
pip install numpy sentence-transformers
python scripts/ssr.py selftest
python scripts/ssr.py score --responses examples/answers.jsonl --backend st --out scored.jsonl
```

The `expected` scores come out at about 2.10, 3.13, 3.65 and 3.89. The local model is a download of about 420 MB the first time.

## Run the steps yourself

```bash
python scripts/make_panel.py --market india_urban --n 200 \
  --screener "buy face serum at least once a month" --out personas.jsonl

python scripts/run_panel.py --personas personas.jsonl --concepts examples/concepts.json \
  --open-ended --out responses.jsonl --dry-run

python scripts/ssr.py score --responses responses.jsonl --backend st --out scored.jsonl
python scripts/ssr.py summarize --scored scored.jsonl --by age_band,income_band
```

Remove `--dry-run` to make the real calls. `run_panel.py` needs `pip install anthropic` and `ANTHROPIC_API_KEY`.

If you have past survey results, `ssr.py validate` compares the panel with them.

## What is inside

- `SKILL.md`: the workflow Claude follows
- `scripts/make_panel.py`: builds the people, from market shares (US, urban India, UK) or from your own respondent file
- `scripts/run_panel.py`: asks the questions through the Claude API
- `scripts/ssr.py`: scoring, ranking, segments, validation against human data, anchor checks
- `assets/`: anchor sentences for seven questions, and the market shares
- `references/`: the method, prompts, persona rules, anchor rules and report template

## Limits

- The paper tested US personal care products with GPT-4o and Gemini 2.0 Flash. It did not test Claude. Validate against real data when you have any.
- It ranks ideas. It does not forecast sales.
- Age and income effects matched real people reasonably well in the paper. Gender, region and ethnicity did not, so treat those splits as guesses.
- If people have not written much about your category online, the model has little to draw on.
- The paper did not publish its anchor sentences. The ones here were written for this skill and checked separately.

## Credit

The method belongs to Benjamin F. Maier, Ulf Aslak, Luca Fiaschi, Nina Rismal, Kemble Fletcher, Christian C. Luhmann, Robbie Dow, Kli Pappas and Thomas V. Wiecki. Their own Python package is [pymc-labs/semantic-similarity-rating](https://github.com/pymc-labs/semantic-similarity-rating). This skill is an independent implementation and is not affiliated with the authors, PyMC Labs or Colgate-Palmolive.

Made by [Durgesh Kukreti at DUKU](https://duku.design). MIT licensed.
