# The SSR method in implementable detail

Source: Benjamin F. Maier, Ulf Aslak, Luca Fiaschi, Nina Rismal, Kemble Fletcher, Christian C. Luhmann, Robbie Dow, Kli Pappas, Thomas V. Wiecki. *LLMs Reproduce Human Purchase Intent via Semantic Similarity Elicitation of Likert Ratings.* arXiv:2510.08338 (v3, 2025). Reference implementation: github.com/pymc-labs/semantic-similarity-rating.

## Contents
1. Study setup
2. The three elicitation methods compared
3. SSR formulas
4. Settings used in the paper
5. Evaluation metrics
6. Results
7. What drove performance
8. Limitations stated by the authors
9. Where this skill departs from the paper, and why

## 1. Study setup

- 57 real concept surveys from a large US personal-care company, 150-400 participants each, ~9,300 human responses.
- Each concept was a slide: text description, often with a product image. Humans were asked: "Based on everything you've seen and heard, how likely are you to purchase the product?" on a 5-point Likert scale.
- One synthetic respondent was created per human respondent, conditioned on that person's demographics (age, gender, income, location, ethnicity where known).
- LLMs: GPT-4o and Gemini 2.0 Flash. Claude models were not tested; validate when you can.

## 2. The three elicitation methods compared

**Direct Likert rating (DLR).** The persona-primed model replies with a single integer 1-5. Result: answers regress to "3", almost never 1 or 5, while humans mostly answered 4-5. Ranking signal survives somewhat (rho ~80%) but distributions are unrealistic (K 0.26-0.39). Pushing the model toward extremes by prompt raised K but lowered rho: the models over-corrected.

**Follow-up Likert rating (FLR).** Step 1: the persona-primed model answers "How likely are you to purchase the product?" in brief free text (system prompt: "Reply briefly to any questions posed to you."). Step 2: the same model, prompted as a "Likert rating expert", maps that text to an integer (top-p 1, T 0.3), with examples of statements per rating in the system prompt; without the examples distributions came out too narrow. Result: rho 85% (GPT-4o) / 90% (Gemini), K 0.72 / 0.59.

**Semantic similarity rating (SSR).** Step 1 as FLR. Step 2: embed the text and compare it with anchor statements, producing a full pmf over 1-5 rather than one integer. Result: rho ~90%, K 0.88 (GPT-4o) / 0.80 (Gemini). Best of both metrics.

## 3. SSR formulas

Cosine similarity between anchor statement sigma_r (for scale point r) and response text t:

    gamma(sigma_r, t) = (v_sigma_r . v_t) / (|v_sigma_r| |v_t|)

pmf for one anchor set i (Eq. 8), with l = argmin_r gamma(sigma_{r,i}, t):

    p_i(r)  proportional to  gamma(sigma_{r,i}, t) - gamma(sigma_{l,i}, t) + epsilon * delta(l, r)
    normalised so that sum_r p_i(r) = 1

- Subtracting the minimum matters: raw cosine similarities between a short answer and five similar-sounding anchors differ only slightly (e.g. "very unlikely I'd buy it" and "very likely I'd buy it" are close in embedding space), so normalising raw similarities gives an almost flat pmf.
- With epsilon = 0 (the paper's setting) the least similar point always gets probability 0. epsilon > 0 gives it a little mass and smooths the pmf.
- The reference package computes (1 + cos)/2 first. Because the minimum is subtracted and the result normalised, that affine change gives the identical pmf (verified in `ssr.py selftest`).

Temperature (Eq. 9):

    p(r, T)  proportional to  p(r)^(1/T)        T = 1 in the paper (identity)

Across anchor sets: average the per-set pmfs, p(r) = mean_i p_i(r). The paper used m = 6 sets. The reference package applies temperature after averaging.

Survey level (Eqs. 1-2): the concept's distribution is the mean of respondent pmfs; mean purchase intent PI = sum_{r=1..5} r * P(r).

Guard: if all five similarities are equal, the normaliser is zero; `ssr.py` returns a uniform pmf.

## 4. Settings used in the paper

| Setting | Value |
|---|---|
| Embedding model | OpenAI `text-embedding-3-small` (`-large` changed results "virtually" not at all) |
| Anchor sets | 6 sets x 5 statements, "similar but not identical", manually optimised for these surveys, not published |
| epsilon, T | 0 and 1 (T ~ 1 was near-optimal in their sweep) |
| Response generation | top-p 0.9, T_LLM 0.5 (1.5 gave similar results) |
| Samples | 2 per prompt |
| Synthetic respondents | one per real respondent (150-400 per concept) |
| Stimulus | concept image best; text transcription mildly worse |

Claude note: current Claude models do not accept temperature/top-p settings, so the skill cannot set T_LLM = 0.5. Variety comes from the personas and the model's default sampling; the paper found generation temperature made little difference.

## 5. Evaluation metrics

- **Distributional similarity**, per concept: KSsim = 1 - max_r |F_human(r) - F_synthetic(r)|, F the CDF over the 5 points. K = mean over concepts. 1 = identical distributions.
- **Ranking agreement**: R_xy = Pearson correlation of human vs synthetic mean PI across concepts.
- **Human test-retest ceiling**: split each concept's human respondents at random into halves; R_xx = correlation across concepts of half-A means vs half-B means. R_xy is computed against the same half-A, with a synthetic sample of matching size. Repeat 2,000 times, average.
- **Correlation attainment**: rho = E[R_xy] / E[R_xx]. 100% means the synthetic panel agrees with humans as well as humans agree with themselves. (The implied human ceiling in the paper is about 0.8.)

## 6. Results (main table, image stimulus, full demographics, T_LLM 0.5)

| Method | Model | rho | K | Mean PI +/- sd across concepts |
|---|---|---|---|---|
| Direct rating | GPT-4o | 81.7% | 0.26 | 2.96 +/- 0.11 |
| Direct rating | Gemini 2.0 Flash | 80.2% | 0.39 | 3.17 +/- 0.40 |
| FLR | GPT-4o | 84.7% | 0.72 | 3.67 +/- 0.55 |
| FLR | Gemini 2.0 Flash | 92.1% | 0.59 | 3.33 +/- 0.75 |
| **SSR (6 sets averaged)** | GPT-4o | **90.2%** | **0.88** | 3.77 +/- 0.31 |
| **SSR (6 sets averaged)** | Gemini 2.0 Flash | **90.6%** | **0.80** | 3.51 +/- 0.42 |
| SSR, text stimulus | GPT-4o | 82.5% | 0.84 | |
| SSR, no demographics | Gemini 2.0 Flash | ~50% best set (15-57% across settings) | 0.91 | 3.9-4.0, narrow |

Real survey mean PI was about 4.0, with little spread across concepts (sd ~0.1-0.2). A LightGBM model trained on the survey data itself (demographics + concept features) reached rho ~65%: zero-shot SSR beat a supervised model.

A second question ("How relevant was the concept?", three new anchor sets, Gemini) gave SSR rho 82%, K 0.81: the method transfers to other questions, with somewhat lower ranking accuracy.

## 7. What drove performance

- **Demographic personas.** Without them, models rated nearly everything positively (mean ~4.0, matching the human mean by accident and giving high K) but stopped discriminating between products (rho collapsed). Persona = signal.
- **Age**: humans and GPT-4o both showed a concave pattern (younger and older lower, middle-aged higher). **Income**: tiers whose statements described budget problems lowered PI in humans and models alike; GPT-4o reacted strongly to one dramatically worded tier ("in danger"), so keep budget wording matter-of-fact.
- Product features: category, price tier and concept source effects were reproduced well.
- **Not reproduced reliably**: gender, dwelling region, ethnicity.
- Synthetic means spread more across concepts than human means, and weak products were rated lower than humans rated them: less positivity bias, which the authors suggest gives a more discriminating signal for early screening.
- Synthetic open-ended answers were richer than human ones (humans often wrote "It's good"), giving usable themes, objections and value propositions; example: "Sounds expensive, and I'm not sure I buy all that 'microbiome' talk."

## 8. Limitations stated by the authors

- SSR depends on the anchor statements; different sets give different mappings, and averaging several sets reduces this.
- Their anchors were optimised on the same 57 surveys, so out-of-sample transfer is uncertain.
- Subpopulation fidelity is uneven (gender, region, ethnicity): be careful with subgroup analysis.
- Works where the LLM has absorbed lots of consumer discussion of the category (personal care); will not invent valid preferences where that is thin.
- Only one embedding family tested.
- Synthetic consumers don't experience real contingencies: budgets in the moment, culture, marketing exposure, shelf context.
- Recommended use: a first-pass screen, with human panels for shortlisted concepts.

## 9. Where this skill departs from the paper, and why

| Paper | This skill | Reason |
|---|---|---|
| GPT-4o / Gemini 2.0 Flash | Claude (default `claude-opus-5-5`) | Available here; untested in the paper, so validate when real data exists |
| T_LLM 0.5, top-p 0.9 | Model defaults | Current Claude models reject sampling parameters |
| Unpublished anchor sets | Six skill-authored purchase-intent sets + sets for six more questions | Written to the paper's description; check with `anchors-check` |
| text-embedding-3-small | Same by default; local sentence-transformers or Claude-judged similarity as fallbacks | Environments without OpenAI access; judged similarity is an approximation, labelled as such |
| One synthetic per real respondent | Quota-sampled panels from market marginals, or 1:1 from a real respondent file | Users usually have no respondent file; 1:1 is used when they do |
