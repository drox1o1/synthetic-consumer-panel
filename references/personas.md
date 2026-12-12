# Building the panel

## Contents
1. Why personas decide the result
2. Choosing the source
3. Attributes: what to include and how to word them
4. Screeners and target audiences
5. Panel size and sampling
6. Custom markets
7. Pitfalls

## 1. Why personas decide the result

In the paper, removing demographic conditioning kept distributions human-looking (answers clustered at 4-5 like real people) but destroyed the ranking signal: correlation attainment fell from ~92% to ~50%. The model without a persona answers as a generic, agreeable consumer and stops reacting to the product's details. A persona makes it weigh the concept against a specific life: budget, age, habits. That is where discrimination between concepts comes from.

## 2. Choosing the source

Best to worst:
1. **A real respondent file** (customer database export, CRM segment, or the sample of a past survey): one persona per real person, as in the paper. `make_panel.py --from-csv file.csv`. Columns become attributes; `age`, `gender`, `income_band`, `region`, `city`, `occupation`, `household`, `education` are rendered into natural sentences, other columns as "Name: value." Never include names, phone numbers, emails or IDs that identify real people; strip them before building personas.
2. **The user's known audience shares** (e.g. "70% women, mostly 25-40, tier-1 cities"): edit or extend a market in `assets/markets.json`, or use `--fix` and `--extra`.
3. **Bundled market defaults** (`us`, `india_urban`, `uk`): rounded approximations for adults, fine for a first screen; say in the report that the panel reflects general-population shares, not the user's customers.

## 3. Attributes: what to include and how to word them

Include:
- **Age** (exact age within the band; the paper found age effects replicated).
- **Financial situation**: income band plus a matter-of-fact budget statement (bundled per market). This is the attribute with the strongest effect in the paper. Avoid dramatic phrasing ("in danger", "desperate"): one such statement produced exaggerated reactions in GPT-4o.
- **Gender, location, household, ethnicity** where relevant to the audience. Include them for realism, but remember their effects were not reliably reproduced.
- **Category usage / screener** (see section 4): the behaviour that makes someone a realistic buyer.

Optional, use with care:
- Occupation, education, life stage (student, new parent, retired).
- Current brand used, purchase frequency, channel (online / kirana / supermarket).

Avoid unless the user explicitly wants to simulate a segment:
- Personality adjectives ("skeptical", "early adopter", "health-obsessed"), values statements, attitudes toward the product category. They are not validated, they steer answers directly, and they make the panel reflect your assumptions instead of testing them. If the user insists, keep them as a separate labelled segment and compare against the plain panel.

Write the persona in the second person, plainly: "You are a 41-year-old man living in a tier-2 city in West India. You live in a joint family. Your household income is Rs 25,000-50,000/month. You manage the household budget carefully, compare prices and offers, and buy new products mainly when they are on discount. You buy hair oil every month."

## 4. Screeners and target audiences

A real concept test only asks people who could plausibly buy. Mirror that:
- `--screener "buy packaged snacks at least weekly"` adds the behaviour to every persona.
- `--fix gender=woman,age_band=25-34` restricts attributes. For a range of bands, build several panels and concatenate, or edit the market file.
- If the user's audience differs by concept (e.g. a men's and a women's product), test each concept on its own relevant panel and do not compare their absolute means directly.

## 5. Panel size and sampling

- The paper's surveys had 150-400 respondents per concept. Use 200 per concept as a default, 100 as the minimum, 300+ when variants are close or when segment breakdowns matter (each segment cell needs ~30+).
- Show every concept to the same respondents (monadic-per-call, but same panel): each call is independent, so there is no order effect, and using the same people across concepts removes panel differences from concept comparisons.
- Quota sampling (`make_panel.py` default) makes each attribute's marginal match the target exactly; attributes are combined at random, so joint patterns (e.g. income rising with age) are not modelled. When joint structure matters, use a real respondent file.
- Two samples per respondent per question (paper). They are averaged per respondent before analysis: the respondent, not the sample, is the unit for confidence intervals.

## 6. Custom markets

Add to `assets/markets.json`:

```json
"my_market": {
  "label": "Who this is",
  "currency": "XXX",
  "attributes": {
    "age_band": {"18-29": 0.3, "30-44": 0.4, "45-65": 0.3},
    "gender": {"woman": 0.6, "man": 0.4},
    "income_band": {"low": 0.3, "middle": 0.5, "high": 0.2}
  },
  "income_statements": {
    "low": "Money is tight; you buy mostly essentials and low-priced brands.",
    "middle": "You can afford some non-essentials if they seem worth it.",
    "high": "Price is rarely the deciding factor for everyday products."
  }
}
```

Age bands must be "lo-hi" so an exact age can be drawn. Shares need not sum to exactly 1; they are normalised.

## 7. Pitfalls

- Same persona text for everyone (or none): positivity bias, no ranking signal.
- Leaking the hypothesis into personas ("you are looking for a natural alternative to chemical shampoos" when testing a natural shampoo): the panel will agree with you.
- Real personal data in personas: never needed; demographics are enough.
- Comparing panels with different screeners as if they were the same population.
