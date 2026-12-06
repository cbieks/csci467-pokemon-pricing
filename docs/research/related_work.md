# Related work refresh (final report)

Seven new works, each opened and verified 2026-12-05. BibTeX in `new_refs.bib`. These add to the midterm set (pawlicki2014mtg, perkhounkov2015financial, cse151a_pokemon, zehtab2020multimodal, mei2025art, chen2016xgboost, radford2021clip, tcgdex, pokemontcgapi).

## Collectible-card pricing

**wood2024neural** - Wood et al. 2024, IJSRM (DOI 10.18535/ijsrm/v12i10.ec04).
- What: CNN on card images + text to price Pokemon cards from 1.2M proprietary online auctions (2022-2024), with error estimates; beats a hedonic baseline but is still worse than auction-house experts.
- Challenges: proprietary data, auction (graded/condition-specific) prices, low-tier venue with an industry author (a grading company), so treat numbers cautiously.
- Us vs them: closest task to ours. We use public, reproducible TCGplayer market prices for ungraded cards, frozen CLIP features instead of a trained CNN, an explicit cold-start (new-sets) split, and per-rarity error analysis. Same conclusion to test: does the image add signal beyond structured attributes?

**hughes2022rarity** - Hughes 2022, J. Industrial Economics 70(1).
- What: hedonic analysis of a collectible card game (Magic: The Gathering) showing cards designated rare trade above functionally equivalent substitutes, separating rarity value from scarcity and play value.
- Challenges: identification of a causal rarity premium; needs functionally identical reprints.
- Us vs them: econometric justification for treating printed rarity and printing type as first-class structured features (decision 4) and for separating playability (decision 6) from rarity. We predict rather than identify causal effects, but our per-tier SHAP/ablation story mirrors their rarity-vs-function decomposition.

**gergaud2021superstar** - Gergaud & Verardi 2021, Empirical Economics 60(5).
- What: hedonic/semiparametric study of Pokemon TCG prices; finds a convex link between card "talent" (game stats) and price, plus "superstar" cards with weak stats but high, short-lived prices.
- Challenges: outlier-heavy price distribution; popularity effects not captured by stats.
- Us vs them: supports our log10 target and our playability features (HP, damage per energy), and their "untalented superstars" are exactly the cases our species-popularity and artwork (CLIP) features aim to explain. They model a small, older card set; we model ~35k printings across all eras with an out-of-distribution new-set test.

**heck2026sales** - Heck et al. 2026, PLOS ONE 21(3) e0334289.
- What: one-year eBay field study selling 300 Pokemon cards; descriptive + survival (Cox) analysis of what sells and how fast. Prices are highly skewed (median 1.95 EUR); rare and holofoil cards dominate revenue. Also tried an LLM (Perplexity) for price ranges.
- Challenges: small convenience sample, one country, vintage-heavy, no predictive model.
- Us vs them: independent evidence for our heavy-tailed target and for rarity/holofoil as main drivers. We predict price at scale with ML instead of measuring liquidity; their LLM price lookup is a retrieval baseline we do not use because it would leak market prices.

## Images + structured features for pricing

**law2019lookaround** - Law, Paige & Russell 2019, ACM TIST 10(5) (arXiv 1807.07155).
- What: house prices in London from hedonic features plus deep visual features from street-view and aerial images; compares linear vs non-linear fusion and tests on unseen boroughs.
- Challenges: images capture hard-to-measure amenities; must generalize to new regions.
- Us vs them: same structure as our problem (strong tabular hedonic core + images for intangible appeal) and same evaluation idea (held-out groups, like our new-set OOD split). They fine-tune a CNN end to end; we keep CLIP frozen and fuse via XGBoost on PCA features and a small fusion MLP, which is cheaper and fits a ~35k-row dataset.

**tang2024bag** - Tang et al. 2024, arXiv 2412.16243.
- What: benchmark of 22 image/text/tabular datasets (including a cellphone price task) comparing fusion strategies (early/late fusion, tabular-to-text, missing-modality handling) and distilling a recipe.
- Challenges: no single fusion strategy wins everywhere; missing modalities are common.
- Us vs them: guides our fusion choices. We compare the two cheapest options they discuss (frozen embedding as tabular features for GBDT vs a late-fusion MLP) and must handle cards without images (~18.2k of the cards have images) with a missing indicator rather than dropping rows.

**grinsztajn2022tree** - Grinsztajn, Oyallon & Varoquaux 2022, NeurIPS Datasets & Benchmarks (arXiv 2207.08815).
- What: 45-dataset benchmark showing tree ensembles (XGBoost, RF) beat deep nets on medium-size (~10k) tabular data; NNs struggle with irregular targets and uninformative features.
- Challenges: explains when deep models underperform on tabular data.
- Us vs them: sets the expectation for our fusion MLP vs XGBoost. Our data is in their "medium" regime with many weak features, so XGBoost on [tabular || CLIP-PCA] is the strong baseline and the MLP must beat it to justify itself; a negative result would be consistent with this paper (decision 11 says we report it).

## Searched but not used
- Sports-card and Airbnb ML: only blog posts, GitHub repos, or class-project arXiv papers without images; weaker than the above.
- Shi et al. 2021 (arXiv 2111.02705, multimodal AutoML with text fields): verified but superseded by tang2024bag for our image case.
