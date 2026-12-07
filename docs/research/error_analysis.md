# Error analysis: final model (XGBoost, full tabular), dev only

Data: `code/results/v2/dev_predictions.csv`, column "XGBoost (full tabular)". Sample: `code/results/v2/error_sample.csv`
(50 ID-dev + 12 temporal-dev printings off by >2x, `random_state=467`). Each row was checked against its metadata and its
card image (5 had no image). User spot-check list: `docs/research/error_analysis_spotcheck.md`.

## Scale
- ID dev: 598 of 3,033 printings (19.7%) are off by >2x, down from 23.8% for the midterm-feature XGBoost on the same rows. Overs and unders are balanced (305 / 293).
- Temporal dev: 266 of 2,256 (11.8%; midterm features 27.0%). 71% of these are **over**predictions, most on cards under $5.

## Categories (50 ID-dev sample; 12 temporal-dev in brackets)
| Category | ID n | over / under | median pred/true | Temporal |
|---|---|---|---|---|
| A. Art-defined premium inside a high tier (full art, gold, special numbering, IR art) | 9 | 2 / 7 | 0.25x | 9 (4 over / 5 under) |
| B. Vintage (pre-2011) scarcity misread | 18 | 15 / 3 | 2.3x | 0 |
| C. Modern low-value cards overpredicted near the bulk floor | 8 | 8 / 0 | 2.6x | 1 |
| D. Competitive demand the features miss (staple trainers, special energy, meta Pokemon) | 7 | 0 / 7 | 0.32x | 1 |
| E. Promos and special products | 6 | 5 / 1 | 2.8x | 0 |
| F. Unexplained | 2 | 0 / 2 | 0.37x | 1 |

- **A (largest dollar errors):** gold secret Ultra Ball, Plasma Freeze, holo: $1,200 true vs $58 predicted. Triumphant "FOUR" Alph Lithograph: $140 vs $16. Full-art Gengar EX, Phantom Forces: $822 vs $221. Full-art Supporters (Crispin $7.10 vs $1.21, Elesa's Sparkle $14.85 vs $3.71) are underpredicted 4-6x. In the other direction, SIR Ariana ($11.64 vs $26) and rainbow Kabu are overpredicted. On temporal dev, Illustration Rares of cute or starter species are underpredicted (Oshawott IR, White Flare: $70.83 vs $21.51), while full-art Ultra Rare trainers from Prismatic Evolutions are overpredicted about 3x (Larry's Skill: $0.64 vs $2.02). A rarity label never seen in training breaks the model: Zekrom ex Black White Rare, $588 vs $16.
- **B:** the model still prices vintage cards by age. Legend Maker Gengar reverse holo: $250 vs $636. Hidden Legends Chinchou reverse holo: $11.13 vs $28.96. Great Encounters Beedrill: $1.35 vs $4.39. The few underpredictions are scarce e-card printings (Expedition Rattata reverse holo: $75 vs $33; Aquapolis Sudowoodo: $62.62 vs $24.75).
- **C:** modern commons predicted at 2.5x their price: White Flare Woobat $0.05 vs $0.13, Temporal Forces Centiskorch $0.05 vs $0.13, Cosmic Eclipse Tangrowth $0.08 vs $0.21. The dollar errors are cents.
- **D:** Blacephalon, Unbroken Bonds (a 2019 meta deck): $5.45 vs $0.64. Prism Energy: $2.81 vs $0.89. Superior Energy Retrieval: $1.14 vs $0.55. Arven reverse holo: $0.54 vs $0.26. Temporal: Latias ex, $6.15 vs $1.63. Legality and attack stats do not say which cards are actually played.
- **E:** POP Series 3 Vaporeon: $37.46 vs $143. SM promo Pikachu & Zekrom GX: $34.68 vs $97.33. Hidden Fates Vaporeon: $1.73 vs $5.57. Mass-distributed promos and reprint-heavy special sets are overpredicted.
- **Chase species are over-represented:** 6 of 50 sampled errors (12%) versus 4% of dev, and 4 of the 6 are overpredicted.

## Whole-dev patterns (bias = mean log10 pred - true; ID / temporal)
- **By price band:** <$0.32 +0.05 / +0.04; $0.32-1 +0.09 / +0.09; $1-5 +0.00 / **+0.22**; $5-20 -0.08 / +0.05; $20-100 -0.10 / -0.22; >$100 **-0.22 / -0.49**. A regression of predicted on true has slope 0.91 (ID) and 0.93 (temporal); the midterm-feature model's slopes are 0.89 and 0.78.
- **By printing:** small in ID (-0.01 to +0.02); holofoil has the highest RMSE (0.30). Temporal: all printings +0.03 to +0.05, holofoil RMSE 0.32 vs 0.13 for reverse holo.
- **By tier:** ID tier 6 (Ultra / Illustration Rare) RMSE 0.37 vs 0.27 overall. Temporal tier 6 bias +0.08, 44% off >2x. Within it, SV "Ultra Rare" is +0.22 while Illustration Rare is +0.02 but with RMSE 0.37. Black White and Mega Hyper Rare (6 rows) average -1.2.
- **By era (ID):** pre-2011 RMSE 0.29 (25% off >2x) vs 0.26 (18%) for 2011+. Pre-2011 normal printings are biased +0.05.
- **Chase species:** ID bias +0.00 (midterm features -0.15), but 35% are off by >2x versus 19% for other species. Temporal bias +0.11.

## Midterm categories: fixed or not
1. **Full/alt art behind a generic rarity: remains.** It is still the largest dollar error, and the image features did not help (ablations). It now also runs the other way: uniform SIR/UR tiers overpredict cheap full-arts.
2. **Bulk floor: partly fixed.** The $0.32-1 bias fell from +0.12 to +0.09 (+0.11 for midterm features on these rows), and big overpredictions of cards under $5 fell from 21/50 to 18/50 in the sample. Vintage overpricing (B) persists.
3. **Promos / special products: remains** (8/50 then, 6/50 now). Promo-set printings are 41% off by >2x vs 19% overall.
4. **Shrinkage: reduced, not gone.** The >$100 bias went from -0.31 to -0.22 (-0.28 for midterm features on these rows). On new sets it is still -0.49.

## Expected vs surprising
- **Expected:** A and E remain, because the deciding information is not on the card or not in the tabular features.
- **Surprise 1:** a new category, D, competitive demand, shows up even with the playability group. Legality is a weak stand-in for deck usage.
- **Surprise 2:** temporal errors are mostly overpredictions of cheap new-set cards ($1-5 bias +0.22): heavily reprinted sets such as Prismatic Evolutions sell below what their tier implies.
- **Surprise 3:** fixing the chase bias in ID (-0.15 to 0.00) did not reduce chase-species variance. Popularity sets the level, but whether a card is a chase depends on the specific card.
