# Headline claims for the final report (Workflow 2 synthesis)

All numbers are log10-RMSE unless marked. CIs are 95%. Test numbers come from the single frozen run (`code/results/v2/metrics_test.json`, `summary_test.csv`, `test_predictions.csv`). CI types:
- **ID test:** cluster bootstrap over 409 card names.
- **OOD test:** cluster bootstrap over 5 sets. These intervals are coarse.
- **Ablations:** bootstrap over 15 seed x fold cells for ID, which is anti-conservative (a lower bound on uncertainty); cluster bootstrap over 7 sets for temporal dev.

Three skeptic reviews were reconciled against the files. Every claim below reproduces from the saved outputs.

## Claims, by importance

1. **The final model beats the rarity x era lookup, in-distribution and on new sets. This reverses the midterm.**
   - **ID test:** XGBoost (full tabular) scores 0.261 [0.246, 0.277] vs 0.372 for the lookup. Paired difference −0.111 [−0.135, −0.088].
   - **OOD test** (5 sets after 2025-11-02, 1,142 printings): 0.162 [0.149, 0.173] vs 0.207. Paired difference −0.045 [−0.070, −0.007].
   - **OOD robustness:** the final model is better on 4 of 5 sets; on me05 it is worse (0.155 vs 0.147). Dropping any one set leaves the gap between −0.024 and −0.053. Most of the gain comes from tier 6 (Ultra/Illustration Rare) and tier 8 (SIR) printings.
   - **Midterm comparison:** on the midterm-comparable OOD primary subset, the lookup reproduces the midterm's 0.239 exactly. The final model scores 0.182 there; the midterm XGBoost scored 0.312.
   - *Sources:* `metrics_test.json`, `test_predictions.csv` (per-set numbers recomputed), `report/main.tex` (midterm values).
   - *Wording:* "consistent improvement in direction; the effect size is uncertain (5 sets)".

2. **The midterm's cold-start failure came from the set and illustrator target encodings.** A new set has no encoding history.
   - **Dropping them:** temporal-dev XGBoost goes from 0.338 to 0.213 (`xgb_full_grid_time.csv`).
   - **Adding them back** in the ablations: +0.151 [+0.120, +0.177], and within-2x falls by 0.358 (`ablations/summary_time.csv`).
   - **Replication on OOD test:** the midterm-feature XGBoost, which still has them, overpredicts OOD test by +0.128 and scores 0.267, worse than the lookup.
   - **In-distribution they are roughly neutral:** −0.004 in ablation CV, but +0.007 on the single ID-dev split (0.275 vs 0.268).

3. **Set age and printing type carry most of the signal; external popularity is the most useful new group.**
   - **Leave-one-group-out, ID CV / temporal dev:**
     - printing +0.111 [+0.108, +0.114] / +0.026 [+0.013, +0.039]
     - era +0.047 [+0.045, +0.050] / +0.012 [+0.002, +0.020]
     - popularity +0.021 [+0.018, +0.024] / +0.006 [+0.002, +0.010]
   - **Popularity alone** added to the core rarity + era + printing set recovers 78% (ID) and 60% (temporal; 0.602 from ablations/summary_time.csv) of the gap between core and full.
   - **SHAP shares, ID / temporal:** era 35.8% / 37.4%, printing 22.3% / 20.2%.
   - *Sources:* `ablations/summary_{id,time}.csv`, `shap/shap_groups.csv`.
   - *Caveats:*
     - The printing effect is partly mechanical: printings of one card share every other feature, so printing is the only thing that separates them.
     - Age is a set-age / vintage effect, not prices rising over time.
     - Use the ablation-internal "full" model (0.274 / 0.217) as the reference for these deltas, not train_v2's 0.268 / 0.213.

4. **Popularity removed the chase-species underpricing, but chase-species errors are still wide.**
   - **Bias on the same ID-dev rows:** −0.15 for the midterm-feature model, +0.00 for the final model.
   - **Spread:** 35% of chase-species printings are still off by more than 2x, vs 19% for other species.
   - **New sets:** temporal-dev bias is +0.11.
   - *Source:* `docs/research/error_analysis.md`.

5. **Card art adds little on top of the tabular features.**
   - **Frozen CLIP features** (zero-shot scores, PCA-8/16/32) never improved dev error. ID changes were +0.001 to +0.004; temporal changes were +0.003 to +0.010 with CIs that include 0 (`ablations/summary_*.csv`).
   - **Inside the MLPs,** CLIP adds 0.007 on ID dev and 0.000 on temporal dev (`summary_dev.csv`).
   - **Fine-tuned CLIP** (image plus a printing embedding, predicting the residual on the rarity x era lookup) beats the lookup on test: ID 0.319 vs 0.372, OOD 0.177 vs 0.207. It trails XGBoost, and there is no image-free control.
   - **Blend with XGBoost:** 0.0016 better on mean dev, a tie, so it was not adopted.

6. **Gradient-boosted trees beat the MLPs on dev and on ID test, but not clearly on OOD test.**
   - **Dev:** XGBoost leads the best MLP by 0.014 (ID) and 0.052 (temporal). Seed std is at most 0.008.
   - **ID test:** XGBoost 0.261 vs MLPs 0.281–0.283.
   - **OOD test:** the residual fusion MLP is statistically tied with XGBoost (0.166 [0.142, 0.184] vs 0.162).
   - No paired CIs were computed between learned models; use "tied" or "ahead on dev and ID test".

7. **The residual target is a mixed result.**
   - **Temporal dev:** it hurt. Residual vs direct XGBoost 0.315 vs 0.213; residual vs direct fusion MLP 0.310 vs 0.265.
   - **OOD test:** the MLP ordering flips (residual 0.166 vs direct 0.214; direct MLPs have bias of about +0.09).
   - **Reading:** a residual target is only as good as the lookup's estimate of the new era's price level. The lookup scores 0.339 on temporal dev but 0.207 on OOD test.

8. **The remaining errors come from information that is not printed on the card.** This claim is provisional until the user spot-check is done.
   - **Categories** in a sample of 50 ID-dev errors over 2x: vintage scarcity 18, art-defined premium inside a tier 9, bulk-floor overprediction 8, competitive demand 7, promo distribution 6, unexplained 2.
   - **High-end shrinkage:** cards over $100 are biased −0.22 (ID) and −0.49 (temporal).
   - **Overprediction on new sets:**
     - OOD tier 6 bias is +0.087.
     - OOD holofoil bias is +0.061.
     - The final model's OOD bias is positive in 3 of 5 sets, up to +0.107 on me02.
   - *Sources:* `error_analysis.md`, `error_sample.csv`, `metrics_test.json`.

## What not to claim
- **Pre-registration:** do not say the selection was "timestamped before test". The selection file was saved 40 s after the test run ended. Say instead that the rule uses dev only, the choice reproduces from `summary_dev.csv`, and the rejected blend did better on ID test.
- **XGBoost vs blend:** this is a tie (0.0016 on dev, below noise), not a win under the rule. Any mention of the blend's 0.003 ID-test edge is post-hoc.
- **Rankings among learned models:** do not rank the final model above residual XGBoost, the blend or the residual fusion MLP on test. They are tied within the CIs, and no paired CIs exist.
- **Images:** do not say "images hurt", "CIs exclude 0" for small ID deltas, or "the art makes SIR/Ultra Rare worse". The ID intervals are anti-conservative, and the tier comparisons are 33 uncorrected tests with 7-set CIs. Say "no detectable benefit".
- **Fine-tuned CLIP:** do not call it "image only". It also gets a printing embedding and the rarity x era baseline.
- **Residual target:** do not say "the residual target fails on new sets" or "residual models inherit the baseline's bias" as a general finding; claim 7 shows it depends on the split.
- **Dev vs OOD test:** do not compare OOD test numbers with dev numbers. OOD test is easier (lookup 0.207 vs 0.339), and split_ood train includes the temporal-dev era.
- **ood_tier_rmse.pdf caption:** do not use "Ultra/Illustration Rares are the hardest tier for every method". On OOD, SIR is harder for the lookup (0.455), fine-tuned CLIP (0.379) and the fusion MLP (0.299). Tier 6 is hardest only for the final model (0.273 vs 0.240).
- **SHAP caption:** do not say "rarity structure picks up the difference". Popularity loses 4.2 share points; rarity structure gains 2.3, card basics 1.9 and age 1.6. Also, the ID and temporal SHAP come from two different models, so the comparison is descriptive.
- **Weak signals:** do not headline the species drop helping on temporal (−0.005, CI includes 0) or the Hyper Rare image gain (n = 20).
- **Card grid:** do not present the card_grid worst errors (Ultra Ball Plasma Freeze $1,199, Chimecho δ $900, Pidove reverse holo $23) as typical. They may be price-data quirks.
- **Within-2x footnote:** baseline within-2x in `summary_test.csv` (0.703 / 0.891) cannot be reproduced exactly from the 5-decimal `test_predictions.csv`, because exact-2x ties count as within. Cite the summary values.
- **Printing premium multipliers** (for example, reverse holo 2.2x modern vs 7.3x vintage) have no repo script behind them. Leave them out unless one is added.
