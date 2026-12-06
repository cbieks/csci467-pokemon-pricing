# Final model selection (pre-registered; decision 11)

Selection uses dev numbers only. Timing caveat (added after review): the test run was 21:26:48-21:29:05 PST and this file's filesystem timestamp is 21:29:45, because it was saved together with the run record below; the file alone cannot prove it predates the test numbers. What does hold: the choice follows mechanically from `summary_dev.csv`, XGBoost full tabular was already the Workflow 1 dev best, and the rejected blend scores better on ID test (0.258 vs 0.261). The 0.002 tie margin is set here, not in decision 11, and is below run-to-run noise (thread count alone moves XGB by ~0.006), so XGB vs blend is a tie either way. Sources: `code/results/v2/summary_dev.csv`, `code/results/v2/finetune/preds_*_dev.csv`, `code/results/v2/ablations/summary_{id,time}.csv`.

## Rule
Lowest mean of the two dev log10-RMSEs (ID dev, temporal dev; all printings). If two candidates are within 0.002 of each other, the simpler one wins. Feature sets chosen by ablations are adopted only if their dev improvement CI excludes 0 in at least one setting and they do not hurt the other setting beyond its CI; otherwise the full tabular set stays.

## Candidates (dev log10-RMSE, all printings)
| Method | ID dev | Temporal dev | Mean |
|---|---|---|---|
| Rarity median | 0.828 | 0.555 | 0.692 |
| Rarity x era median | 0.417 | 0.339 | 0.378 |
| Ridge | 0.354 | 0.353 | 0.353 |
| XGBoost (midterm feats) | 0.290 | 0.303 | 0.297 |
| **XGBoost (full tabular)** | **0.268** | **0.213** | **0.2408** |
| Residual XGBoost | 0.284 | 0.315 | 0.300 |
| Residual XGBoost + image | 0.287 | 0.320 | 0.303 |
| Fusion MLP (residual) | 0.290 | 0.310 | 0.300 |
| Fusion MLP (direct) | 0.282 | 0.265 | 0.274 |
| Tabular MLP (direct) | 0.289 | 0.265 | 0.277 |
| Fine-tuned CLIP (image + printing embedding, residual on rarity x era baseline) | 0.334 | 0.319 | 0.326 |
| Blend w*XGB full + (1-w)*fine-tuned | 0.265 (w=0.8) | 0.213 (w=1.0) | 0.2392 |

Blend weight w is chosen per dev split from {0, 0.1, ..., 1}: ID dev -> w=0.8 (used for ID test), temporal dev -> w=1.0 (used for OOD test, i.e. identical to XGBoost there). Its dev numbers are scored on the same rows that picked w, so they are optimistic.

## Decision
**Final model: XGBoost (full tabular).** The blend is 0.0016 lower on the mean, under the 0.002 tie margin, so the simpler model wins; the blend needs a GPU-fine-tuned CLIP model for a gain that exists only on ID dev (on temporal dev the chosen blend is pure XGBoost).

Feature set: full tabular without set/illustrator target encodings (`tabular_option = no_set_illustrator`, chosen on dev). No ablation config qualifies for adoption: the only improvement whose CI excludes 0 is adding set/illustrator encodings on ID CV (-0.004 [-0.005, -0.002]), which hurts temporal dev by +0.151 [+0.120, +0.177]. Dropping species (-0.005 temporal) has a CI that includes 0 [-0.013, +0.002]. Image features never improve either setting.

Frozen settings (from `metrics_dev.json` "chosen", learning_rate 0.05, subsample 0.8, colsample_bytree 0.8, n_jobs 4, seed 0):
- ID test (train on split_id train): max_depth 8, min_child_weight 1, 320 trees.
- OOD test (train on split_ood train): settings from temporal dev, max_depth 6, min_child_weight 5, 872 trees.
- Every other method uses its own dev-chosen settings in the same way (ID dev -> ID test, temporal dev -> OOD test). MLPs train for each seed's dev-chosen epoch count. Fine-tuned CLIP test predictions come from the GPU job as-is (OOD: split_ood train, unfreeze 6, 3 epochs); no refit.

## Test evaluation
One run of `train_v2.py --final-test` for all methods. 95% CIs on test log-RMSE: cluster bootstrap (2000 resamples) over card names (ID test) and sets (OOD test); paired bootstrap CI for final model minus rarity x era median on the same resamples.

## Run record
- Single test run: `train_v2.py --final-test`, started 2026-12-05 21:26:48 -0800, finished 21:29:05 -0800 (137 s, CPU, 4 threads; one torch child crash recovered by checkpoint resume inside the run). Log: `code/results/v2/train_v2_final_test.log`. Outputs: `metrics_test.json`, `summary_test.csv`, `test_predictions.csv`.
- Fine-tune job status `ok`; fine-tuned and blend rows are included as pre-registered (blend w: ID 0.8, OOD 1.0).
- Headline (log10-RMSE, all printings, 95% cluster-bootstrap CI): XGBoost (full tabular) ID test 0.261 [0.246, 0.277], OOD test 0.162 [0.149, 0.173]; minus rarity x era median: ID -0.111 [-0.135, -0.088], OOD -0.045 [-0.070, -0.007].
- **Frozen from here on: nothing is changed based on test results.** Any later edit to models, features or selection is reported as post-hoc and does not replace these numbers. The blend scoring 0.003 lower on ID test does not change the choice.
