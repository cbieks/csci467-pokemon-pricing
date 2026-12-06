# Experiment log

One line per run: date | split | method | features | metric(s) | note. Dev results only until the final test run.

| Date | Split | Method | Features | Dev log-RMSE | Note |
|---|---|---|---|---|---|
| 2026-11 | ID | XGBoost (midterm) | midterm 102 | 0.304 | one row per card; test 0.325, OOD 0.312 |
| 2026-12-05 | ID dev (printings) | train_v2.py, 8 methods | v2 groups | best XGBoost full tabular 0.266 (primary 0.268); rarity x era 0.416, Ridge 0.354, XGB midterm feats 0.294, resid XGB 0.284, + image 0.285, fusion MLP 0.288 +- 0.001 (3 seeds) | set/illustrator TE dropped on dev (0.274 -> 0.266); images do not help on dev |
| 2026-12-05 | temporal dev | train_v2.py, 8 methods | v2 groups | best XGBoost full tabular 0.211 (primary 0.249, within-2x 0.88); rarity x era 0.339, XGB midterm feats 0.413 (bias +0.26), resid XGB 0.311, + image 0.319, fusion MLP 0.309 +- 0.001 | te_set is the culprit: unseen sets get the prior (all-tabular XGB 0.40, bias +0.29); residual-from-baseline models inherit the baseline's new-set bias |
| 2026-12-05 | ID dev (cards.csv) | midterm XGBoost rebuilt (pytest) | midterm 102 | 0.3044 saved (n_jobs=-1, 22 threads); 0.3070 at n_jobs=1, 0.3002 at 4 | XGBoost row subsampling depends on thread count: midterm reproduces exactly only at n_jobs=-1; v2 numbers are at n_jobs=4 |
| 2026-12-05 | ID dev / temporal dev (printings) | train_v2.py after review fixes, 8 methods | v2 groups minus n_printings_of_card; log_reprint_asof; name_key OOF folds | best XGBoost full tabular: ID 0.268 (primary 0.272), temporal 0.213 (primary 0.250); resid XGB 0.284 / 0.315, + image 0.287 / 0.320, fusion MLP 0.290 / 0.310; XGB midterm feats 0.290 / 0.303 | Selection numbers (dev drives early stopping and every choice). within-2x now counts exactly 2x as inside (baselines +0.002 to +0.035). Midterm-feature XGB on temporal moved 0.413 -> 0.303 only because name_key changed the te_set OOF folds: with set TE its temporal grid spans 0.30-0.39, i.e. unstable. Two runs identical (3 torch child crashes recovered by resume). |
