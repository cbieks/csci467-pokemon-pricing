# Pricing Pokémon

CSCI 467 (USC, Fall 2026) course project by Cameron Bieker: predicting the TCGplayer market price of English Pokémon cards, one price per (card, printing), from rarity, printing, era, species popularity and artwork.

## Results

log10-RMSE (lower is better) with 95% confidence intervals. Each test set was scored once.

| Method | ID test (3,427 printings) | New-sets test (5 sets, 1,142 printings) |
|---|---|---|
| Rarity × era lookup (baseline) | 0.372 [0.345, 0.401] | 0.207 [0.157, 0.240] |
| XGBoost, midterm features | 0.294 [0.269, 0.324] | 0.267 [0.250, 0.289] |
| **XGBoost, full tabular (final)** | **0.261 [0.246, 0.277]** | **0.162 [0.149, 0.173]** |

The final model is within a factor of two on 82% of ID-test and 93% of new-set printings. All 12 methods are in [`summary_test.csv`](code/results/v2/summary_test.csv).

## What is here

| Path | Contents |
|---|---|
| [`code/src/`](code/src/) | All code: data pipeline, models, evaluation, figures |
| [`code/data/printings.csv`](code/data/printings.csv) | Final dataset: 32,454 (card, printing) rows with features, price and splits |
| [`code/data/cards.csv`](code/data/cards.csv) | Midterm dataset: 19,080 cards, one price each |
| [`code/data/raw_snapshot.tar.gz`](code/data/raw_snapshot.tar.gz) | Original [TCGdex](https://tcgdex.dev) download, November 2, 2026 |
| [`code/results/`](code/results/) | Saved metrics, predictions and grids (midterm at the top level, final report in `v2/`) |
| [`code/tests/`](code/tests/) | 159 tests: leakage, splits, encodings, determinism |
| [`report/`](report/) | LaTeX source of the report |
| [`docs/`](docs/) | Decisions, experiment log and research notes |

Card images (about 1.5 GB) are not committed; `fetch_images.py` downloads them. The CLIP features computed from them are committed.

## Reproducing the report

**[`code/README.md`](code/README.md) is the full, ordered list of commands**, with setup and runtimes. Run them from `code/`. The step numbers below refer to it.

| In the report | Command | Step |
|---|---|---|
| Dataset | `build_dataset.py`, `build_dataset_v2.py` | 1, 2, 4 |
| Table 1, printing premiums | `printing_premiums.py` | 14 |
| Table 2, hyperparameter searches | `train_v2.py`; `finetune_clip.py` for the CLIP row | 8, 9 |
| Table 3, main results | `train_v2.py` (dev), `train_v2.py --final-test` (test) | 9, 10 |
| Figure 1, ablations | `ablations.py`, then `make_figures.py` | 11, 13 |
| Figure 2, error by rarity tier | `make_figures.py` | 13 |
| Figure 3, card grid | `make_figures.py` (needs the images) | 6, 13 |
| SHAP shares (Section 5) | `explain.py` | 12 |
| Table 4, per-set results and error rates | `report_numbers.py` | 15 |

Quick start:

```bash
cd code
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows; use .venv/bin/python elsewhere
.venv/Scripts/python -m pytest -q                         # run the tests
.venv/Scripts/python src/predict.py --card-id base1-4     # price a card
```

## Syncing the report with Overleaf

`report/` is a `git subtree` of the Overleaf project.

```bash
git remote add overleaf https://git@git.overleaf.com/6ac45295680c200d763eea34   # once per clone
git subtree pull --prefix report overleaf main   # bring in edits made in Overleaf
git subtree push --prefix report overleaf main   # send local edits to Overleaf
```

Overleaf authenticates with username `git` and an Overleaf Git token as the password.
