# Pricing Pokémon

CSCI 467 (USC, Fall 2026) course project by Cameron Bieker. Predicts the TCGplayer market price of an English Pokémon TCG card from its printed attributes (and, for the final report, its artwork).

## Data

- Source: [TCGdex API](https://tcgdex.dev) (`https://api.tcgdex.net/v2/en`), snapshot of November 2, 2026.
- `data/raw/` (not committed) holds the cached JSON responses. Running `fetch_data.py` today gives *current* prices, not the November 2 snapshot, so the committed processed files below are what reproduce the reports.
- Midterm: `data/cards.csv`, 19,080 priced cards (one row per card) with features, target (`log_price`) and splits (`split_id`, `split_ood`).
- Final report (dataset v2) needs these committed files; none can be regenerated without `data/raw/` or the network:
  - `data/printings.csv`: one row per (card, TCGplayer printing), 32,454 rows, with printing, rarity-taxonomy, playability, product and image features, `name_key` (spelling-insensitive name) and three splits (`split_id`, `split_ood`, `split_time`). Its primary-printing rows reproduce `cards.csv` exactly.
  - `data/external/popularity.csv` (+ `raw/` source copies): species popularity, rebuilt offline by `fetch_popularity.py`.
  - `data/features/clip_vitb32.npz`, `clip_zeroshot.csv`: frozen CLIP embeddings and zero-shot scores (needs `data/images/`, which is not committed; images downloaded 2026-12-05).

## Reproduce

Run from this `code/` folder.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows; use .venv/bin/python elsewhere

# 1. Download sets and cards (~10 min, ~21k requests, resumable)
.venv/Scripts/python src/fetch_data.py

# 2. Flatten raw JSON into data/cards.csv and assign splits
.venv/Scripts/python src/build_dataset.py

# 3. Train baselines, Ridge, XGBoost; tune on dev; evaluate on ID and OOD test sets
.venv/Scripts/python src/train.py

# Final report, steps 4-7 only if you have data/raw/ (else use the committed outputs)
# 4. Per-printing dataset v2 -> data/printings.csv (reads raw cache + cards.csv; seconds)
.venv/Scripts/python src/build_dataset_v2.py
# 5. Species popularity -> data/external/popularity.csv (offline from data/external/raw/; --refresh re-downloads)
.venv/Scripts/python src/fetch_popularity.py
# 6. Card images -> data/images/ (~1 GB, resumable)
.venv/Scripts/python src/fetch_images.py
# 7. CLIP features -> data/features/ (~30 min on CPU, resumable; first run downloads the open_clip weights)
.venv/Scripts/python src/image_features.py

# 8. 8 methods on printings.csv, tuned on ID dev and temporal dev (~11 min on 4 CPU threads)
.venv/Scripts/python src/train_v2.py            # add --quick for a ~1 min smoke test
# Test sets: ONCE, at the very end (decision 11). Uses choices saved in results/v2/metrics_dev.json.
# .venv/Scripts/python src/train_v2.py --final-test

# Price calculator (uses results/v2/models/best.pkl; --card-id reads data/raw/ if present, else printings.csv)
.venv/Scripts/python src/predict.py --card-id base1-4
.venv/Scripts/python src/predict.py --card-id sv03.5-199 --printing holofoil
.venv/Scripts/python src/predict.py --image my_card.webp --name Pikachu --category Pokemon \
    --rarity "Illustration rare" --printing holofoil --set-id sv08 --dex-id 25 --hp 70

# Tests (~30 s, CPU): split leakage, price-column ban, OOF encodings, determinism, midterm regression
.venv/Scripts/python -m pytest -q
# Slow/opt-in: exact midterm XGBoost check (uses every core, as the midterm run did)
# PKMN_ALL_CORES=1 .venv/Scripts/python -m pytest -q -m slow
```

Every script defaults to CPU and hides CUDA before importing torch (`CUDA_VISIBLE_DEVICES=-1`: an empty value is a no-op on Windows); pass `--device cuda` only when the NVIDIA GPU is free (`--device xpu` needs an Intel build of PyTorch, which the venv does not have). XGBoost results depend on the thread count (row subsampling), so v2 numbers reproduce at `n_jobs=4` and the midterm's at `n_jobs=-1`.

`requirements.txt` pins torch 2.6.0; the plain PyPI wheel is CPU-only on Windows, which is all the results need (the CUDA build is optional, see the comment in the file).

Full runs died intermittently with native access violations on the dev machine (in torch `backward()` even in a torch-only process, and once in XGBoost). So `train_v2.py` never imports torch: the fusion MLP runs in a child process (`src/models_mlp.py`) that checkpoints every fit and is retried automatically. Finished dev splits and fits are cached in `results/v2/cache/` (gitignored, keyed by hashes of data and code); if the main process itself crashes, rerun the same command and it resumes. Each fit is seeded, so resumed runs give the same numbers.

Dev numbers are *selection* results: dev drives early stopping, every grid and the feature-set choice, so they are optimistic. Headline numbers come only from the single `--final-test` run, which refits with the frozen settings and never sees test labels during fitting. `within_2x` counts an error of exactly 2x as inside (the midterm `train.py` uses a strict `<`; its numbers are left as published).

`train_v2.py` writes to `results/v2/`: `metrics_dev.json` (all/primary/per-printing/per-tier metrics per method and split, chosen settings, MLP per-seed RMSE), `summary_dev.csv`, `dev_predictions.csv` (one row per dev printing, one column per method), `*_grid_{id,time}.csv` (dev sweeps), `models/best.pkl` (best ID-dev model for `predict.py`), `train_v2.log`. Feature groups live in `src/features.py` (`GROUPS`), the fusion MLP in `src/models_mlp.py`.

`train.py` writes to `results/`:

| File | Contents |
|---|---|
| `metrics.json` | Dev/test/OOD metrics per method, per-rarity RMSE, chosen hyperparameters |
| `ridge_grid.csv`, `xgb_grid.csv` | Dev-set hyperparameter sweeps |
| `xgb_importance.csv` | XGBoost gain importance |
| `dev_predictions.csv` | XGBoost dev predictions |
| `dev_error_sample.csv` | Random sample of 50 dev cards off by more than 2x (error analysis) |
| `figures/` | `price_hist.pdf`, `rarity_rmse.pdf` |

All randomness is seeded (`SEED = 0`).
