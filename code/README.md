# Pricing Pokémon

CSCI 467 (USC, Fall 2026) course project by Cameron Bieker. Predicts the TCGplayer market price of an English Pokémon TCG card from its printed attributes (and, for the final report, its artwork).

## Data

- Source: [TCGdex API](https://tcgdex.dev) (`https://api.tcgdex.net/v2/en`), snapshot of November 2, 2026.
- `data/raw_snapshot.tar.gz` is the original download: every cached JSON response from November 2, 2026. Unpack it with `tar xzf data/raw_snapshot.tar.gz` (from `code/`) to get `data/raw/`. Running `fetch_data.py` instead gives *current* prices.
- Midterm: `data/cards.csv`, 19,080 priced cards (one row per card) with features, target (`log_price`) and splits (`split_id`, `split_ood`).
- Final report (dataset v2) needs these committed files; all are committed, so training needs no rebuild:
  - `data/printings.csv`: one row per (card, TCGplayer printing), 32,454 rows, with printing, rarity-taxonomy, playability, product and image features, `name_key` (spelling-insensitive name) and three splits (`split_id`, `split_ood`, `split_time`). Its primary-printing rows reproduce `cards.csv` exactly.
  - `data/external/popularity.csv` (+ `raw/` source copies): species popularity, rebuilt offline by `fetch_popularity.py`.
  - `data/features/clip_vitb32.npz`, `clip_zeroshot.csv`: frozen CLIP embeddings and zero-shot scores (needs `data/images/`, which is not committed; images downloaded 2026-12-05).

## Reproduce

Run from this `code/` folder. Runtimes are wall-clock on the dev machine (22 logical cores, RTX 4050). A fresh-clone check on 2026-12-05 (steps 2-5, 9, 11-13, predict.py, tests; step 7 only re-scored, plus a 64-image embedding spot check; step 8 only smoke-tested) reproduced every saved CSV/JSON byte-for-byte, except `seconds`/`runtime_s` timing fields; PDFs match apart from their `CreationDate`. On 2026-12-06 a fresh clone also rebuilt both datasets from `raw_snapshot.tar.gz` without changes (steps 1, 2, 4) and passed the tests.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows; use .venv/bin/python elsewhere
# Step 8 (fine-tuning) needs the CUDA torch build instead: add --extra-index-url https://download.pytorch.org/whl/cu124

# --- Midterm ---
# 1. Unpack the Nov 2 snapshot -> data/raw/ (needed by steps 2, 4 and 6)
tar xzf data/raw_snapshot.tar.gz
#    It was originally downloaded with fetch_data.py (~10 min); running that now gives today's prices instead.
# .venv/Scripts/python src/fetch_data.py
# 2. Flatten raw JSON -> data/cards.csv with splits (~5 s)
.venv/Scripts/python src/build_dataset.py
# 3. Midterm baselines, Ridge, XGBoost, dev tuning, ID/OOD test -> results/metrics.json, results/figures/ (~1 min, all cores)
.venv/Scripts/python src/train.py
#    report/figures/{price_hist,rarity_rmse}.pdf are copies of results/figures/ (copy by hand after a rerun)

# --- Final report: data (steps 4-7; the outputs are committed, so these only re-derive them) ---
# 4. Per-printing dataset v2 -> data/printings.csv (needs data/raw/ + cards.csv; ~10 s)
.venv/Scripts/python src/build_dataset_v2.py
# 5. Species popularity -> data/external/popularity.csv (offline from data/external/raw/; --refresh re-downloads; ~1 s)
.venv/Scripts/python src/fetch_popularity.py
# 6. Card images -> data/images/ (~1.5 GB, resumable; needed by steps 7, 8, 11 and predict.py --card-id art)
.venv/Scripts/python src/fetch_images.py
# 7. Frozen CLIP features -> data/features/ (~30 min CPU; only embeds images missing from the npz, so with the
#    committed npz it just re-scores the zero-shot prompts in ~5 s; first run downloads the open_clip weights)
.venv/Scripts/python src/image_features.py

# --- Final report: models (dev only until step 10) ---
# 8. Fine-tuned CLIP stretch goal, GPU (~32 min on an RTX 4050, fp16; every epoch checkpointed in
#    results/v2/finetune/ckpt/, rerun the same command to resume). Grid over unfreeze depth on both dev splits,
#    pick per split, write dev/test predictions (test labels are never read), then metrics + config.
#    results/v2/finetune/drive.sh is the exact driver used (it hardcodes a path and a deadline). Not bit-exact
#    across GPUs; step 10 reads its committed preds_*.csv.
for u in 2 4 6; do .venv/Scripts/python src/finetune_clip.py --split time --unfreeze $u --no-write-preds; done
for u in 2 4 6; do .venv/Scripts/python src/finetune_clip.py --split id --unfreeze $u --no-write-preds; done
.venv/Scripts/python src/finetune_clip.py --select          # -> selection_{time,id}.json (chose 6 and 6)
.venv/Scripts/python src/finetune_clip.py --split time --unfreeze 6
.venv/Scripts/python src/finetune_clip.py --split id --unfreeze 6
.venv/Scripts/python src/finetune_clip.py --split ood --unfreeze 6   # epochs from the time-dev run
.venv/Scripts/python src/finetune_clip.py --finalize        # -> finetune/metrics_dev.json, config.json
# 9. 10 methods tuned on ID dev and temporal dev -> results/v2/metrics_dev.json etc. (~20 min, 4 CPU threads;
#    the MLP child process may crash with 0xC0000005 and is restarted automatically; numbers are unaffected)
.venv/Scripts/python src/train_v2.py            # add --quick for a ~1 min smoke test
# 10. Test sets: ONCE, at the very end (decision 11); already run 2026-12-05 21:26, see
#     docs/decisions/final_model_selection.md. Do not rerun. Reads frozen choices from metrics_dev.json and
#     finetune/preds_*.csv -> metrics_test.json, summary_test.csv, test_predictions.csv (~2.5 min CPU)
# .venv/Scripts/python src/train_v2.py --final-test
# 11. Feature-group ablations with CIs (dev only) -> results/v2/ablations/ (~18-20 min, 8 CPU threads;
#     per-cell pickles in ablations/cache/ make a crashed run resume, delete that folder after any code change)
.venv/Scripts/python src/ablations.py           # --quick: smoke test
# 12. TreeSHAP of the final XGBoost (loads the fitted models from step 9's results/v2/cache/, so run step 9
#     first in a fresh clone; dev only, ~10 s) -> results/v2/shap/
.venv/Scripts/python src/explain.py
# 13. Report figures from saved outputs (needs steps 10-12 and data/images/; ~5 s) ->
#     report/figures/{ablations,ood_tier_rmse,shap_groups,card_grid}.pdf + results/v2/card_grid_cards.csv;
#     --png DIR writes previews
.venv/Scripts/python src/make_figures.py
# 14. Within-card printing premiums for the report's Table 1 (excludes both test splits; ~5 s) ->
#     results/v2/printing_premiums.csv
.venv/Scripts/python src/printing_premiums.py
# Error analysis (docs/research/error_analysis.md): results/v2/error_sample.csv was drawn in pandas from
# dev_predictions.csv (rows off by >2x, 50 ID + 12 temporal, random_state=467) and labelled by an AI assistant.
# 15. Remaining report numbers, from saved predictions: per-set and leave-one-set-out OOD results, dev error rates,
#     chase-species and >$100 bias, Table 4 counts, error-sample draw check -> results/v2/report_numbers.txt (~5 s)
.venv/Scripts/python src/report_numbers.py

# Price calculator (results/v2/models/best.pkl, the final XGBoost trained on split_id train; rewritten by step 9;
# --card-id reads data/raw/ if present, else printings.csv; ~5 s)
.venv/Scripts/python src/predict.py --card-id base1-4
.venv/Scripts/python src/predict.py --card-id sv03.5-199 --printing holofoil
.venv/Scripts/python src/predict.py --image my_card.webp --name Pikachu --category Pokemon \
    --rarity "Illustration rare" --printing holofoil --set-id sv08 --dex-id 25 --hp 70

# Tests (~40 s, CPU): split leakage, price-column ban, OOF encodings, determinism, midterm regression
.venv/Scripts/python -m pytest -q
# Slow/opt-in: exact midterm XGBoost check (uses every core, as the midterm run did)
# PKMN_ALL_CORES=1 .venv/Scripts/python -m pytest -q -m slow
```

Where each reported number comes from: midterm tables `results/metrics.json` (step 3); dev tables `results/v2/metrics_dev.json`, `summary_dev.csv` (step 9) and `finetune/metrics_dev.json` (step 8); test tables `results/v2/metrics_test.json`, `summary_test.csv` (step 10); ablation tables `results/v2/ablations/summary_{id,time}.csv` (step 11); SHAP tables `results/v2/shap/*.csv` (step 12); printing premiums `results/v2/printing_premiums.csv` (step 14); per-set results and error rates `results/v2/report_numbers.txt` (step 15).

Every script except `finetune_clip.py` defaults to CPU and hides CUDA before importing torch (`CUDA_VISIBLE_DEVICES=-1`: an empty value is a no-op on Windows); pass `--device cuda` only when the NVIDIA GPU is free (`--device xpu` needs an Intel build of PyTorch, which the venv does not have). `finetune_clip.py` defaults to `--device cuda` (CPU works but would take hours). XGBoost results depend on the thread count (row subsampling), so v2 numbers reproduce at `n_jobs=4` (train_v2, explain) or 8 (ablations), and the midterm's at `n_jobs=-1`.

`requirements.txt` pins torch 2.6.0; the plain PyPI wheel is CPU-only on Windows, which is enough for everything except step 8 (see the comment in the file).

Full runs died intermittently with native access violations on the dev machine (in torch `backward()` even in a torch-only process, and once in XGBoost). So `train_v2.py` never imports torch: the fusion MLP runs in a child process (`src/models_mlp.py`) that checkpoints every fit and is retried automatically. Finished dev splits and fits are cached in `results/v2/cache/` (gitignored, keyed by hashes of data and code); if the main process itself crashes, rerun the same command and it resumes. Each fit is seeded, so resumed runs give the same numbers.

Dev numbers are *selection* results: dev drives early stopping, every grid and the feature-set choice, so they are optimistic. Headline numbers come only from the single `--final-test` run, which refits with the frozen settings and never sees test labels during fitting. `within_2x` counts an error of exactly 2x as inside (the midterm `train.py` uses a strict `<`; its numbers are left as published).

`train_v2.py` writes to `results/v2/`: `metrics_dev.json` (all/primary/per-printing/per-tier metrics per method and split, chosen settings, per-seed RMSE for each MLP method), `summary_dev.csv`, `dev_predictions.csv` (one row per dev printing, one column per method), `*_grid_{id,time}.csv` (dev sweeps), `models/best.pkl` (the final model, for `predict.py`), `train_v2.log`. Feature groups live in `src/features.py` (`GROUPS`), the fusion MLP in `src/models_mlp.py`.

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
