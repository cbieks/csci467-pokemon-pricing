# Stretch: fine-tune CLIP (done 2026-12-05)

`code/src/finetune_clip.py`: open_clip ViT-B-32 (`laion2b_s34b_b79k`), last N blocks + ln_post + proj trainable, head = MLP over [LayerNorm(image emb) || 16-d printing embedding] -> residual from the rarity x era x printing median (fit on the split's train rows; OOF baseline for training targets). Image-only: no tabular features. Whole card squashed to 224x224 (no centre crop, so name bar and number stay), GPU random-resized crop (area 0.9-1, no flips), fp16 autocast, batch 64, AdamW (backbone 1e-5, head 1e-3, wd 0.05), warmup + cosine over 6 epochs, early stop patience 2 on dev log-RMSE. Rows without an image get the baseline. Resumable (checkpoint per epoch); driver `code/results/v2/finetune/drive.sh`.

Grid: unfrozen blocks {2, 4, 6}, chosen by dev log-RMSE. ID: 0.344 / 0.335 / **0.334** (u6, epoch 6). Temporal: 0.333 / 0.320 / **0.319** (u6, epoch 3). More unfrozen blocks always helped; u6 is slightly above the planned 2-4 range.

| dev split | model | RMSE all | RMSE primary | within-2x | Spearman | bias |
|---|---|---|---|---|---|---|
| ID | fine-tuned CLIP (u6) | 0.334 | 0.349 | 0.719 | 0.937 | +0.001 |
| ID | rarity x era median | 0.417 | 0.436 | 0.675 | 0.914 | -0.031 |
| temporal | fine-tuned CLIP (u6) | 0.319 | 0.346 | 0.789 | 0.833 | +0.074 |
| temporal | rarity x era median | 0.339 | 0.376 | 0.779 | 0.793 | +0.060 |

Reading: the image (plus a printing embedding, on top of the rarity x era baseline) removes ~20% of baseline error on ID dev but only ~6% on temporal dev, and inherits the baseline's new-set bias. It does not beat the tabular models (fusion MLP 0.290 / 0.310, XGBoost full tabular 0.268 / 0.213), so it is a stretch result, not the headline.

Final test predictions (no test metrics computed): `preds_id_test.csv` from the ID model; `preds_ood_test.csv` from a fresh run on split_ood train with the temporal-dev config (u6, 3 epochs, same lr schedule horizon). Runtime 32 min wall on the RTX 4050 (train time per selected run 2.6-4.4 min). Outputs in `code/results/v2/finetune/`; checkpoints in `ckpt/` (gitignored, includes a 2.9 GB uint8 image cache).
