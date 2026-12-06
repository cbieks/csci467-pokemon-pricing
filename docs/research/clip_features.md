# Frozen CLIP image features (decisions 5, 9)

- **Image download date (decision 2):** 2026-12-05, `code/src/fetch_images.py` (19,663 webp files in `code/data/images/`, gitignored). Prices stay at the 2026-11-02 snapshot; card art does not change. The first `image_features.py` run downloads the open_clip weights from the Hugging Face hub (~600 MB, cached by huggingface_hub).

- **Model:** open_clip ViT-B-32, `laion2b_s34b_b79k` (better zero-shot than OpenAI weights at the same cost). `code/src/image_features.py`, CPU fp32, 4 threads, batch 64: 19,663 images in 32 min (~10 img/s). Resumable; output sorted by card_id.
- **Outputs:** `code/data/features/clip_vitb32.npz` (card_id, emb 19663x512 fp16, L2-normalized, 21 MB); `clip_zeroshot.csv` (7 prompt cosines `zs_*` + `full_art_prob`, 1.4 MB). 18,184 of 19,080 cards.csv rows have an image (3 image URLs 404).
- **Prompts:** full art / alt art / standard framed card / gold secret / rainbow / holo / trainer with a person. `full_art_prob` = sigmoid(CLIP logit_scale x (cos_full_art - cos_standard)).
- **Sanity check** (mean full_art_prob): Common 0.64, Uncommon 0.63, Rare 0.73, Secret 0.86, Hyper 0.88, Double 0.90, Ultra 0.92, Illustration 0.97, Special illustration 0.97.
- **Prompt variants** (AUC, {Ultra, IR, SIR} vs {Common, Uncommon}): original 0.900; "a full art Pokemon card" vs "a regular Pokemon card" 0.876 (better calibrated, Common 0.22); edge-to-edge vs yellow border 0.828; painted illustration vs picture box 0.679. Kept the original: best ranking, and trees only use rank. The probability is not calibrated, so don't read it as a real probability.
- `zs_gold` and `zs_alt_art` barely vary across rarities (0.25-0.29), so expect them to be weak features.
