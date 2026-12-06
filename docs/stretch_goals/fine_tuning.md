# Stretch: fine-tune CLIP

Fine-tune CLIP ViT-B/32 (last few blocks + regression head) on card images to predict the **residual** after the rarity x era baseline. RTX 4050, 6 GB: batch ~32 with fp16, 224px.

- Starts only after Workflow 1 finishes. Hard cutoff: **Sun 2026-12-06 evening**.
- Compare against frozen-CLIP fusion MLP on ID dev and temporal dev.
- If it misses the cutoff: one paragraph of preliminary/negative results, or Future Work.
