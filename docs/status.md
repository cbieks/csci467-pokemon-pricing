# Status

**Deadline:** final report due Mon 2026-12-07. Branch: `final`.

## Now
- Workflow 1 (Research + Build) is done: dataset v2 (`code/data/printings.csv`), CLIP features, popularity, 8 methods in `code/src/train_v2.py`, `predict.py`, pytest suite. The adversarial review's findings are fixed (see `experiments/log.md`, 2026-12-05 review row).
- Dev results (selection numbers, not headline): XGBoost on all tabular features without set/illustrator encodings is best on both dev splits (log10-RMSE: ID dev 0.268, temporal dev 0.213). The rarity x era residual models, CLIP image features and the fusion MLP do not beat it on dev (negative results). Numbers: `code/results/v2/summary_dev.csv`.
- Everything runs on the CPU (4 threads); CUDA is hidden. Torch training crashes intermittently on this machine (native access violation); train_v2 recovers by checkpoint + retry. Intel Arc is unused: the venv's torch has no Intel GPU (xpu) support.
- Next: user reviews the dev numbers, then Workflow 2 (evals).

## Plan (three workflows, user checkpoint after each)
1. **Research + Build**: done.
2. **Evals + Verify**: grouped-CV ablations with CIs on both dev splits, SHAP, one final test run, fresh-clone reproduction. *User approves headline claims.*
3. **Report**: parallel section drafts -> editor to 6 pages -> compile. *User reads draft, then `git subtree push --prefix report overleaf main`.*

Stretch: CLIP fine-tuning in background after step 1 (see `stretch_goals/`).
