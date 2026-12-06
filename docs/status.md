# Status

**Deadline:** final report due Mon 2026-12-07. Branch: `final`.

## Now
- Workflow 1 (Research + Build): done. Workflow 2 (Evals + Verify): done. Ablations, SHAP, fair MLP variants, fine-tuned CLIP, error-analysis draft, report figures and fresh-clone reproduction all finished. The final test was run ONCE (2026-12-05 21:26 PST) and is frozen: XGBoost full tabular, ID 0.261 [0.246, 0.277], OOD 0.162 [0.149, 0.173]. Selection: `decisions/final_model_selection.md`.
- Claims for the report, with numbers, CIs and sources: `research/headline_claims.md`. Three skeptic reviews were reconciled there, and the doc wording fixes are logged in `experiments/log.md`.
- **Next (user):** (1) approve or edit `research/headline_claims.md`; (2) spot-check the 10 rows in `research/error_analysis_spotcheck.md`. Then Workflow 3 writes the report.
- Compute: everything runs on the CPU except `finetune_clip.py` (RTX 4050). The GPU is free.

## Plan (three workflows, user checkpoint after each)
1. **Research + Build**: done.
2. **Evals + Verify**: grouped-CV ablations with CIs on both dev splits, SHAP, one final test run, fresh-clone reproduction. *User approves headline claims.*
3. **Report**: parallel section drafts -> editor to 6 pages -> compile. *User reads draft, then `git subtree push --prefix report overleaf main`.*

Stretch: CLIP fine-tuning in background after step 1 (see `stretch_goals/`).
