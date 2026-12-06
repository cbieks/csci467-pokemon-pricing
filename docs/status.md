# Status

**Deadline:** final report due Mon 2026-12-07. Branch: `final`.

## Now
- Setup done: `docs/`, branch, `src/fetch_images.py` (images -> `code/data/images/`, gitignored), torch + open_clip + shap + pytest in `code/.venv`.
- Next: Workflow 1 (Research + Build), pending user approval of the script.

## Plan (three workflows, user checkpoint after each)
1. **Research + Build**: popularity sources, related work, rarity taxonomy -> per-printing dataset v2, CLIP features, popularity, residual XGBoost, fusion MLP, pytest suite -> leakage audit. *User reviews numbers.*
2. **Evals + Verify**: grouped-CV ablations with CIs on both dev splits, SHAP, one final test run, fresh-clone reproduction. *User approves headline claims.*
3. **Report**: parallel section drafts -> editor to 6 pages -> compile. *User reads draft, then `git subtree push --prefix report overleaf main`.*

Stretch: CLIP fine-tuning in background after step 1 (see `stretch_goals/`).
