# Decisions (settled 2026-12-05)

1. **Headline:** price a card from what is printed on it (rarity, printing, playability, species popularity, artwork). The new-sets (OOD) split is the cold-start test; analysis shows which factor drives price in which rarity tier.
2. **Frozen snapshot:** prices stay as of 2026-11-02. Images are fetched later (art doesn't change); log the download date.
3. **One row per printing** (card x {normal, holofoil, reverse-holofoil, 1st-edition, unlimited, ...}), ~35k rows. Printing type is a feature. Splits stay grouped by card name, so all printings of a card share a side. Report: all printings, primary-printing subset (midterm-comparable), per-printing breakdown.
4. **Rarity as structure:** canonical label (merge "Holo Rare"/"Rare Holo"), ordinal tier, attribute flags (foil, full art, special illustration, secret, shiny, gold/hyper, ACE SPEC), mechanic family (ex/EX/GX/V/VMAX/VSTAR/TAG TEAM/LV.X/Prime/LEGEND/Radiant).
5. **Full/alt art inside "Ultra Rare":** rule flag (secret number) + CLIP zero-shot prompt scores, alongside raw CLIP embeddings; ablations decide.
6. **Playability group:** Standard/Expanded legality, regulation mark, attack damage per energy, HP, retreat, trainer subtype.
7. **Popularity:** out-of-fold species target encoding + best-coverage external source with a missing indicator.
8. **Leakage ban:** no Cardmarket fields, no TCGplayer field except the target. Enforced by a pytest.
9. **Methods:** baselines, Ridge, XGBoost (midterm) + XGBoost on residual from rarity x era baseline with clipped age + CLIP-PCA features + **fusion MLP** (new method) over [tabular || frozen CLIP].
10. **Temporal dev split:** train on sets before 2024-11-02, validate on 2024-11-02..2025-11-02. OOD design choices are made there, never on OOD test.
11. **Test discipline:** each test set evaluated once at the end; no changes after. Negative results get reported.
12. **Evals:** feature-group ablations (leave-one-out / add-one) with grouped 5-fold CV x seeds and 95% bootstrap CIs; SHAP for interpretation.
13. **Tests (pytest):** split leakage, OOF encoding, price-column ban, determinism, overfit-small-batch, shapes/NaNs, midterm regression.
14. **Error analysis:** agents draft from 50 random dev errors (images + metadata); user spot-checks ~10.
15. **Report:** 6 pages, first person, midterm voice. Figures: ablation CIs, OOD per-tier error, SHAP, best/worst card thumbnail grid.
16. **Git:** work on `final`, commit per milestone; Overleaf push only after user approves the draft.
17. **Calculator:** `predict.py` CLI -> price + prediction interval.
