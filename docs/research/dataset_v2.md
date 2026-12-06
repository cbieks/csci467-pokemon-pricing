# Dataset v2: one row per printing (`code/data/printings.csv`)
Built by `code/src/build_dataset_v2.py` from the frozen raw cache; `cards.csv` is untouched.

- **32,454 printings over 19,080 cards** (69 columns). The script asserts that the primary printings (`is_primary_printing == 1`, one per card) reproduce `cards.csv` exactly: same cards, printing, price, metadata, `split_id`, `split_ood`.
- **Price source:** `pricing.tcgplayer.<printing>.marketPrice` at card level, the same place `build_dataset.py` reads. Only `marketPrice` is used; the build fails if any column other than `price`/`log_price` looks price-like.
- **Why not ~35k:** 35,438 counts `variants_detailed` *entries*, which repeat the same product (for example shadowless and 1999-2000 copyright entries both carry the 1st-edition/unlimited price). `variants_detailed` has no price for 13,059 card-level printings. It also prices 406 (card, printing) pairs that card-level pricing lacks. These are mostly second reverse-holo patterns (Poke Ball/Master Ball) in sv08.5, sv10.5b/w and me02.5, and 309 of them have 2 products under one printing key. They cannot be mapped to a printing unambiguously, so they are excluded; 24 cards priced only this way are dropped. TCG Pocket is excluded.

| printing | rows | median $ | mean $ | p90 $ | max $ |
|---|---|---|---|---|---|
| reverse-holofoil | 12,435 | 0.74 | 16.89 | 37.28 | 3,300 |
| normal | 11,943 | 0.30 | 4.14 | 5.29 | 1,400 |
| holofoil | 6,429 | 6.39 | 48.53 | 105.76 | 9,200 |
| 1st-edition | 665 | 7.11 | 16.71 | 36.05 | 555 |
| unlimited | 665 | 2.36 | 6.26 | 14.11 | 218 |
| unlimited-holofoil | 164 | 68.55 | 147.10 | 393.63 | 1,300 |
| 1st-edition-holofoil | 153 | 170.00 | 249.72 | 511.10 | 1,801 |

**Splits (rows):** `split_id` train 25,994 / dev 3,033 / test 3,427 (midterm name->split reused; 0 names needed the sha256 fallback). `split_ood` train 31,312 / test 1,142 (sets on/after 2025-11-02). `split_time` train 29,056 (sets before 2024-11-02) / dev 2,256 / test 1,142 (= OOD test). The date-based splits keep all printings of a card together, but a reprinted name can be on both sides: a temporal split can't be name-grouped. `split_id` inherits a midterm impurity: three names spelled two ways in TCGdex (Moo-Moo Milk/Moomoo Milk, Nidoran♂/Nidoran ♂, Rocket's/Rocket’s Mewtwo) have spellings on both train and dev (15 ID-dev rows, 0.5%). Kept so the midterm reproduces; `name_key` (NFKD, unified apostrophes, no hyphens, case-folded) groups the out-of-fold encoding folds instead, and a test pins the list.

**Feature groups:** the column lists are constants in the script (`FEATURE_COLUMNS` and the per-group lists), so a test can whitelist them.
- printing: `printing`, `is_first_edition`, `is_reverse`, `is_holo_printing`, `var_*` flags from the `variants` field. No count of priced printings: it came from TCGplayer listings (decision 8), so it was removed after the leakage review (dev cost <= 0.002 log-RMSE).
- rarity (taxonomy.py): `rarity_canon`, `rarity_tier`, 8 flags (the taxonomy's own secret flag is `is_secret_tax`; `is_secret` keeps the midterm number-based rule), `mechanic_family`
- playability: legality, `regulation_mark`, `n_attacks`, `max_damage`, `dmg_per_energy` ("60+" and "30x" count at their base number), `has_damage_modifier`, `retreat`, `has_ability`, `trainer_subtype`, `n_weaknesses`, `n_resistances`
- product: `product_type` (main/promo/trainer_kit/pop/mcdonalds/other_special), `is_promo_set`, `is_special_product`
- history: `reprint_count_asof` = cards with the same `name_key` released on or before this card's set, so temporal splits never count later sets. The midterm `reprint_count` (whole catalogue, including later sets) is kept only for the midterm-features model.
- `has_image`: 31,428 rows (18,184 cards). Attack, damage and retreat stats are NaN for non-Pokemon; `price_updated` is dropped because it is a TCGplayer field.
