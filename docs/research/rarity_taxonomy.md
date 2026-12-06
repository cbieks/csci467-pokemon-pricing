# Rarity taxonomy (decision 4) -> `code/src/taxonomy.py`

Tier ~ pull rarity, not price. Counts = rows in midterm `cards.csv` (19,080; "None" must be read with `keep_default_na=False`).

| Tier | Canonical label (raw label, count) |
|---|---|
| 0 | Common 5467 |
| 1 | Uncommon 4728 |
| 2 | Rare 3545; Promo 577; None 356 (McDonald's, trainer kits) |
| 3 | Holo Rare (Holo Rare 610 + Rare Holo 108); Classic Collection 2 |
| 4 | Double Rare 317 (SV/ME regular ex); Holo Rare V 230; Holo Rare LV.X 56; Rare Prime 26; Radiant Rare 15 |
| 5 | Holo Rare VMAX 88; Holo Rare VSTAR 32; ACE SPEC Rare 33; Legend 18; Amazing Rare 9; Shiny Rare 120 |
| 6 | Ultra Rare 1360; Illustration Rare 493 |
| 7 | Secret Rare 571; Shiny Ultra Rare 12 |
| 8 | Special Illustration Rare 222 |
| 9 | Hyper Rare 73 (SV/ME gold) |
| 10 | Mega Hyper Rare 8; Black White Rare 4 |

Raw-JSON-only labels (no priced printing): Shiny Rare V (6), Full Art Trainer (6), Pikachu Rare (6), Shiny Rare VMAX (7), Futuristic Rare (8). Unknown labels raise `ValueError`.

**Era traps.** "Ultra Rare" = full-art ex/supporter in SV/ME, full-art V/supporter in SWSH, but regular *and* full-art GX/EX in SM/XY. SM/XY/BW put full arts at the end of the main set, so `is_full_art_rule` there uses number/set_official > 0.87 (on cards.csv no regular copy exceeds 0.89 and no full-art copy is below 0.877). Lowercase "ex" is 2003-07 (ex_old) or 2023+ (ex_sv); TCGdex tags some ME cards "EX", so series/year decide, not suffix case.

**Flags (rule-based):** is_foil, is_full_art_rule (2262 rows), is_special_illustration (222), is_secret (1917; number > set size or Secret Rare label), is_shiny (166; incl. Radiant, "Shining"), is_gold_hyper (234; Hyper/Mega Hyper + pre-SV secret Trainer/Energy; gold secret Pokemon not detectable -> CLIP), is_ace_spec (46; incl. BW-era names when series=bw), is_promo (673; Promo label or McDonald's).

**Mechanic family counts:** none 16306, ex_sv 631, V 581, GX 429, Mega 181 (XY "M ... EX" + ME "Mega ... ex"), VMAX 176, EX_bw_xy 167, ex_old 140, TAG_TEAM 118, other 112 (Shining, Pt SP G/GL/FB/C/E4, delta), VSTAR 80, LV.X 56, BREAK 27, Prime 26, LEGEND 18, GoldStar 16, Radiant 16.

Sources: TCGdex labels; pull-rate lore (Black White Rare ~1/150+ packs, Mega Hyper Rare ~1/1000+), checked 2026-12-05.
