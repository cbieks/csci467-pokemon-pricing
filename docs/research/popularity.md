# External species popularity (decision 7)

**Chosen:** Thomas Game Docs pairwise fan poll, https://thomasgamedocs.com/pokemon/ (~1.6M "which of two do you prefer" votes, all 1025 species, published mid-2025; reported by GAMINGbible on 2025-07-01). `score` = pairwise win rate (0.18 Rellor .. 0.795 Umbreon). Raw copy fetched 2026-12-05 -> `code/data/external/raw/thomasgamedocs_pairwise.csv`; built by `code/src/fetch_popularity.py` -> `code/data/external/popularity.csv`.

**Secondary column** `score_reddit2019` = log10(1+votes) from the 2019 r/pokemon favourite survey (52,725 first-choice votes, u/mamamia1001; CSV via github.com/arturomoncadatorres/favorite-pokemon). Gen 1-7 only (809 species).

| Source | Gen 1-7 | Gen 8 | Gen 9 | Pokemon cards covered (of 15,998) | OOD-test Pokemon cards (of 636) |
|---|---|---|---|---|---|
| Thomas Game Docs 2025 | 809/809 | 96/96 | 120/120 | 15,998 (100%) | 636 (100%) |
| Reddit 2019 survey | 809/809 | 0 | 0 | 14,373 (89.8%) | 548 (86.2%) |

Rejected: Pokemon of the Year 2020 (official, 893 species, but only the top ~30 were announced and no vote counts); 2025 r/pokemon "Is every Pokemon someone's favourite" survey (all 1025, but Reddit blocks automated fetching, so the results could not be retrieved here); Google Trends (not tried: rate-limited, and names like "Mew"/"Ditto" are ambiguous); Smogon usage (competitive play, not popularity); FurAffinity submission counts (biased community).

**Checks:** Spearman(TGD, 2019 votes) = 0.73 over Gen 1-7. On ID-train Pokemon cards, Spearman(log price, TGD score) = 0.41 and Spearman(log price, reddit2019) = 0.43 (Gen 1-7 rows; TGD gets 0.41 on the same rows). TGD's quality matches the 2019 survey and it covers Gen 8-9, so it is the primary source.

**Caveats:**
- The TGD page is live; percentages drift slightly (Rellor 18.8% in the July 2025 article, 18.1% now). Use the committed raw copy; `--refresh` overwrites it.
- Votes are from 2025. Fan popularity may partly reflect famous expensive cards (e.g. Umbreon, a reverse-causality risk), so describe it as an association in the report.
- One score per species: forms (Mega, regional) and multi-species cards (TAG TEAM) take the dex_id that cards.csv stores.
- OOD test is not mostly Gen 9: by species it is spread over Gen 1-9 (Gen 8-9 = 88 of 636 Pokemon cards).
- Trainer/Energy cards have no dex_id, so they get no score; training adds the missing indicator.
