# Error-analysis spot-check (decision 14)

Please check these 10 sampled dev errors (final model: XGBoost, full tabular). For each one, open the image, then confirm the
category and note, or correct them. The full sample of 62 is in `code/results/v2/error_sample.csv`, and the categories are
defined in `docs/research/error_analysis.md`. Prices are TCGplayer market prices as of 2026-11-02; image paths are relative
to the repo root.

- [ ] #8 **Ultra Ball** (Plasma Freeze 2013, holofoil, Secret Rare): true $1199.51 vs pred $58.37 (0.05x), id dev. Category A_art_in_high_tier. Note: gold secret Ultra Ball (122/116); art/gold not recognised; 20x under. Image: `code/data/images/bw9-122.webp`
- [ ] #19 **Gardevoir & Sylveon GX** (Unbroken Bonds 2019, holofoil, Ultra Rare): true $713.14 vs pred $145.83 (0.2x), id dev. Category A_art_in_high_tier. Note: full-art TAG TEAM GX (205/214); under ~5x. Image: `code/data/images/sm10-205.webp`
- [ ] #42 **Alph Lithograph** (Triumphant 2010, holofoil, Rare): true $139.57 vs pred $16.20 (0.12x), id dev. Category A_art_in_high_tier. Note: Triumphant 'FOUR' Lithograph insert; special numbering; 8.6x under. Image: `code/data/images/hgss4-FOUR.webp`
- [ ] #16 **Gengar** (Legend Maker 2006, reverse-holofoil, Rare): true $250.00 vs pred $636.14 (2.54x), id dev. Category B_vintage_scarcity. Note: Legend Maker Gengar reverse holo; chase species, model too high. Image: `code/data/images/ex12-5.webp`
- [ ] #3 **Rattata** (Expedition Base Set 2002, reverse-holofoil, Common): true $74.99 vs pred $33.22 (0.44x), id dev. Category B_vintage_scarcity. Note: Expedition reverse holo common; e-card reverse holos are scarce, under. Image: `code/data/images/ecard1-128.webp`
- [ ] #6 **Woobat** (White Flare 2025, normal, Common): true $0.05 vs pred $0.13 (2.61x), id dev. Category C_modern_low_value. Note: White Flare common, normal printing; at bulk floor. Image: `code/data/images/sv10.5w-036.webp`
- [ ] #7 **Blacephalon** (Unbroken Bonds 2019, normal, Rare): true $5.45 vs pred $0.64 (0.12x), id dev. Category D_playability. Note: Blacephalon UNB, meta deck in 2019 (Fireball Circus); 8x under. Image: `code/data/images/sm10-32.webp`
- [ ] #38 **Vaporeon** (POP Series 3 2006, holofoil, Rare): true $37.46 vs pred $143.03 (3.82x), id dev. Category E_promo_special_product. Note: POP Series 3 Vaporeon; POP distribution not on card; 3.8x over. Image: `code/data/images/pop3-6.webp`
- [ ] #58 **Oshawott** (White Flare 2025, holofoil, Illustration rare): true $70.83 vs pred $21.51 (0.3x), time dev. Category A_art_in_high_tier. Note: temporal: IR Oshawott (starter, cute art); 3.3x under. Image: `code/data/images/sv10.5w-105.webp`
- [ ] #60 **Zekrom ex** (Black Bolt 2025, holofoil, Black White Rare): true $587.53 vs pred $15.96 (0.03x), time dev. Category A_art_in_high_tier. Note: temporal: Black White Rare, rarity label unseen in training; 37x under. Image: `code/data/images/sv10.5b-172.webp`

For each row: is the category right? Is the price plausible (not a data error)? Is the note's explanation right?

## Verification (2026-12-06)

Each price was checked by an agent against TCGplayer, PriceCharting (eBay and TCGplayer sold history around 2026-11-02) and other mirrors. Any card not rated "plausible + supported" then got an independent skeptic pass. The user also checked #8 on TCGplayer: lowest listing was $499.99 while the market price was $1,199.51. Workflow run: wf_71247447-fd6.

| # | Card | Price verdict | Explanation | Corrected note |
|---|---|---|---|---|
| 8 | Ultra Ball | **suspicious**: real TCGplayer figure but a thin-volume spike; NM sales ~$650–775 (1.5–1.8x lower) | partly | Gold secret-rare competitive staple; the model misses the gold-secret premium. It is still ~10x under after correcting the label. |
| 19 | Gardevoir & Sylveon GX | plausible (sales $560–950) | partly | #205 is the *alternate* full art, priced ~4x the plain full art (#204) at the same Ultra Rare label. |
| 42 | Alph Lithograph | plausible (NM $124–175) | partly | A secret-rare Trainer outside the 102-card set. Its non-numeric number ("FOUR") hides the secret status from `is_secret`. |
| 16 | Gengar (LM, reverse holo) | plausible: matches TCGplayer's own reverse-holo NM sales ($225–299); eBay runs higher ($475+) | partly | Venue gap: TCGplayer and eBay disagree on thin vintage cards. The model's $636 sits nearer eBay. |
| 3 | Rattata (Expedition, reverse holo) | **suspicious**: $74.99 is one TCGplayer sale on 2026-10-27; consensus ~$31–36 | partly | The model's $33.22 matches the consensus price. This error is label noise; the e-card reverse-holo premium is real (~3x). |
| 6 | Woobat | plausible (bulk floor, $0.01–0.15) | supported | — |
| 7 | Blacephalon | plausible ($4.50–6) | supported | Fireball Circus meta deck (2019) confirmed. |
| 38 | Vaporeon (POP 3) | plausible (TCGplayer sales $32–45) | partly | POP holo promo, widely distributed. The model reads it as premium vintage. |
| 58 | Oshawott IR | plausible | supported | — |
| 60 | Zekrom ex BWR | plausible ($540–548 NM sales) | supported | Black White Rare is new in 2025 and unseen in training; it is the set's top chase card. |

**Takeaways for the report:**
1. In 2 of the 10 biggest errors, the label is partly to blame. TCGplayer "market price" on thinly traded cards can be set by a single sale. For Rattata, the "error" disappears against the consensus price.
2. Venue disagreement (TCGplayer vs eBay) is itself large (~2x) on thin vintage cards. That puts a noise floor under any single-source target.
3. One new feature gap: non-numeric secret numbering (Alph Lithograph "FOUR").
