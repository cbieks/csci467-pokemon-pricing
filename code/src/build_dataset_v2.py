"""Dataset v2: one row per (card, TCGplayer printing) -> data/printings.csv.

Decisions 3, 4, 6, 8, 10 (docs/decisions/README.md). build_dataset.py and
cards.csv stay untouched so the midterm numbers remain reproducible.

Price source. build_dataset.py reads card["pricing"]["tcgplayer"][<printing>]
and so does this script: it is the only location that prices every card in
cards.csv. variants_detailed[].pricing is missing for ~13k printings and its
extra entries are ambiguous (see count_variant_only_printings), so it is only
counted, never used. Only marketPrice becomes the target; every other
TCGplayer/Cardmarket field is ignored (decision 8 leakage ban).

Splits:
  split_id   : midterm name->split from cards.csv; names new to v2 get a
               deterministic sha256 assignment with the same 80/10/10 ratio.
  split_ood  : 'test' for sets released on/after 2025-11-02 (midterm rule).
  split_time : train < 2024-11-02 <= dev < 2025-11-02 <= test (= OOD test).
split_id is name-grouped. split_ood/split_time are date-based, so all printings
of a card share a side but a reprinted name can appear on both sides; that is
inherent to a temporal split and matches the midterm OOD split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import EXCLUDED_SERIES, VARIANT_PRIORITY, parse_number, primary_price  # noqa: E402
from taxonomy import canonical_rarity, mechanic_family, rarity_flags, rarity_tier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IMAGES = ROOT / "data" / "images"
CARDS_CSV = ROOT / "data" / "cards.csv"
OUT = ROOT / "data" / "printings.csv"

PRINTINGS = list(VARIANT_PRIORITY)
OOD_CUTOFF = pd.Timestamp("2025-11-02")
TIME_DEV_START = pd.Timestamp("2024-11-02")

PROMO_SETS = {"dpp", "hgssp", "smp", "swshp", "xyp", "np", "bog"}
# Low-print or giveaway products priced differently from booster sets.
OTHER_SPECIAL_SETS = {"det1", "ru1", "xy0", "dc1", "si1", "exu", "cel25cc"}

# Column contract: a test can whitelist exactly these. Nothing price-like other
# than the target may exist (decision 8).
ID_COLUMNS = ["printing_id", "card_id", "printing", "is_primary_printing", "name_key"]
TARGET_COLUMNS = ["price", "log_price"]
SPLIT_COLUMNS = ["split_id", "split_ood", "split_time"]
# Midterm cards.csv metadata, carried over unchanged (minus id/variant/price/
# price_updated: the latter is a TCGplayer field and is dropped).
MIDTERM_COLUMNS = [
    "name", "category", "rarity", "suffix", "stage", "trainer_type", "energy_type", "type",
    "hp", "dex_id", "illustrator", "set_id", "set_name", "serie", "release_date", "local_id",
    "number", "set_official", "image", "age_years", "number_ratio", "is_secret", "reprint_count",
]
# No count of priced printings: it comes from TCGplayer listings (decision 8);
# the TCGdex var_* flags carry the printed-variant information instead.
PRINTING_FEATURES = [
    "is_first_edition", "is_reverse", "is_holo_printing",
    "var_normal", "var_holo", "var_reverse", "var_first_edition", "var_wpromo",
]
RARITY_FEATURES = [
    "rarity_canon", "rarity_tier", "is_foil", "is_full_art_rule", "is_special_illustration",
    "is_secret_tax", "is_shiny", "is_gold_hyper", "is_ace_spec", "is_promo", "mechanic_family",
]
PLAY_FEATURES = [
    "legal_standard", "legal_expanded", "regulation_mark", "n_attacks", "max_damage",
    "dmg_per_energy", "has_damage_modifier", "retreat", "has_ability", "trainer_subtype",
    "n_weaknesses", "n_resistances",
]
PRODUCT_FEATURES = ["is_promo_set", "is_special_product", "product_type"]
# Reprints of the same name released on or before this card's set: unlike the
# midterm reprint_count it never counts later sets, so the temporal splits see
# no future catalogue information.
HISTORY_FEATURES = ["reprint_count_asof"]
IMAGE_FEATURES = ["has_image"]
FEATURE_COLUMNS = (MIDTERM_COLUMNS + PRINTING_FEATURES + RARITY_FEATURES + PLAY_FEATURES
                   + PRODUCT_FEATURES + HISTORY_FEATURES + IMAGE_FEATURES)
ALL_COLUMNS = ID_COLUMNS + TARGET_COLUMNS + FEATURE_COLUMNS + SPLIT_COLUMNS


def load_sets() -> dict:
    sets = {}
    for f in (RAW / "sets").glob("*.json"):
        s = json.loads(f.read_text(encoding="utf-8"))
        if s is None or s.get("serie", {}).get("id") in EXCLUDED_SERIES:
            continue
        sets[s["id"]] = s
    return sets


def priced_printings(tcgplayer: dict) -> dict[str, float]:
    return {p: float(tcgplayer[p]["marketPrice"]) for p in PRINTINGS
            if isinstance(tcgplayer.get(p), dict) and tcgplayer[p].get("marketPrice")}


def count_variant_only_printings(card: dict, card_level: dict) -> tuple[int, int]:
    """(card, printing) pairs priced only in variants_detailed: (total, multi-product).

    They are mostly second reverse-holo patterns (Poke Ball / Master Ball) in
    sv08.5, sv10.5b/w and me02.5, often two products under one printing key or
    with a variant type contradicting the key, so they cannot be mapped to a
    printing unambiguously and are left out."""
    products = defaultdict(set)
    for vd in card.get("variants_detailed") or []:
        tp = (vd.get("pricing") or {}).get("tcgplayer") or {}
        for k, v in tp.items():
            if isinstance(v, dict) and v.get("marketPrice") and k not in card_level:
                products[k].add(v.get("productId"))
    return len(products), sum(len(p) > 1 for p in products.values())


_DMG = re.compile(r"(\d+)\s*([+＋×xX\-−]?)")


def attack_stats(attacks: list) -> dict:
    """Max printed damage and best damage per energy. "60+"/"30x" count at their
    printed base because the multiplier depends on game state."""
    best_dmg, best_dpe, modifier = 0.0, 0.0, 0
    for a in attacks:
        m = _DMG.search(str(a.get("damage", "")))
        if not m:
            continue
        dmg = float(m.group(1))
        modifier |= int(m.group(2) != "")
        cost = len(a.get("cost") or [])
        best_dmg = max(best_dmg, dmg)
        best_dpe = max(best_dpe, dmg / max(cost, 1))
    return {"max_damage": best_dmg, "dmg_per_energy": best_dpe, "has_damage_modifier": modifier}


def product_type(set_id: str, serie: str) -> str:
    if set_id in PROMO_SETS:
        return "promo"
    if serie == "mc":
        return "mcdonalds"
    if serie == "tk":
        return "trainer_kit"
    if serie == "pop":
        return "pop"
    if set_id in OTHER_SPECIAL_SETS:
        return "other_special"
    return "main"


def name_hash_split(name: str) -> str:
    u = int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16) / 0x100000000
    return "train" if u < 0.8 else ("dev" if u < 0.9 else "test")


def name_key(name: str) -> str:
    """Spelling-insensitive name for grouping. TCGdex spells some names two
    ways (Moo-Moo Milk / Moomoo Milk, Nidoran♂ / Nidoran ♂, curly vs
    straight apostrophe). Case is folded too, which merges EX/ex: different
    cards, but sharing a fold only makes out-of-fold encodings stricter."""
    n = unicodedata.normalize("NFKD", name).replace("’", "'").replace("‘", "'")
    n = re.sub(r"\s+(?=[♂♀])", "", n).replace("-", "").lower()
    return re.sub(r"\s+", " ", n).strip()


def reprint_count_asof(df: pd.DataFrame, catalogue: pd.DataFrame) -> np.ndarray:
    """Cards in the catalogue with the same name_key released on or before each
    row's release date (a card counts itself if it is in the catalogue)."""
    cat = catalogue.drop_duplicates("card_id")[["name_key", "release_date"]]
    dates = {k: np.sort(g.to_numpy(dtype="datetime64[ns]")) for k, g in cat.groupby("name_key")["release_date"]}
    empty = np.array([], dtype="datetime64[ns]")
    return np.array([np.searchsorted(dates.get(k, empty), np.datetime64(d, "ns"), side="right")
                     for k, d in zip(df["name_key"], df["release_date"])], dtype=int)


def build_rows(sets: dict) -> tuple[list[dict], dict]:
    rows, stats = [], defaultdict(int)
    for f in sorted((RAW / "cards").glob("*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        if c is None or c["set"]["id"] not in sets:
            continue
        s = sets[c["set"]["id"]]
        tp = (c.get("pricing") or {}).get("tcgplayer") or {}
        prices = priced_printings(tp)
        vd_only, vd_multi = count_variant_only_printings(c, prices)
        stats["vd_only"] += vd_only
        stats["vd_only_multi_product"] += vd_multi
        if not prices:
            stats["cards_unpriced"] += 1
            stats["cards_vd_only"] += int(vd_only > 0)
            continue
        primary, _ = primary_price(tp)
        base = card_base(c, s, tp)
        for printing, price in prices.items():
            rows.append({**base, "printing": printing, "price": price,
                         "is_primary_printing": int(printing == primary)})
    return rows, stats


def card_base(c: dict, s: dict, tp: dict) -> dict:
    """Printing-independent fields of one card (shared with predict.py)."""
    official = (s.get("cardCount") or {}).get("official") or np.nan
    is_pokemon = c.get("category") == "Pokemon"
    variants = c.get("variants") or {}
    legal = c.get("legal") or {}
    atk = attack_stats(c.get("attacks") or [])
    return {
        "card_id": c["id"],
        "name": c["name"],
        "category": c.get("category"),
        "rarity": c.get("rarity") or "None",
        "suffix": c.get("suffix") or "none",
        "stage": c.get("stage") or "none",
        "trainer_type": c.get("trainerType") or "none",
        "energy_type": c.get("energyType") or "none",
        "type": (c.get("types") or ["none"])[0],
        "hp": c.get("hp"),
        "dex_id": (c.get("dexId") or [np.nan])[0],
        "illustrator": c.get("illustrator") or "unknown",
        "set_id": s["id"],
        "set_name": s["name"],
        "serie": s["serie"]["id"],
        "release_date": s.get("releaseDate"),
        "local_id": c.get("localId"),
        "number": parse_number(c.get("localId")),
        "set_official": official,
        "image": c.get("image"),
        "snapshot_ts": tp.get("updated"),  # only to reproduce the midterm snapshot date
        "var_normal": int(bool(variants.get("normal"))),
        "var_holo": int(bool(variants.get("holo"))),
        "var_reverse": int(bool(variants.get("reverse"))),
        "var_first_edition": int(bool(variants.get("firstEdition"))),
        "var_wpromo": int(bool(variants.get("wPromo"))),
        "legal_standard": int(bool(legal.get("standard"))),
        "legal_expanded": int(bool(legal.get("expanded"))),
        "regulation_mark": str(c.get("regulationMark") or "none").upper(),
        "n_attacks": len(c.get("attacks") or []),
        # Attack/retreat stats only exist for Pokemon; NaN keeps Trainers from
        # looking like 0-damage Pokemon.
        "max_damage": atk["max_damage"] if is_pokemon else np.nan,
        "dmg_per_energy": atk["dmg_per_energy"] if is_pokemon else np.nan,
        "has_damage_modifier": atk["has_damage_modifier"],
        "retreat": c.get("retreat") if is_pokemon else np.nan,
        "has_ability": int(bool(c.get("abilities"))),
        "n_weaknesses": len(c.get("weaknesses") or []),
        "n_resistances": len(c.get("resistances") or []),
    }


def image_card_ids() -> set[str]:
    """Cards with a downloaded image. The images are not committed, so a fresh clone
    uses the card ids of the committed CLIP embeddings, which cover the same cards."""
    if IMAGES.is_dir():
        return {p.stem for p in IMAGES.glob("*.webp")}
    with np.load(ROOT / "data" / "features" / "clip_vitb32.npz") as z:
        return set(z["card_id"].tolist())


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df["printing_id"] = df["card_id"] + "_" + df["printing"]
    df["log_price"] = np.log10(df["price"])
    df["release_date"] = pd.to_datetime(df["release_date"])
    # Same snapshot definition as build_dataset.py so age_years matches cards.csv.
    snapshot = pd.to_datetime(df["snapshot_ts"].str[:10]).max()
    df["age_years"] = (snapshot - df["release_date"]).dt.days / 365.25
    df["number_ratio"] = df["number"] / df["set_official"]
    df["is_secret"] = (df["number"] > df["set_official"]).astype(int)
    df["name_key"] = df["name"].map(name_key)
    cards = df.drop_duplicates("card_id")
    df["reprint_count"] = df["name"].map(cards.groupby("name")["card_id"].count())  # midterm definition
    df["reprint_count_asof"] = reprint_count_asof(df, cards)

    df["is_first_edition"] = df["printing"].str.startswith("1st-edition").astype(int)
    df["is_reverse"] = (df["printing"] == "reverse-holofoil").astype(int)
    df["is_holo_printing"] = df["printing"].str.endswith("holofoil").astype(int) - df["is_reverse"]

    year = df["release_date"].dt.year
    df["rarity_canon"] = df["rarity"].map(canonical_rarity)
    df["rarity_tier"] = df["rarity"].map(rarity_tier)
    flags = [rarity_flags(r.rarity, r.suffix, r.number, r.set_official, r.category, r.trainer_type,
                          name=r.name, series=r.serie) for r in df.itertuples()]
    flags = pd.DataFrame(flags, index=df.index).rename(columns={"is_secret": "is_secret_tax"})
    df = pd.concat([df, flags], axis=1)
    df["mechanic_family"] = [mechanic_family(r.suffix, r.name, r.rarity, series=r.serie,
                                             release_year=y, category=r.category)
                             for r, y in zip(df.itertuples(), year)]

    df["trainer_subtype"] = df["trainer_type"].where(
        df["trainer_type"].isin(["Supporter", "Item", "Stadium", "Tool"]),
        np.where(df["trainer_type"] == "none", "none", "other"))
    df["product_type"] = [product_type(a, b) for a, b in zip(df["set_id"], df["serie"])]
    df["is_promo_set"] = (df["product_type"] == "promo").astype(int)
    df["is_special_product"] = df["product_type"].isin(
        ["mcdonalds", "trainer_kit", "pop", "other_special"]).astype(int)
    with_image = image_card_ids()
    df["has_image"] = df["card_id"].isin(with_image).astype(int)
    return df


def assign_splits(df: pd.DataFrame, midterm: pd.DataFrame) -> pd.DataFrame:
    name_split = midterm.groupby("name")["split_id"].agg(lambda s: s.unique().tolist())
    assert name_split.map(len).eq(1).all(), "midterm split_id is not name-grouped"
    name_split = name_split.str[0]
    df["split_id"] = df["name"].map(name_split)
    new = df["split_id"].isna()
    df.loc[new, "split_id"] = df.loc[new, "name"].map(name_hash_split)
    print(f"split_id: {df.loc[new, 'name'].nunique()} names not in cards.csv got hash splits")

    df["split_ood"] = np.where(df["release_date"] >= OOD_CUTOFF, "test", "train")
    df["split_time"] = np.select(
        [df["release_date"] < TIME_DEV_START, df["release_date"] < OOD_CUTOFF],
        ["train", "dev"], "test")
    return df


def check_against_midterm(df: pd.DataFrame, midterm: pd.DataFrame) -> None:
    """Primary rows must reproduce cards.csv exactly; this is what keeps the
    'primary-printing subset' comparable to the midterm (decision 3)."""
    prim = df[df["is_primary_printing"] == 1].set_index("card_id")
    mid = midterm.set_index("id")
    assert prim.index.is_unique and set(prim.index) == set(mid.index), "primary card set differs"
    prim = prim.loc[mid.index]
    assert (prim["printing"] == mid["variant"]).all(), "primary printing differs"
    for col in ["price", "log_price", "age_years", "number_ratio", "hp", "dex_id", "number",
                "set_official", "is_secret", "reprint_count"]:
        a, b = prim[col].astype(float), mid[col].astype(float)
        assert np.allclose(a, b, equal_nan=True), f"{col} differs from cards.csv"
    for col in ["name", "category", "rarity", "suffix", "stage", "trainer_type", "energy_type",
                "type", "illustrator", "set_id", "serie", "local_id", "split_id", "split_ood"]:
        a, b = prim[col].fillna("").astype(str), mid[col].fillna("").astype(str)
        assert (a == b).all(), f"{col} differs from cards.csv"
    print("check: primary printings reproduce cards.csv (rows, printing, price, metadata, splits)")


def summarize(df: pd.DataFrame, stats: dict) -> None:
    print(f"\n{len(df)} printings over {df['card_id'].nunique()} cards "
          f"({df['is_primary_printing'].sum()} primary)")
    print(f"skipped: {stats['cards_unpriced']} cards with no card-level TCGplayer price "
          f"({stats['cards_vd_only']} priced only in variants_detailed); "
          f"{stats['vd_only']} variants_detailed-only (card, printing) pairs, "
          f"{stats['vd_only_multi_product']} of them with >1 product")
    print("\nrows per printing:\n" + df["printing"].value_counts().to_string())
    for col in SPLIT_COLUMNS:
        print(f"\n{col}:\n" + df[col].value_counts().to_string())
    q = df.groupby("printing")["price"].describe(percentiles=[0.5, 0.9])
    print("\nprice (USD) per printing:\n"
          + q[["count", "min", "50%", "mean", "90%", "max"]].round(2).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    sets = load_sets()
    rows, stats = build_rows(sets)
    df = add_derived(pd.DataFrame(rows))
    # "None" is a real rarity label; keep pandas from reading it as missing.
    midterm = pd.read_csv(CARDS_CSV, keep_default_na=False, na_values=[""])
    df = assign_splits(df, midterm)
    check_against_midterm(df, midterm)

    df = df[ALL_COLUMNS].sort_values(["card_id", "printing"]).reset_index(drop=True)
    banned = [c for c in df.columns if c not in TARGET_COLUMNS and re.search(
        r"price|market|cardmarket|low|mid|high|trend|avg", c, re.I)]
    assert not banned, f"price-like columns leaked: {banned}"
    assert df["printing_id"].is_unique
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}")
    summarize(df, stats)


if __name__ == "__main__":
    main()
