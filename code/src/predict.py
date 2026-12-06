"""Price calculator (decision 17): predicted TCGplayer price + ~80% interval.

  # a card in the dataset (all its printings, or one); uses the raw TCGdex
  # cache when present, otherwise the card's rows in data/printings.csv
  python src/predict.py --card-id sv03.5-199
  python src/predict.py --card-id base1-4 --printing 1st-edition-holofoil

  # a local image plus whatever metadata you know
  python src/predict.py --image my_card.webp --rarity "Special illustration rare" \
      --printing holofoil --set-id sv08 --name Pikachu --category Pokemon --dex-id 25 --hp 70

Loads results/v2/models/best.pkl written by train_v2.py (the best ID-dev
model, trained on split_id train). The interval adds dev-set residual
quantiles to the prediction: ID-dev residuals for cards from sets the model
has seen, temporal-dev residuals for sets it has not (the cold-start case).
Runs on CPU; --device cuda only when the NVIDIA GPU is free.
"""

from __future__ import annotations

import argparse
import os
import sys

_requested = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
if not _requested.startswith("cuda"):
    # "-1", not "": on Windows an empty value deletes the variable and CUDA stays visible.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset_v2 import (RAW, IMAGES, PRINTINGS, add_derived, card_base, load_sets,  # noqa: E402
                              priced_printings, reprint_count_asof)
from features import PRINTINGS_CSV, load_printings, prepare  # noqa: E402
from train_v2 import MODELS, mlp_inputs, xgb_predict  # noqa: E402

SNAPSHOT = "2026-11-02"
# TCGdex variants flags -> TCGplayer printing names, for cards with no price.
VARIANT_TO_PRINTING = {"normal": "normal", "holo": "holofoil", "reverse": "reverse-holofoil",
                       "firstEdition": "1st-edition"}


def load_bundle() -> dict:
    path = MODELS / "best.pkl"
    if not path.exists():
        raise SystemExit(f"{path} missing: run src/train_v2.py first")
    with open(path, "rb") as f:
        return pickle.load(f)


def rows_from_dataset(card_id: str, printing: str | None) -> tuple[pd.DataFrame, dict]:
    """Fallback without the raw cache (fresh clone): the card's printings.csv rows
    already hold every derived column, so they skip add_derived."""
    df = load_printings()
    rows = df[df["card_id"] == card_id]
    if rows.empty:
        raise SystemExit(f"{card_id}: not in data/printings.csv and no raw cache at {RAW}")
    if printing:
        rows = rows[rows["printing"] == printing]
        if rows.empty:
            raise SystemExit(f"{card_id} has no {printing} row in data/printings.csv")
    return rows.reset_index(drop=True), dict(zip(rows["printing"], rows["price"]))


def rows_from_card(card_id: str, printing: str | None) -> tuple[pd.DataFrame, dict]:
    """Model-ready rows for a dataset card, plus its snapshot prices."""
    path = RAW / "cards" / f"{card_id}.json"
    if not path.exists():
        return rows_from_dataset(card_id, printing)
    c = json.loads(path.read_text(encoding="utf-8"))
    sets = load_sets()
    if c["set"]["id"] not in sets:
        raise SystemExit(f"set {c['set']['id']} is excluded from the dataset (e.g. TCG Pocket)")
    tp = (c.get("pricing") or {}).get("tcgplayer") or {}
    prices = priced_printings(tp)
    printings = list(prices) or [VARIANT_TO_PRINTING[k] for k, v in (c.get("variants") or {}).items()
                                 if v and k in VARIANT_TO_PRINTING] or ["normal"]
    if printing:
        printings = [printing]
    base = card_base(c, sets[c["set"]["id"]], tp)
    base["snapshot_ts"] = SNAPSHOT
    rows = [{**base, "printing": p, "price": prices.get(p, np.nan), "is_primary_printing": 0}
            for p in printings]
    return derive(pd.DataFrame(rows)), prices


def rows_from_args(a) -> pd.DataFrame:
    sets = load_sets()
    s = sets.get(a.set_id) if a.set_id else None
    if a.set_id and s is None:
        raise SystemExit(f"unknown set id {a.set_id}")
    row = {
        "card_id": "local:" + Path(a.image).stem if a.image else "local:card",
        "name": a.name, "category": a.category, "rarity": a.rarity, "suffix": a.suffix or "none",
        "stage": a.stage or "none", "trainer_type": a.trainer_type or "none", "energy_type": "none",
        "type": a.type or "none", "hp": a.hp, "dex_id": a.dex_id if a.dex_id else np.nan,
        "illustrator": a.illustrator or "unknown",
        "set_id": s["id"] if s else "unknown", "set_name": s["name"] if s else "unknown",
        "serie": s["serie"]["id"] if s else (a.serie or "none"),
        "release_date": s.get("releaseDate") if s else a.release_date,
        "local_id": str(a.number) if a.number else None, "number": a.number,
        "set_official": ((s.get("cardCount") or {}).get("official") if s else None) or a.set_official or np.nan,
        "image": None, "snapshot_ts": SNAPSHOT,
        "var_normal": int(a.printing == "normal"), "var_holo": int(a.printing == "holofoil"),
        "var_reverse": int(a.printing == "reverse-holofoil"),
        "var_first_edition": int(a.printing.startswith("1st")), "var_wpromo": 0,
        "legal_standard": int(a.legal_standard), "legal_expanded": int(a.legal_standard),
        "regulation_mark": (a.regulation_mark or "none").upper(), "n_attacks": 0,
        "max_damage": np.nan, "dmg_per_energy": np.nan, "has_damage_modifier": 0, "retreat": np.nan,
        "has_ability": 0, "n_weaknesses": 0, "n_resistances": 0,
        "printing": a.printing, "price": np.nan, "is_primary_printing": 0,
    }
    if row["release_date"] is None:
        raise SystemExit("give --set-id or --release-date")
    return pd.DataFrame([row])


def embed_image(path: Path) -> tuple[np.ndarray, dict]:
    """CLIP features for an image not in the precomputed store (CPU, ~5 s)."""
    import torch
    from PIL import Image

    from image_features import FULL_ART_PAIR, PROMPTS, load_model

    model, preprocess, tokenizer = load_model("cpu")
    with torch.no_grad():
        f = model.encode_image(preprocess(Image.open(path).convert("RGB")).unsqueeze(0)).float()
        f = f / f.norm(dim=-1, keepdim=True)
        t = model.encode_text(tokenizer(list(PROMPTS.values()))).float()
        t = t / t.norm(dim=-1, keepdim=True)
    sims = dict(zip(PROMPTS, (f @ t.T).squeeze(0).numpy().tolist()))
    scale = float(model.logit_scale.exp())
    sims["full_art_prob"] = float(1 / (1 + np.exp(-scale * (sims[FULL_ART_PAIR[0]] - sims[FULL_ART_PAIR[1]]))))
    return f.squeeze(0).numpy(), sims


def derive(raw_rows: pd.DataFrame) -> pd.DataFrame:
    """Raw card rows -> model-ready rows, with reprint counts taken against the
    dataset catalogue (plus this card if it is new) exactly as the build does."""
    df = add_derived(raw_rows.copy())
    cat = pd.read_csv(PRINTINGS_CSV, usecols=["card_id", "name", "name_key", "release_date"])
    cat = cat.drop_duplicates("card_id")
    cat["release_date"] = pd.to_datetime(cat["release_date"])
    new = ~df["card_id"].isin(cat["card_id"])
    df["reprint_count"] = (df["name"].map(cat.groupby("name")["card_id"].count()).fillna(0).astype(int)
                           + new.astype(int))
    cat = pd.concat([cat, df.loc[new, cat.columns]]).drop_duplicates("card_id")
    df["reprint_count_asof"] = reprint_count_asof(df, cat)
    return prepare(df)


def predict(bundle: dict, df: pd.DataFrame, image: Path | None) -> pd.DataFrame:
    """df: model-ready rows (derive() output or printings.csv rows)."""
    builder = bundle["builder"]
    if image is not None and not (builder.needs_clip or bundle["kind"] == "mlp"):
        print(f"note: {bundle['method']} uses no image features; the image is ignored")
    if builder.needs_clip or bundle["kind"] == "mlp":
        cid = df["card_id"].iloc[0]
        img = image or (IMAGES / f"{cid}.webp")
        if not builder.clip.has([cid])[0] and img.exists():
            emb, zs = embed_image(img)
            builder.clip.add(cid, emb, zs)
    base = bundle["baseline"].predict(df)
    X = builder.transform(df)
    if bundle["kind"] == "mlp":
        M = mlp_inputs(X, df, builder.clip)
        pred = base + np.mean([m.predict(M) for m in bundle["model"]], axis=0)
    else:
        # Only the residual models were trained around the baseline.
        pred = xgb_predict(bundle["model"], X, None if bundle["kind"] == "xgb_full" else base)
    # A set with no training cards is the cold-start case, so it gets the
    # temporal-dev (new-set) interval. The saved model is trained on split_id
    # train, which covers every set in the snapshot, so this fires only for
    # sets released after 2026-11-02 or set ids unknown to the cache.
    p = pd.read_csv(PRINTINGS_CSV, usecols=["set_id", "split_id"])
    new_set = ~df["set_id"].isin(p.loc[p["split_id"] == "train", "set_id"]).to_numpy()
    q = np.where(new_set[:, None], bundle["interval"]["time_dev"], bundle["interval"]["id_dev"])
    return pd.DataFrame({
        "card_id": df["card_id"], "printing": df["printing"], "rarity": df["rarity"],
        "pred_usd": 10 ** pred.astype(float), "lo_usd": 10 ** (pred + q[:, 0]), "hi_usd": 10 ** (pred + q[:, 1]),
        "interval_from": np.where(new_set, "temporal dev", "ID dev"),
        "has_image": builder.clip.has(df["card_id"]),
    })


def main():
    ap = argparse.ArgumentParser(description="Predict a Pokemon card's TCGplayer market price.")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--card-id")
    ap.add_argument("--printing", choices=PRINTINGS)
    ap.add_argument("--image", type=Path)
    for arg in ["--rarity", "--name", "--category", "--set-id", "--serie", "--release-date", "--suffix",
                "--stage", "--trainer-type", "--type", "--illustrator", "--regulation-mark"]:
        ap.add_argument(arg)
    for arg in ["--hp", "--dex-id", "--number", "--set-official"]:
        ap.add_argument(arg, type=float)
    ap.add_argument("--legal-standard", action="store_true")
    a = ap.parse_args()

    bundle = load_bundle()
    lo, hi = bundle["interval"]["levels"]
    print(f"model: {bundle['method']} (interval: {lo:.0%}-{hi:.0%} dev residual quantiles)")
    if a.card_id:
        rows, prices = rows_from_card(a.card_id, a.printing)
        out = predict(bundle, rows, a.image)
        out["snapshot_usd"] = out["printing"].map(prices)  # actual 2026-11-02 price, for reference
    else:
        if not (a.image and a.rarity and a.printing and a.category and a.name):
            raise SystemExit("without --card-id give --image, --rarity, --printing, --category, --name")
        out = predict(bundle, derive(rows_from_args(a)), a.image)
    pd.set_option("display.width", 160)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
