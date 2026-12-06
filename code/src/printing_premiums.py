"""Within-card printing premiums: how much a printing raises price over its sibling.

Each comparison pairs two printings of the *same card* (same card_id), so card
identity, rarity and art are held fixed and the ratio isolates the printing.
Only rows in neither test split are used, so these descriptive numbers cannot
leak test information into the report.

Usage:  python src/printing_premiums.py
Writes: results/v2/printing_premiums.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v2" / "printing_premiums.csv"

# (premium printing, base printing): each pair is reported as premium / base.
PAIRS = [
    ("reverse-holofoil", "normal"),
    ("holofoil", "normal"),
    ("1st-edition", "unlimited"),
    ("1st-edition-holofoil", "unlimited-holofoil"),
]
N_BOOT = 2000
SEED = 0


def _paired_log_ratios(df: pd.DataFrame, hi: str, lo: str) -> pd.DataFrame:
    wide = df.pivot_table(index="card_id", columns="printing", values="log_price", aggfunc="first")
    if hi not in wide or lo not in wide:
        return pd.DataFrame(columns=["card_id", "d"])
    both = wide[[hi, lo]].dropna()
    return pd.DataFrame({"card_id": both.index, "d": both[hi] - both[lo]})


def _summarise(d: np.ndarray, rng: np.random.Generator) -> dict:
    # Median, not mean: a handful of chase cards have 100x premiums that would
    # dominate a mean of ratios.
    boots = np.median(rng.choice(d, size=(N_BOOT, len(d)), replace=True), axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_cards": len(d),
        "median_ratio": 10 ** np.median(d),
        "ci_lo": 10**lo,
        "ci_hi": 10**hi,
        "q25_ratio": 10 ** np.percentile(d, 25),
        "q75_ratio": 10 ** np.percentile(d, 75),
        "share_premium_gt_1": float((d > 0).mean()),
    }


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "printings.csv")
    df = df[(df.split_id != "test") & (df.split_ood != "test")]
    era = df.groupby("card_id")["serie"].first()
    rng = np.random.default_rng(SEED)

    rows = []
    for hi, lo in PAIRS:
        pairs = _paired_log_ratios(df, hi, lo)
        if pairs.empty:
            continue
        pairs["serie"] = pairs.card_id.map(era)
        rows.append({"premium": hi, "base": lo, "era": "all", **_summarise(pairs.d.to_numpy(), rng)})
        for serie, g in pairs.groupby("serie"):
            if len(g) >= 30:  # smaller groups give unusable intervals
                rows.append({"premium": hi, "base": lo, "era": serie, **_summarise(g.d.to_numpy(), rng)})

    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, float_format="%.3f")
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(out.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
