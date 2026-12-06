"""Build data/external/popularity.csv: one external popularity score per species.

Primary source: Thomas Game Docs' pairwise fan poll (~1.6M "which do you prefer"
votes, all 1025 species, published mid-2025). score = the species' pairwise win
rate in [0, 1]. A win rate is used instead of first-choice counts because it is
informative for every species, while first-choice polls leave the long tail at
0-3 votes.

Secondary column: log10(1 + votes) from the 2019 r/pokemon favourite-Pokemon
survey (52,725 responses, Gen 1-7 only), kept as a cross-check and an ablation
option. It is NaN for Gen 8-9.

By default the script parses the raw copies committed in data/external/raw/,
so the CSV is reproducible even if the page changes (the poll page is live and
its percentages can drift). --refresh re-downloads both sources and rewrites
the raw copies first.
"""

import argparse
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
RAW = EXT / "raw"
TGD_RAW = RAW / "thomasgamedocs_pairwise.csv"
R2019_RAW = RAW / "reddit2019_votes.csv"

TGD_URL = "https://thomasgamedocs.com/pokemon/"
R2019_URL = ("https://raw.githubusercontent.com/arturomoncadatorres/"
             "favorite-pokemon/master/data/df_ranked.csv")

# The dex number is only present in the sprite filename, so it is taken from
# there rather than by matching names (which differ in punctuation/forms).
TGD_ROW = re.compile(
    r"<td>(\d+)</td>\s*<td>(.*?)</td>\s*<td>([\d.]+)%</td>\s*"
    r'<td><img src="Imgs/(\d+)\.png"></td>')


def refresh_raw() -> None:
    headers = {"User-Agent": "csci467-course-project (USC)"}
    RAW.mkdir(parents=True, exist_ok=True)

    html = requests.get(TGD_URL, headers=headers, timeout=60).text
    rows = TGD_ROW.findall(html)
    tgd = pd.DataFrame(rows, columns=["rank", "species", "win_pct", "dex_id"])
    tgd = tgd.astype({"rank": int, "win_pct": float, "dex_id": int})
    if len(tgd) < 1000 or tgd.dex_id.duplicated().any():
        raise RuntimeError(f"Thomas Game Docs page layout changed: parsed {len(tgd)} rows")
    tgd["fetched"] = date.today().isoformat()
    tgd.to_csv(TGD_RAW, index=False)

    r = pd.read_csv(R2019_URL, index_col=0)
    r = r.rename_axis("dex_id").reset_index()[["dex_id", "name", "votes"]]
    r = r.rename(columns={"name": "species"}).astype({"votes": int})
    r.sort_values("dex_id").to_csv(R2019_RAW, index=False)
    print(f"refreshed raw copies: {len(tgd)} TGD rows, {len(r)} reddit2019 rows")


def build() -> pd.DataFrame:
    tgd = pd.read_csv(TGD_RAW)
    r2019 = pd.read_csv(R2019_RAW)

    out = pd.DataFrame({
        "dex_id": tgd.dex_id,
        "species": tgd.species,
        "score": (tgd.win_pct / 100.0).round(4),
        "source": "thomasgamedocs_pairwise_2025",
    })
    log_votes = np.log10(1 + r2019.set_index("dex_id").votes)
    out["score_reddit2019"] = out.dex_id.map(log_votes).round(4)
    out = out.sort_values("dex_id").reset_index(drop=True)
    assert out.dex_id.is_unique and out.score.between(0, 1).all()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true",
                    help="re-download sources (overwrites committed raw copies)")
    args = ap.parse_args()
    if args.refresh:
        refresh_raw()
    out = build()
    out.to_csv(EXT / "popularity.csv", index=False)
    print(f"wrote {len(out)} species to {EXT / 'popularity.csv'}; "
          f"{out.score_reddit2019.notna().sum()} have reddit2019 votes")


if __name__ == "__main__":
    main()
