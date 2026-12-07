"""Print the report's derived numbers that no other script writes.

Reads saved predictions only: no model is fitted and no test set is rescored
with a new model, so this is safe to rerun.

Usage:  python src/report_numbers.py
Writes: results/v2/report_numbers.txt (same text as stdout)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from features import load_printings

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "v2"
FINAL, LOOKUP, MIDTERM = "XGBoost (full tabular)", "Rarity x era median", "XGBoost (midterm feats)"
LOG2X = np.log10(2) + 1e-9  # exactly 2x counts as inside, as in train_v2.py
lines: list[str] = []


def say(text: str = "") -> None:
    lines.append(text)
    print(text)


def rmse(d: pd.DataFrame, col: str) -> float:
    return float(np.sqrt(((d[col] - d["log_price"]) ** 2).mean()))


def ood_sets() -> None:
    t = pd.read_csv(RES / "test_predictions.csv")
    t = t[t["split"] == "ood"]
    say("OOD test by set: final, lookup, difference (Section 5, Test results)")
    for s, g in t.groupby("set_id"):
        a, b = rmse(g, FINAL), rmse(g, LOOKUP)
        say(f"  {s}: n={len(g)} {a:.3f} {b:.3f} {a - b:+.3f}")
    say("Difference with one set left out")
    for s in sorted(t["set_id"].unique()):
        g = t[t["set_id"] != s]
        say(f"  without {s}: {rmse(g, FINAL) - rmse(g, LOOKUP):+.3f}")


def dev_errors() -> None:
    d = pd.read_csv(RES / "dev_predictions.csv")
    meta = load_printings()
    d = d.merge(meta[["printing_id", "is_chase"]], on="printing_id", validate="many_to_one")
    for split in ["id", "time"]:
        g = d[d["split"] == split]
        err, mid = g[FINAL] - g["log_price"], g[MIDTERM] - g["log_price"]
        off = err.abs() > LOG2X
        say(f"{split} dev errors (Section 6.1)")
        say(f"  off by >2x: {off.sum()} of {len(g)} ({off.mean():.1%}); midterm features {(mid.abs() > LOG2X).mean():.1%}")
        say(f"  over/under: {(off & (err > 0)).sum()}/{(off & (err < 0)).sum()} ({(err[off] > 0).mean():.0%} over)")
        over = off & (err > 0)
        say(f"  share of those overpredictions under $5: {(g.loc[over, 'log_price'] < np.log10(5)).mean():.0%}")
        say(f"  bias on printings over $100: {err[g['log_price'] > 2].mean():+.2f}")
        c = g["is_chase"] == 1
        say(f"  chase species: bias {err[c].mean():+.2f} (midterm features {mid[c].mean():+.2f}); "
            f"off by >2x {off[c].mean():.0%} vs {off[~c].mean():.0%} for other species")


def error_sample() -> None:
    e = pd.read_csv(RES / "error_sample.csv")
    d = pd.read_csv(RES / "dev_predictions.csv")
    # The category and note columns are labels; only the choice of rows can be recomputed.
    for split, n in [("id", 50), ("time", 12)]:
        g = d[d["split"] == split]
        drawn = g[(g[FINAL] - g["log_price"]).abs() > LOG2X].sample(n, random_state=467)
        same = list(drawn["printing_id"]) == list(e.loc[e["split"] == split, "printing_id"])
        say(f"{split} error sample redrawn with random_state=467 matches error_sample.csv: {same}")
    say("Error categories (Table 4)")
    say(e.groupby(["split", "category", "direction"]).size().unstack(fill_value=0).to_string())
    i = e[e["split"] == "id"]
    say(f"ID sample, overpredicted and under $5: {((i['direction'] == 'over') & (i['true_usd'] < 5)).sum()} of {len(i)}")


def main() -> None:
    ood_sets()
    dev_errors()
    error_sample()
    (RES / "report_numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
