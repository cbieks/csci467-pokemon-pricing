"""TreeSHAP interpretation of the best dev model (decision 12).

Explains "XGBoost (full tabular)" exactly as train_v2.py selected it: the
model and feature builder are read from train_v2's finished-pair cache, so
the numbers here describe the same fitted trees as summary_dev.csv rather
than a refit that could differ (XGBoost subsampling depends on threads).

  ID:       split_id train model, 2,000-row random sample of ID dev
  temporal: split_time train model, all temporal-dev rows

SHAP values come from XGBoost's own exact TreeSHAP (pred_contribs), which is
multithreaded and needs no extra dependency; the shap package only draws the
beeswarm. Dev rows only: test splits are never loaded.

Outputs in results/v2/shap/:
  shap_columns_{id,time}.csv   mean |SHAP| per model input column
  shap_features.csv            per original feature (one-hot levels summed per row first)
  shap_groups.csv              per feature group, ID vs temporal
  shap_examples.csv            top contributors for 5 high-value ID-dev cards
  beeswarm_{id,time}.pdf       top 15 columns
  groups.pdf                   grouped bars, ID vs temporal

  python src/explain.py
"""

from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # "-1": an empty value is dropped on Windows

import hashlib
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ALL_GROUPS, CLIP_NPZ, POPULARITY_CSV, PRINTINGS_CSV  # noqa: E402

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[0]
CACHE = ROOT / "results" / "v2" / "cache"
OUT = ROOT / "results" / "v2" / "shap"
SEED = 0
N_ID_SAMPLE = 2000
N_THREADS = 8
TOP = 15
SPLIT_LABEL = {"id": "ID dev", "time": "temporal dev"}

GROUP_LABEL = {"rarity_basic": "Rarity label", "rarity_structure": "Rarity structure", "printing": "Printing",
               "era": "Era / age", "card_basic": "Card basics", "product": "Product", "playability": "Playability",
               "species": "Species", "popularity": "Popularity"}


def cached_pair_path(name: str) -> Path:
    """Same key as train_v2.cached_pair (quick=False, device=cpu): a stale
    cache would explain a model that no longer matches the reported numbers."""
    h = hashlib.sha256(json.dumps([name, False, "cpu"]).encode())
    for f in [PRINTINGS_CSV, CLIP_NPZ, POPULARITY_CSV, SRC / "features.py", SRC / "train_v2.py", SRC / "models_mlp.py"]:
        h.update(f.read_bytes())
    path = CACHE / f"pair_{name}_{h.hexdigest()[:16]}.pkl"
    if not path.exists():
        sys.exit(f"{path} missing: run src/train_v2.py first (its cache holds the selected models)")
    return path


def column_owner(builder) -> dict[str, tuple[str, str]]:
    """Model column -> (original feature, group). One-hot columns map back to
    their categorical; *_isna indicators to their numeric feature."""
    group_of = {}
    for g in builder.groups:
        for c in ALL_GROUPS[g]["cat"] + ALL_GROUPS[g]["num"]:
            group_of.setdefault(c, g)
    return group_of


def owners(columns, builder) -> pd.DataFrame:
    group_of = column_owner(builder)
    rows = []
    for col in columns:
        if col in builder.num:
            feat = col
        elif col.endswith("_isna") and col[:-5] in builder.num:
            feat = col[:-5]
        else:
            # Longest matching prefix: "trainer_type_" must not match "type_".
            feat = max((c for c in builder.cat if col.startswith(c + "_")), key=len)
        rows.append({"column": col, "feature": feat, "group": group_of[feat]})
    return pd.DataFrame(rows)


def tree_shap(model, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    booster = model.get_booster()
    booster.set_param({"nthread": N_THREADS})
    rounds = model.best_iteration + 1  # the early-stopped model that produced the dev numbers
    contrib = booster.predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=(0, rounds))
    pred = model.predict(X, iteration_range=(0, rounds))
    # SHAP additivity: contributions + bias reproduce the prediction.
    assert np.allclose(contrib.sum(1), pred, atol=1e-3), "TreeSHAP does not add up to the prediction"
    return contrib[:, :-1], float(contrib[0, -1])


def explain_split(name: str) -> dict:
    with open(cached_pair_path(name), "rb") as f:
        res = pickle.load(f)
    builder, model = res["artifacts"]["xgb_full"]
    ev = res["eval"]
    if name == "id":
        ev = ev.sample(N_ID_SAMPLE, random_state=SEED)
    X = builder.transform(ev)
    shap_vals, base = tree_shap(model, X)
    own = owners(X.columns, builder)
    print(f"{name}: {len(X)} rows x {X.shape[1]} columns, base value {base:.3f}", flush=True)
    return {"res": res, "builder": builder, "model": model, "ev": ev, "X": X, "shap": shap_vals,
            "base": base, "owners": own}


def feature_shap(shap_vals: np.ndarray, own: pd.DataFrame) -> pd.DataFrame:
    """Rows x original features: per-row sums over a feature's columns (SHAP is additive)."""
    return pd.DataFrame(shap_vals, columns=own["column"]).T.groupby(own["feature"].to_numpy()).sum().T


def importance_tables(runs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    feats, groups = [], []
    for name, r in runs.items():
        cols = r["owners"].assign(mean_abs_shap=np.abs(r["shap"]).mean(0)).sort_values("mean_abs_shap", ascending=False)
        cols.to_csv(OUT / f"shap_columns_{name}.csv", index=False)
        fs = feature_shap(r["shap"], r["owners"])
        group_of = r["owners"].drop_duplicates("feature").set_index("feature")["group"]
        feats.append(pd.DataFrame({"feature": fs.columns, "group": group_of[fs.columns].to_numpy(),
                                   f"mean_abs_shap_{name}": np.abs(fs).mean(axis=0).to_numpy()}))
        gs = fs.T.groupby(group_of[fs.columns].to_numpy()).sum().T
        groups.append(np.abs(gs).mean(axis=0).rename(f"mean_abs_shap_{name}"))
    feat = feats[0].merge(feats[1], on=["feature", "group"], how="outer").sort_values("mean_abs_shap_id", ascending=False)
    grp = pd.concat(groups, axis=1).rename_axis("group").reset_index()
    for name in runs:
        grp[f"share_{name}"] = grp[f"mean_abs_shap_{name}"] / grp[f"mean_abs_shap_{name}"].sum()
    grp = grp.sort_values("mean_abs_shap_id", ascending=False)
    feat.to_csv(OUT / "shap_features.csv", index=False, float_format="%.4f")
    grp.to_csv(OUT / "shap_groups.csv", index=False, float_format="%.4f")
    return feat, grp


def pretty(col: str) -> str:
    return col.replace("_", " ")


def beeswarm(r: dict, name: str) -> None:
    import shap
    expl = shap.Explanation(values=r["shap"], base_values=np.full(len(r["X"]), r["base"]),
                            data=r["X"].to_numpy(), feature_names=[pretty(c) for c in r["X"].columns])
    plt.rcParams.update({"font.size": 7, "figure.dpi": 200})
    # shap jitters and shuffles points with the global numpy RNG; seed it so the PDF is reproducible.
    np.random.seed(SEED)
    shap.plots.beeswarm(expl, max_display=TOP + 1, show=False, plot_size=None, color_bar=True, s=3)
    fig = plt.gcf()
    fig.set_size_inches(3.25, 3.4)
    ax = fig.axes[0]
    # The last row is shap's "sum of other features"; keep it, it shows what the top 15 leave out.
    ax.set_xlabel(f"SHAP value ($\\log_{{10}}$ price), {SPLIT_LABEL[name]}", fontsize=7)
    ax.tick_params(labelsize=6)
    for a in fig.axes[1:]:  # colour bar
        a.tick_params(labelsize=6)
        a.set_ylabel("feature value", fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"beeswarm_{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def group_bars(grp: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "figure.dpi": 200})
    g = grp.sort_values("mean_abs_shap_id", ascending=False)
    y = np.arange(len(g))
    w = 0.4
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    ax.barh(y - w / 2, g["mean_abs_shap_id"], w, label="ID dev", color="#4C72B0")
    ax.barh(y + w / 2, g["mean_abs_shap_time"], w, label="temporal dev", color="#DD8452")
    ax.set_yticks(y)
    ax.set_yticklabels([GROUP_LABEL.get(x, x) for x in g["group"]])
    ax.invert_yaxis()
    ax.set_xlabel(r"mean |SHAP| ($\log_{10}$ price)")
    # Above the axes, as in rarity_rmse.pdf, so it never covers bars.
    ax.legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False,
              columnspacing=1.0, handlelength=1.5)
    fig.tight_layout()
    fig.savefig(OUT / "groups.pdf", bbox_inches="tight")
    plt.close(fig)


def fmt(v) -> str:
    return f"{v:.3g}" if isinstance(v, (float, np.floating)) else str(v)


def examples(r_id: dict, k: int = 5) -> pd.DataFrame:
    """Five high-value ID-dev cards: the three priciest Special Illustration
    Rares and the two priciest other chase-species printings. Drawn from all
    ID-dev rows, not only the 2,000-row sample."""
    ev = r_id["res"]["eval"]
    sir = ev[ev["is_special_illustration"] == 1].nlargest(3, "log_price")
    chase = ev[(ev["is_chase"] == 1) & ~ev.index.isin(sir.index)].nlargest(k - len(sir), "log_price")
    pick = pd.concat([sir, chase])
    X = r_id["builder"].transform(pick)
    shap_vals, base = tree_shap(r_id["model"], X)
    fs = feature_shap(shap_vals, owners(X.columns, r_id["builder"]))
    raw = r_id["builder"]._raw(r_id["builder"]._add_image_cols(pick), oof=False)
    rows = []
    for i, (_, card) in enumerate(pick.iterrows()):
        contrib = fs.iloc[i].sort_values(key=np.abs, ascending=False).head(5)
        top = "; ".join(f"{f}={fmt(raw.iloc[i][f])} ({v:+.2f})" for f, v in contrib.items())
        rows.append({"card": card["name"], "set": card["set_name"], "rarity": card["rarity_canon"],
                     "printing": card["printing"], "price_usd": round(10 ** card["log_price"], 2),
                     "pred_usd": round(float(10 ** (base + shap_vals[i].sum())), 2), "base_usd": round(10 ** base, 2),
                     "top_contributors_log10": top})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "shap_examples.csv", index=False)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {name: explain_split(name) for name in ["id", "time"]}
    feat, grp = importance_tables(runs)
    for name, r in runs.items():
        beeswarm(r, name)
    group_bars(grp)
    ex = examples(runs["id"])
    pd.set_option("display.width", 250, "display.max_colwidth", 200)
    print(grp.round(4).to_string(index=False))
    print(feat.head(15).round(4).to_string(index=False))
    print(ex.to_string(index=False))


if __name__ == "__main__":
    main()
