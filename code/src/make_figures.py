"""Report figures (decision 15) from saved results; trains and evaluates nothing.

    python src/make_figures.py            # all four figures -> report/figures/
    python src/make_figures.py --png DIR  # also write PNG previews to DIR for checking

Inputs: results/v2/ablations/summary_{id,time}.csv, results/v2/metrics_test.json,
results/v2/shap/shap_groups.csv, results/v2/dev_predictions.csv, data/images/*.webp.
price_hist.pdf and rarity_rmse.pdf (midterm, from train.py) are left untouched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "v2"
OUT = ROOT.parent / "report" / "figures"
COL_W, PAGE_W = 3.25, 6.75  # ICML single / double column, inches

# Okabe-Ito: distinguishable under the common colour-vision deficiencies.
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00",
     "sky": "#56B4E9", "purple": "#CC79A7", "grey": "#8C8C8C"}
SPLIT_COLOR = {"id": C["blue"], "time": C["verm"]}
SPLIT_LABEL = {"id": "ID (grouped 5-fold CV)", "time": "temporal dev"}

GROUP_LABEL = {
    "rarity_basic": "rarity label", "rarity_structure": "rarity structure", "printing": "printing",
    "era": "era / age", "card_basic": "card basics", "product": "product", "playability": "playability",
    "species": "species", "popularity": "popularity",
}
FINAL = "XGBoost (full tabular)"


def style() -> None:
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        # Type 42 keeps text as real fonts so the PDF stays searchable and small.
        "pdf.fonttype": 42, "figure.dpi": 200, "savefig.dpi": 300,
    })


def save(fig, name: str, png_dir: Path | None) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    if png_dir:
        fig.savefig(png_dir / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- (1) ablations
def ablation_fig(png_dir):
    s = {k: pd.read_csv(RES / "ablations" / f"summary_{k}.csv").set_index("config") for k in ["id", "time"]}
    rows = [(f"logo:-{g}", f"$-$ {GROUP_LABEL[g]}") for g in
            ["printing", "era", "popularity", "species", "card_basic", "playability",
             "rarity_structure", "product", "rarity_basic"]]
    rows += [("full+set_illustrator", "+ set/illustrator enc."), ("full+image_zeroshot", "+ image zero-shot"),
             ("full+image_clip_pca8", "+ CLIP PCA-8"), ("full+both_pca8", "+ both image sets")]
    n_logo = 9
    y = np.arange(len(rows), dtype=float)
    y[n_logo:] += 0.6  # visual gap between "drop a group" and "add to full"
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.45), sharey=True)
    # Temporal x-range is clipped: set/illustrator (+0.151) would flatten every other bar.
    xmax = {"id": 0.125, "time": 0.05}
    for ax, k in zip(axes, ["id", "time"]):
        d = s[k].loc[[r for r, _ in rows]]
        mid, lo, hi = d["d_rmse"].to_numpy(), d["d_rmse_lo"].to_numpy(), d["d_rmse_hi"].to_numpy()
        sig = (lo > 0) | (hi < 0)
        clipped = np.minimum(mid, xmax[k])
        ax.barh(y, clipped, 0.7, color=[SPLIT_COLOR[k] if s_ else "white" for s_ in sig],
                edgecolor=SPLIT_COLOR[k], linewidth=0.7)
        err_lo, err_hi = np.clip(mid - lo, 0, None), np.clip(hi - mid, 0, None)
        ok = mid <= xmax[k]
        ax.errorbar(mid[ok], y[ok], xerr=[err_lo[ok], err_hi[ok]], fmt="none", ecolor="black",
                    elinewidth=0.6, capsize=1.2, capthick=0.6)
        for yi, m in zip(y[~ok], mid[~ok]):
            ax.text(xmax[k] * 0.97, yi, f"+{m:.3f}$\\rightarrow$", ha="right", va="center", fontsize=5.5,
                    color="white", fontweight="bold")
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_xlim(min(-0.01, lo.min() - 0.003), xmax[k])
        ax.set_title(SPLIT_LABEL[k], fontsize=7, pad=3)
        ax.grid(axis="x", linewidth=0.3, alpha=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in rows])
    axes[0].invert_yaxis()
    axes[1].tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.035, 1, 1))
    # One shared label centred under the panels: two per-panel labels collide at column width.
    x0, x1 = axes[0].get_position().x0, axes[1].get_position().x1
    fig.text((x0 + x1) / 2, 0.0, r"$\Delta$ RMSE vs full model ($\log_{10}$ price); filled = 95% CI excludes 0",
             ha="center", va="bottom", fontsize=6.5)
    save(fig, "ablations", png_dir)


# ---------------------------------------------------------- (2) OOD by tier
TIER_LABEL = {"0": "Common", "1": "Uncommon", "2": "Rare / Promo", "3": "Holo Rare", "4": "Double Rare / V",
              "5": "VMAX / VSTAR", "6": "Ultra / Illus. Rare", "7": "Secret Rare", "8": "Special Illus. Rare"}


def tier_fig(png_dir):
    m = json.load(open(RES / "metrics_test.json"))["results"]["ood"]
    methods = [("Rarity x era median", "rarity$\\times$era median", C["grey"]),
               (FINAL, "XGBoost (final)", C["blue"]),
               ("Fusion MLP", "fusion MLP", C["orange"]),
               ("Fine-tuned CLIP (residual)", "fine-tuned CLIP", C["green"])]
    methods = [x for x in methods if x[0] in m]
    # Blend weight is 1.0 on OOD, i.e. identical to the final model, so a separate bar adds nothing.
    tiers = [t for t, v in m[FINAL]["by_tier"].items() if v["n"] >= 20]
    tiers = sorted(tiers, key=int)
    y = np.arange(len(tiers))
    w = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for i, (key, lab, col) in enumerate(methods):
        vals = [m[key]["by_tier"][t]["rmse_log"] for t in tiers]
        ax.barh(y + (i - (len(methods) - 1) / 2) * w, vals, w, color=col, label=lab, linewidth=0)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{TIER_LABEL[t]} ({m[FINAL]['by_tier'][t]['n']})" for t in tiers])
    ax.invert_yaxis()
    ax.set_xlabel(r"OOD test RMSE ($\log_{10}$ price)")
    ax.grid(axis="x", linewidth=0.3, alpha=0.5)
    ax.set_axisbelow(True)
    # Above the axes so it never covers the long bars of the top tiers.
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False,
              columnspacing=1.0, handlelength=1.2)
    fig.tight_layout()
    save(fig, "ood_tier_rmse", png_dir)


# ---------------------------------------------------------------- (3) SHAP
def shap_fig(png_dir):
    g = pd.read_csv(RES / "shap" / "shap_groups.csv").sort_values("mean_abs_shap_id", ascending=False)
    y = np.arange(len(g))
    w = 0.4
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ax.barh(y - w / 2, g["mean_abs_shap_id"], w, label="ID dev", color=SPLIT_COLOR["id"], linewidth=0)
    ax.barh(y + w / 2, g["mean_abs_shap_time"], w, label="temporal dev", color=SPLIT_COLOR["time"], linewidth=0)
    for yi, a, b in zip(y, g["share_id"], g["share_time"]):
        ax.text(max(g.loc[g.index[yi], ["mean_abs_shap_id", "mean_abs_shap_time"]]) + 0.006, yi,
                f"{a:.0%} / {b:.0%}", va="center", fontsize=5.5, color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels([GROUP_LABEL.get(x, x) for x in g["group"]])
    ax.invert_yaxis()
    ax.set_xlim(0, g[["mean_abs_shap_id", "mean_abs_shap_time"]].to_numpy().max() * 1.28)
    ax.set_xlabel(r"mean |SHAP| per printing ($\log_{10}$ price)")
    ax.grid(axis="x", linewidth=0.3, alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, handlelength=1.2)
    fig.tight_layout()
    save(fig, "shap_groups", png_dir)


# ---------------------------------------------------------- (4) thumbnails
PRINTING_SHORT = {"normal": "normal", "holofoil": "holo", "reverse-holofoil": "rev. holo",
                  "1st-edition": "1st ed.", "unlimited": "unlimited",
                  "unlimited-holofoil": "unl. holo", "1st-edition-holofoil": "1st ed. holo"}
THUMB_PX = 200  # width; ~180 dpi at 1.1 in keeps the 12-card PDF near 1 MB


def thumb(card_id: str) -> np.ndarray | None:
    p = ROOT / "data" / "images" / f"{card_id}.webp"
    if not p.exists():
        return None
    im = Image.open(p).convert("RGB")
    im = im.resize((THUMB_PX, round(THUMB_PX * im.height / im.width)), Image.LANCZOS)
    # matplotlib embeds rasters losslessly (Flate), so pixel count alone sets the PDF size.
    return np.asarray(im)


def money(v: float) -> str:
    return f"\\${v:,.0f}" if v >= 10 else f"\\${v:.2f}"


def pick_cards(n: int = 6, best_min_usd: float = 20.0):
    d = pd.read_csv(RES / "dev_predictions.csv")
    d = d[d["split"] == "id"].copy()
    meta = pd.read_csv(ROOT / "data" / "printings.csv", usecols=["printing_id", "set_name"])
    d = d.merge(meta, on="printing_id", how="left")
    d["err"] = d[FINAL] - d["log_price"]
    d["has_img"] = [(ROOT / "data" / "images" / f"{c}.webp").exists() for c in d["card_id"]]
    d = d[d["has_img"]]
    # One printing per card: printings of a card share one image, so repeats would look like duplicates.
    worst = d.reindex(d["err"].abs().sort_values(ascending=False).index).drop_duplicates("card_id").head(n)
    # Best among printings worth >= $20: the absolute best are $0.10 commons, which teach nothing.
    pool = d[(10 ** d["log_price"] >= best_min_usd) & ~d["card_id"].isin(worst["card_id"])]
    best = pool.reindex(pool["err"].abs().sort_values().index).drop_duplicates("card_id").head(n)
    return best, worst


def thumb_fig(png_dir):
    best, worst = pick_cards()
    fig, axes = plt.subplots(2, 6, figsize=(PAGE_W, 3.55))
    for r, (rows, tag) in enumerate([(best, "most accurate (price $\\geq$ \\$20)"), (worst, "largest errors")]):
        for c, (_, row) in enumerate(rows.iterrows()):
            ax = axes[r, c]
            ax.imshow(thumb(row["card_id"]), interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            name = row["name"] if len(row["name"]) <= 20 else row["name"][:19] + "."
            sname = row["set_name"] if len(str(row["set_name"])) <= 22 else str(row["set_name"])[:21] + "."
            true, pred = 10 ** row["log_price"], 10 ** row[FINAL]
            ax.set_xlabel(f"{name}\n{sname}, {PRINTING_SHORT.get(row['printing'], row['printing'])}\n"
                          f"true {money(true)}  pred {money(pred)}", fontsize=5.5, labelpad=2,
                          linespacing=1.15)
        axes[r, 0].set_ylabel(tag, fontsize=6.5, labelpad=3)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.995, bottom=0.07, wspace=0.08, hspace=0.32)
    fig.savefig(OUT / "card_grid.pdf", pad_inches=0.02, bbox_inches="tight", dpi=200)
    if png_dir:
        fig.savefig(png_dir / "card_grid.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    cols = ["card_id", "printing", "name", "set_name", "log_price", FINAL, "err"]
    pd.concat([best.assign(row="best"), worst.assign(row="worst")])[["row"] + cols].to_csv(
        RES / "card_grid_cards.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", type=Path, default=None, help="also write PNG previews here")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.png:
        a.png.mkdir(parents=True, exist_ok=True)
    style()
    ablation_fig(a.png)
    tier_fig(a.png)
    shap_fig(a.png)
    thumb_fig(a.png)
    for f in ["ablations", "ood_tier_rmse", "shap_groups", "card_grid"]:
        print(f"{f}.pdf  {(OUT / f'{f}.pdf').stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
