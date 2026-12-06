"""Feature-group ablations for the best model, XGBoost on full tabular features
(decision 12). Dev data only: test rows are never loaded into a model or metric.

Settings
  ID:       repeated grouped 5-fold CV over split_id train+dev. Folds group by
            name_key (all printings and reprints of a name share a fold) and are
            reshuffled per seed: 3 seeds x 5 folds = 15 cells. Hyperparameters:
            the ID dev choice from metrics_dev.json (fixed n_estimators, so no
            early stopping and nothing is tuned on the held-out fold).
  temporal: split_time train -> split_time dev, 3 XGBoost seeds, temporal dev
            hyperparameters.

Uncertainty (95%, percentile)
  ID:       bootstrap over the 15 (seed, fold) cells, 10,000 resamples, of the
            mean per-cell metric. Deltas are paired (same cell, same seed).
            Cells share training rows, so this understates the true variance
            (no unbiased CV variance estimator exists); treat it as a lower bound.
  temporal: cluster bootstrap over the dev sets (1,000 resamples): a resample
            draws sets with replacement and recomputes each seed's metric on
            the drawn rows, then averages seeds. Deltas use the same resample
            for both configurations. Temporal dev has only 7 sets, so these
            intervals are wide and coarse.

Feature matrices are built per group (FeatureBuilder([group])) and concatenated:
every learned transform in features.py is per column, so this equals one joint
builder up to column order, and lets 30+ configurations share one build per cell.

  python src/ablations.py            # ~20-30 min on 8 CPU threads
  python src/ablations.py --quick    # smoke test (1 seed, 2 folds, few configs)
"""

from __future__ import annotations

import os

# "-1", not "": on Windows an empty value deletes the variable and CUDA stays visible.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ClipStore, FeatureBuilder, load_printings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "results" / "v2"
OUT = V2 / "ablations"
CACHE = OUT / "cache"
N_JOBS = 8
SEEDS = [0, 1, 2]
K_FOLDS = 5
N_BOOT_ID = 10_000
N_BOOT_TIME = 1_000
LOG2 = np.log10(2) + 1e-9  # same inclusive within-2x as train_v2.metrics
PCA_KS = [8, 16, 32]

# set_illustrator is excluded from "full" because dev chose that (train_v2); it is
# tested below as an addition so the report can show why.
FULL = ["rarity_basic", "rarity_structure", "printing", "era", "card_basic", "product",
        "playability", "species", "popularity"]
CORE = ["rarity_basic", "era", "printing"]
FORWARD = ["rarity_basic", "rarity_structure", "printing", "era", "card_basic", "species",
           "popularity", "playability", "product"]  # then + images (chosen k)


def pca_block(k: int) -> str:
    return f"image_clip_pca_{k}"


def build_configs() -> dict[str, list[str]]:
    cfg = {"full": FULL}
    for g in FULL:
        cfg[f"logo:-{g}"] = [x for x in FULL if x != g]
    cfg["core"] = CORE
    for g in FULL:
        if g not in CORE:
            cfg[f"add:+{g}"] = CORE + [g]
    cfg["full+set_illustrator"] = FULL + ["set_illustrator"]
    cfg["full+image_zeroshot"] = FULL + ["image_zeroshot"]
    for k in PCA_KS:
        cfg[f"full+image_clip_pca{k}"] = FULL + [pca_block(k)]
        cfg[f"full+both_pca{k}"] = FULL + ["image_zeroshot", pca_block(k)]
    for i in range(1, len(FORWARD) + 1):
        cfg[f"fwd{i}:+{FORWARD[i - 1]}"] = FORWARD[:i]
    # Drop duplicates (e.g. the last forward step is "full"), keeping the first name.
    seen, out = {}, {}
    for name, groups in cfg.items():
        key = frozenset(groups)
        if key in seen:
            continue
        seen[key] = name
        out[name] = groups
    return out


def alias(configs: dict[str, list[str]], groups: list[str]) -> str:
    key = frozenset(groups)
    return next(n for n, g in configs.items() if frozenset(g) == key)


# ---------- features ----------

def build_blocks(tr: pd.DataFrame, ev: pd.DataFrame, blocks: set[str], clip: ClipStore) -> dict:
    out = {}
    for b in sorted(blocks):
        if b.startswith("image_clip_pca_"):
            fb = FeatureBuilder(["image_clip_pca"], pca_k=int(b.rsplit("_", 1)[1]), clip=clip)
        else:
            fb = FeatureBuilder([b], clip=clip)
        out[b] = (fb.fit_transform(tr), fb.transform(ev))
    return out


def assemble(blocks: dict, groups: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = pd.concat([blocks[g][0] for g in groups], axis=1)
    b = pd.concat([blocks[g][1] for g in groups], axis=1)
    keep = ~a.columns.duplicated()  # has_image appears in both image groups
    return a.loc[:, keep], b.loc[:, keep]


def fit_predict(Xa, ya, Xb, params: dict, seed: int) -> np.ndarray:
    model = XGBRegressor(tree_method="hist", device="cpu", n_jobs=N_JOBS, random_state=seed, **params)
    model.fit(Xa, ya)
    return model.predict(Xb)


# ---------- settings ----------

def outer_folds(name_key: pd.Series, seed: int) -> np.ndarray:
    # Salted by seed so each repeat is a different grouped partition; the salt also
    # keeps the outer folds independent of features.name_fold (the OOF-encoding folds).
    return np.array([int(hashlib.sha256(f"outer{seed}:{n}".encode()).hexdigest(), 16) % K_FOLDS
                     for n in name_key])


def cached(path: Path, fn):
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    res = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".tmp"), "wb") as f:
        pickle.dump(res, f)
    os.replace(path.with_suffix(".tmp"), path)
    return res


def run_id(df, configs, params, clip, seeds, folds, tag) -> pd.DataFrame:
    data = df[df["split_id"].isin(["train", "dev"])].reset_index(drop=True)
    blocks_needed = {g for gs in configs.values() for g in gs}
    rows = []
    for seed in seeds:
        fold = outer_folds(data["name_key"], seed)
        for f in folds:
            def cell():
                t0 = time.time()
                tr, ev = data[fold != f], data[fold == f]
                blocks = build_blocks(tr, ev, blocks_needed, clip)
                y_tr, y_ev = tr["log_price"].to_numpy(), ev["log_price"].to_numpy()
                prim = ev["is_primary_printing"].to_numpy() == 1
                out = []
                for name, groups in configs.items():
                    Xa, Xb = assemble(blocks, groups)
                    err = fit_predict(Xa, y_tr, Xb, params, seed) - y_ev
                    out.append({"config": name, "seed": seed, "fold": f, "n": len(err),
                                "rmse": float(np.sqrt(np.mean(err ** 2))),
                                "rmse_primary": float(np.sqrt(np.mean(err[prim] ** 2))),
                                "within_2x": float(np.mean(np.abs(err) <= LOG2))})
                print(f"  id seed {seed} fold {f}: {len(configs)} configs in {time.time() - t0:.0f}s", flush=True)
                return out
            rows += cached(CACHE / f"id_{tag}_s{seed}_f{f}.pkl", cell)
    return pd.DataFrame(rows)


def run_time(df, configs, params, clip, seeds, tag) -> dict:
    def go():
        t0 = time.time()
        tr = df[df["split_time"] == "train"]
        ev = df[df["split_time"] == "dev"]
        blocks = build_blocks(tr, ev, {g for gs in configs.values() for g in gs}, clip)
        preds = {}
        for name, groups in configs.items():
            Xa, Xb = assemble(blocks, groups)
            preds[name] = np.stack([fit_predict(Xa, tr["log_price"].to_numpy(), Xb, params, s) for s in seeds])
            print(f"  time {name}: {time.time() - t0:.0f}s", flush=True)
        return {"eval": ev[["printing_id", "set_id", "printing", "rarity_tier", "rarity_canon",
                            "is_primary_printing", "log_price"]].reset_index(drop=True), "preds": preds}
    return cached(CACHE / f"time_{tag}.pkl", go)


# ---------- uncertainty ----------

def ci(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def summarize_id(cells: pd.DataFrame, rng) -> pd.DataFrame:
    piv = {m: cells.pivot_table(index=["seed", "fold"], columns="config", values=m) for m in ["rmse", "within_2x"]}
    n_cells = len(piv["rmse"])
    idx = rng.integers(0, n_cells, size=(N_BOOT_ID, n_cells))
    rows = []
    for c in piv["rmse"].columns:
        row = {"config": c}
        for m, p in piv.items():
            v, d = p[c].to_numpy(), (p[c] - p["full"]).to_numpy()
            row[m] = v.mean()
            row[f"{m}_lo"], row[f"{m}_hi"] = ci(v[idx].mean(1))
            row[f"d_{m}"] = d.mean()
            row[f"d_{m}_lo"], row[f"d_{m}_hi"] = ci(d[idx].mean(1))
        row["rmse_primary"] = piv_primary(cells, c)
        rows.append(row)
    return pd.DataFrame(rows)


def piv_primary(cells, c):
    return float(cells.loc[cells.config == c, "rmse_primary"].mean())


class SetBootstrap:
    """Cluster bootstrap over sets: weights W[b, set] = how often set was drawn."""

    def __init__(self, set_ids: np.ndarray, rng):
        self.codes, self.sets = pd.factorize(set_ids)
        s = len(self.sets)
        self.W = rng.multinomial(s, np.full(s, 1 / s), size=N_BOOT_TIME).astype(float)

    def per_set(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return np.bincount(self.codes[mask], weights=values[mask], minlength=len(self.sets))

    def stats(self, preds: np.ndarray, y: np.ndarray, mask: np.ndarray):
        """preds (seeds, n) -> point and bootstrap draws of seed-mean RMSE and within-2x."""
        n_set = self.per_set(np.ones_like(y), mask)
        n_b = self.W @ n_set
        with np.errstate(invalid="ignore", divide="ignore"):
            r_b = np.mean([np.sqrt(self.W @ self.per_set((p - y) ** 2, mask) / n_b) for p in preds], 0)
            w_b = np.mean([self.W @ self.per_set((np.abs(p - y) <= LOG2).astype(float), mask) / n_b
                           for p in preds], 0)
        r = float(np.mean([np.sqrt(np.mean((p[mask] - y[mask]) ** 2)) for p in preds]))
        w = float(np.mean([np.mean(np.abs(p[mask] - y[mask]) <= LOG2) for p in preds]))
        return r, w, r_b, w_b


def compare_time(boot, preds, y, mask, c, ref="full") -> dict:
    r, w, r_b, w_b = boot.stats(preds[c], y, mask)
    r0, w0, r0_b, w0_b = boot.stats(preds[ref], y, mask)
    row = {"config": c, "n": int(mask.sum()), "rmse": r, "within_2x": w,
           "d_rmse": r - r0, "d_within_2x": w - w0}
    row["rmse_lo"], row["rmse_hi"] = ci(r_b)
    row["within_2x_lo"], row["within_2x_hi"] = ci(w_b)
    row["d_rmse_lo"], row["d_rmse_hi"] = ci(r_b - r0_b)
    row["d_within_2x_lo"], row["d_within_2x_hi"] = ci(w_b - w0_b)
    return row


def summarize_time(res, boot) -> pd.DataFrame:
    y = res["eval"]["log_price"].to_numpy()
    allm = np.ones(len(y), bool)
    prim = res["eval"]["is_primary_printing"].to_numpy() == 1
    rows = []
    for c, p in res["preds"].items():
        row = compare_time(boot, res["preds"], y, allm, c)
        row["rmse_primary"] = float(np.mean([np.sqrt(np.mean((q[prim] - y[prim]) ** 2)) for q in p]))
        rows.append(row)
    return pd.DataFrame(rows)


def breakdown_time(res, boot, image_configs, min_n=20) -> pd.DataFrame:
    ev, y = res["eval"], res["eval"]["log_price"].to_numpy()
    rows = []
    for col in ["rarity_tier", "rarity_canon", "printing"]:
        for level, idx in ev.groupby(col).indices.items():
            if len(idx) < min_n:
                continue
            mask = np.zeros(len(y), bool)
            mask[idx] = True
            for c in ["full"] + image_configs:
                rows.append({"by": col, "level": str(level),
                             **compare_time(boot, res["preds"], y, mask, c)})
    return pd.DataFrame(rows)


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    configs = build_configs()
    seeds, folds = SEEDS, list(range(K_FOLDS))
    if args.quick:
        keep = ["full", "logo:-printing", "core", "full+image_zeroshot", "full+both_pca8"]
        configs = {k: configs[k] for k in keep}
        seeds, folds = [0], [0, 1]
    chosen = json.load(open(V2 / "metrics_dev.json"))["chosen"]
    params = {s: {k: v for k, v in chosen[s]["xgb_full"].items()} for s in ["id", "time"]}
    assert all(chosen[s]["tabular_option"] == "no_set_illustrator" for s in ["id", "time"]), \
        "FULL assumes dev dropped set_illustrator; update FULL if train_v2 chose otherwise"
    # Cache key: configs, settings and the code they depend on, so edits invalidate it.
    h = hashlib.sha256(json.dumps([configs, params, seeds, N_JOBS]).encode())
    for f in ["features.py", "ablations.py"]:
        h.update((Path(__file__).resolve().parent / f).read_bytes())
    h.update((ROOT / "data" / "printings.csv").read_bytes())
    tag = ("quick_" if args.quick else "") + h.hexdigest()[:12]

    df = load_printings()
    clip = ClipStore()
    print(f"{len(configs)} configs; ID {len(seeds)}x{len(folds)} cells, temporal {len(seeds)} seeds", flush=True)

    rng = np.random.default_rng(0)
    print("== temporal ==", flush=True)
    tres = run_time(df, configs, params["time"], clip, seeds, tag)
    print("== ID CV ==", flush=True)
    cells = run_id(df, configs, params["id"], clip, seeds, folds, tag)

    sid = summarize_id(cells, rng)
    boot = SetBootstrap(tres["eval"]["set_id"].to_numpy(), rng)
    stime = summarize_time(tres, boot)

    # PCA size: chosen per setting on that setting's own metric (full + CLIP-PCA),
    # then reused for the zero-shot + PCA combination.
    def pick_k(s):
        r = s.set_index("config")["rmse"]
        cands = [k for k in PCA_KS if f"full+image_clip_pca{k}" in r]
        return min(cands, key=lambda k: r[f"full+image_clip_pca{k}"]) if cands else None
    k_id, k_time = pick_k(sid), pick_k(stime)
    img_cfgs = [c for c in ["full+image_zeroshot", f"full+image_clip_pca{k_time}", f"full+both_pca{k_time}"]
                if c in tres["preds"]]
    bd = breakdown_time(tres, boot, img_cfgs)

    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "_quick" if args.quick else ""
    cells.to_csv(OUT / f"id_cells{sfx}.csv", index=False, float_format="%.5f")
    sid.to_csv(OUT / f"summary_id{sfx}.csv", index=False, float_format="%.5f")
    stime.to_csv(OUT / f"summary_time{sfx}.csv", index=False, float_format="%.5f")
    bd.to_csv(OUT / f"breakdown_time_images{sfx}.csv", index=False, float_format="%.5f")
    tp = tres["eval"].copy()
    for c in ["full"] + img_cfgs:
        tp[c] = tres["preds"][c].mean(0)
    tp.to_csv(OUT / f"time_dev_predictions{sfx}.csv", index=False, float_format="%.5f")
    meta = {"configs": configs, "full": FULL, "core": CORE, "forward_order": FORWARD,
            "params": params, "seeds": seeds, "folds": K_FOLDS, "n_jobs": N_JOBS,
            "pca_k_chosen": {"id": k_id, "time": k_time},
            "ci": {"id": f"percentile bootstrap over {len(seeds) * len(folds)} (seed, fold) cells, "
                         f"{N_BOOT_ID} resamples; paired deltas",
                   "time": f"cluster bootstrap over {boot.W.shape[1]} temporal-dev sets, {N_BOOT_TIME} "
                           f"resamples; seed-mean metric; paired deltas"},
            "summary_id": sid.to_dict("records"), "summary_time": stime.to_dict("records"),
            "runtime_s": round(time.time() - t0)}
    json.dump(meta, open(OUT / f"ablations{sfx}.json", "w"), indent=1)

    cols = ["config", "rmse", "d_rmse", "d_rmse_lo", "d_rmse_hi", "within_2x", "d_within_2x"]
    print("ID:\n", sid[cols].round(4).to_string(index=False))
    print("temporal:\n", stime[cols].round(4).to_string(index=False))
    print(f"pca k: id {k_id}, time {k_time}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
