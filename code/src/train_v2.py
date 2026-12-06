"""Final-report models on printings.csv (decisions 7, 9, 10, 11).

Methods, each trained on a split's train rows and tuned on its dev rows:
  1 Rarity median            2 Rarity x era median (rarity x series x printing, backoff)
  3 Ridge (tabular)          4 XGBoost, midterm features (+ printing)
  5 XGBoost, full tabular    6 Residual XGBoost (base_margin = method 2)
  7 Residual XGBoost + image (zero-shot + CLIP-PCA)
  8 Fusion MLP: [tabular || frozen CLIP] -> residual from method 2 (3 seeds)

Dev splits: ID (split_id train -> dev) and temporal (split_time train -> dev).
Test rows cannot be touched without --final-test (decision 11); the default run
never loads them into any model or metric.

Outputs in results/v2/: metrics_dev.json, dev_predictions.csv, *_grid.csv,
models/ (best ID model for predict.py), cache/ (finished dev splits and MLP
fits keyed by input hashes, so a rerun after a crash resumes instead of
restarting).

torch never loads in this process: the fusion MLP runs in a child process
(models_mlp.run_job) that checkpoints every fit and is retried on failure.
Full runs died intermittently with native access violations on this Windows
machine; a torch-only stress test crashed too (at 4 and at 1 thread), so the
cause is not the torch/XGBoost OpenMP mix alone, and resuming is the remedy.

  python src/train_v2.py                 # full dev run, ~11 min on 4 CPU threads
  python src/train_v2.py --quick         # smoke test on a subsample
  python src/train_v2.py --device cuda   # only when the NVIDIA GPU is free
"""

from __future__ import annotations

import argparse
import os
import sys

# Hide the NVIDIA GPU before torch/xgboost load, unless CUDA is asked for explicitly.
_requested = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
if not _requested.startswith("cuda"):
    # "-1", not "": on Windows an empty value deletes the variable and CUDA stays visible.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import hashlib
import itertools
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (BASELINE_KEYS, CLIP_NPZ, IMAGE_GROUPS, POPULARITY_CSV, PRINTINGS_CSV,  # noqa: E402
                      TABULAR_GROUPS, FeatureBuilder, MedianBaseline, load_printings, oof_baseline)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v2"
MODELS = OUT / "models"
CACHE = OUT / "cache"
MLP_SCRIPT = Path(__file__).resolve().parent / "models_mlp.py"
MLP_ATTEMPTS = 5
SEED = 0
N_JOBS = 4

METHODS = ["Rarity median", "Rarity x era median", "Ridge", "XGBoost (midterm feats)",
           "XGBoost (full tabular)", "Residual XGBoost", "Residual XGBoost + image", "Fusion MLP"]
DEV_SPLITS = {"id": ("split_id", "train", "dev"), "time": ("split_time", "train", "dev")}
# Final evaluation pairs: which dev split's choices apply to which test set.
TEST_SPLITS = {"id": ("split_id", "train", "test", "id"), "ood": ("split_ood", "train", "test", "time")}

BASELINE_MIN_COUNT = [1, 5, 20]
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000, 10000]
XGB_GRID = [{"max_depth": d, "min_child_weight": m} for d, m in itertools.product([4, 6, 8], [1, 5])]
XGB_FIXED = {"learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8}
PCA_KS = [16, 32, 64]
MLP_GRID = [{"hidden": h, "dropout": d, "weight_decay": 1e-4, "lr": 1e-3}
            for h, d in itertools.product([256, 512], [0.1, 0.3])]
MLP_EXTRA = [{"weight_decay": 1e-2}, {"lr": 3e-4}]  # tried on top of the best grid point
MLP_SEEDS = [0, 1, 2]
# Tabular group sets compared on dev (see run_pair).
TABULAR_OPTIONS = {"all_tabular": TABULAR_GROUPS,
                   "no_set_illustrator": [g for g in TABULAR_GROUPS if g != "set_illustrator"]}
INTERVAL = (0.10, 0.90)  # ~80% prediction interval for predict.py

ALLOW_TEST = False


def select(df: pd.DataFrame, col: str, value: str) -> pd.DataFrame:
    if value == "test" and not ALLOW_TEST:
        raise RuntimeError("test rows requested without --final-test (decision 11)")
    return df[df[col] == value]


# ---------- metrics ----------

def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    return {
        "rmse_log": float(np.sqrt(np.mean(err ** 2))),
        "mae_usd": float(np.mean(np.abs(10 ** pred - 10 ** y))),
        # Constant predictions (a median baseline inside one tier) have no rank order.
        "spearman": float(spearmanr(y, pred).statistic) if len(y) > 2 and np.ptp(pred) > 0 else float("nan"),
        # Inclusive with a float tolerance: median baselines predict exact training
        # prices, so many errors are exactly 2x and a strict '<' would keep or drop
        # them depending on rounding noise in log10.
        "within_2x": float(np.mean(np.abs(err) <= np.log10(2) + 1e-9)),
        "mean_signed_err": float(np.mean(err)),
        "n": int(len(y)),
    }


def evaluate(frame: pd.DataFrame, pred: np.ndarray, min_n: int = 20) -> dict:
    y = frame["log_price"].to_numpy()
    prim = frame["is_primary_printing"].to_numpy() == 1
    out = {"all": metrics(y, pred), "primary": metrics(y[prim], pred[prim])}
    for key, col in [("by_printing", "printing"), ("by_tier", "rarity_tier")]:
        out[key] = {}
        for level, idx in frame.groupby(col).indices.items():
            if len(idx) >= min_n:
                out[key][str(level)] = metrics(y[idx], pred[idx])
    return out


# ---------- model helpers ----------

def fit_ridge(Xtr, ytr, alpha):
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    model = Ridge(alpha=alpha).fit((Xtr - mu) / sd, ytr)
    return lambda X: model.predict((X - mu) / sd)


def fit_xgb(Xtr, ytr, params, device, bm_tr=None, Xdv=None, ydv=None, bm_dv=None):
    """With a dev set: up to 3000 rounds, early stopping on dev, and n_estimators
    is recorded. Without one (final test): n_estimators must be in params."""
    p = {**XGB_FIXED, **params}
    if Xdv is None:
        model = XGBRegressor(tree_method="hist", device=device, n_jobs=N_JOBS, random_state=SEED, **p)
        return model.fit(Xtr, ytr, base_margin=bm_tr), p
    model = XGBRegressor(tree_method="hist", device=device, n_jobs=N_JOBS, random_state=SEED,
                         n_estimators=3000, early_stopping_rounds=100, **p)
    model.fit(Xtr, ytr, base_margin=bm_tr, eval_set=[(Xdv, ydv)],
              base_margin_eval_set=None if bm_dv is None else [bm_dv], verbose=False)
    return model, {**p, "n_estimators": int(model.best_iteration) + 1}


def xgb_predict(model, X, bm=None):
    n = model.get_params()["n_estimators"]
    best = getattr(model, "best_iteration", None)
    rounds = best + 1 if best is not None else n
    return model.predict(X, base_margin=bm, iteration_range=(0, rounds))


def tune_xgb(name, Xtr, ytr, Xdv, ydv, device, bm_tr=None, bm_dv=None):
    rows, best = [], None
    for g in XGB_GRID:
        t0 = time.time()
        model, p = fit_xgb(Xtr, ytr, g, device, bm_tr, Xdv, ydv, bm_dv)
        pred = xgb_predict(model, Xdv, bm_dv)
        rmse = metrics(ydv, pred)["rmse_log"]
        rows.append({**p, "dev_rmse": rmse, "seconds": round(time.time() - t0, 1)})
        print(f"  {name} {g} n={p['n_estimators']} dev={rmse:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if best is None or rmse < best[0]:
            best = (rmse, model, p, pred)
    return pd.DataFrame(rows), best[1], best[2], best[3]


def mlp_inputs(Xtab: pd.DataFrame, frame: pd.DataFrame, clip) -> np.ndarray:
    has = clip.has(frame["card_id"])[:, None].astype(np.float32)
    return np.hstack([Xtab.to_numpy(np.float32), clip.embeddings(frame["card_id"].tolist()), has])


def run_mlp_job(job: dict, arrays: dict) -> dict:
    """Run models_mlp.run_job in a child process, reusing a finished result
    whose inputs, settings and MLP code hash identically."""
    h = hashlib.sha256(json.dumps(job, sort_keys=True).encode())
    h.update(MLP_SCRIPT.read_bytes())
    for k in sorted(arrays):
        h.update(k.encode())
        h.update(np.ascontiguousarray(arrays[k]).tobytes())
    job_dir = CACHE / f"mlp_{job['mode']}_{h.hexdigest()[:16]}"
    if (job_dir / "result.pkl").exists():
        print(f"  mlp: reusing {job_dir.name}", flush=True)
    else:
        job_dir.mkdir(parents=True, exist_ok=True)
        np.savez(job_dir / "inputs.npz", **arrays)
        (job_dir / "job.json").write_text(json.dumps(job, indent=1))
        for attempt in range(1, MLP_ATTEMPTS + 1):
            rc = subprocess.run([sys.executable, str(MLP_SCRIPT), str(job_dir), "--device", job["device"]],
                                env=os.environ.copy()).returncode
            if rc == 0:
                break
            # Native crashes (access violations) were intermittent on this machine;
            # the child resumes from its per-fit checkpoints, so a retry loses at most one fit.
            print(f"  mlp child exited with {rc} (attempt {attempt}/{MLP_ATTEMPTS}); resuming", flush=True)
        else:
            raise RuntimeError(f"MLP stage failed {MLP_ATTEMPTS} times; see {job_dir}")
    with open(job_dir / "result.pkl", "rb") as f:
        result = pickle.load(f)
    result["models_path"] = job_dir / "models.pkl"
    return result


# ---------- one train/eval pair ----------

def run_pair(df, split_col, train_val, eval_val, device, tuned=None, quick=False):
    """Fit all methods on train rows and predict eval rows.

    tuned=None: eval rows are dev; every choice is tuned on them.
    tuned=dict: choices come from a previous dev run (final test mode)."""
    tr, ev = select(df, split_col, train_val), select(df, split_col, eval_val)
    if quick:
        tr = tr.sample(min(4000, len(tr)), random_state=SEED)
    ytr, yev = tr["log_price"].to_numpy(), ev["log_price"].to_numpy()
    tune = tuned is None
    xgb_device = "cuda" if device.startswith("cuda") else "cpu"  # XGBoost has no Intel GPU backend
    chosen = {} if tune else dict(tuned)
    grids, preds, artifacts = {}, {}, {}
    t_start = time.time()

    # 1, 2: medians.
    preds[METHODS[0]] = MedianBaseline([["rarity_canon"]]).fit(tr).predict(ev)
    if tune:
        rows = [{"min_count": mc, "dev_rmse": metrics(yev, MedianBaseline(BASELINE_KEYS, mc).fit(tr)
                                                       .predict(ev))["rmse_log"]} for mc in BASELINE_MIN_COUNT]
        grids["baseline"] = pd.DataFrame(rows)
        chosen["baseline_min_count"] = int(grids["baseline"].loc[grids["baseline"].dev_rmse.idxmin(), "min_count"])
    mc = chosen["baseline_min_count"]
    baseline = MedianBaseline(BASELINE_KEYS, mc).fit(tr)
    base_ev = baseline.predict(ev)
    base_tr = oof_baseline(tr, min_count=mc)
    preds[METHODS[1]] = base_ev
    artifacts["baseline"] = baseline

    def xgb_method(key, Xa, Xb, bm_a=None, bm_b=None):
        if tune:
            grid, model, p, pred = tune_xgb(key, Xa, ytr, Xb, yev, xgb_device, bm_a, bm_b)
            grids[key] = grid
            chosen[key] = p
            return model, pred
        model, _ = fit_xgb(Xa, ytr, chosen[key], xgb_device, bm_a)
        return model, xgb_predict(model, Xb, bm_b)

    # Tabular feature set shared by Ridge, XGBoost and the MLP. Whether the
    # set/illustrator target encodings belong in it is chosen on dev with
    # method 5: a set unseen in training gets only the prior, which the trees
    # read as "average set" (on temporal dev every set is unseen).
    options = TABULAR_OPTIONS if tune else {chosen["tabular_option"]: TABULAR_OPTIONS[chosen["tabular_option"]]}
    best_opt = None
    for opt, groups in options.items():
        fb = FeatureBuilder(groups)
        Xa, Xb = fb.fit_transform(tr), fb.transform(ev)
        print(f"  tabular option {opt}: matrix {Xa.shape}", flush=True)
        model, pred = xgb_method("xgb_full", Xa, Xb)
        rmse = metrics(yev, pred)["rmse_log"]
        if tune:
            grids[f"xgb_full_{opt}"] = grids.pop("xgb_full").assign(tabular_option=opt)
            params = chosen.pop("xgb_full")
        if best_opt is None or rmse < best_opt[0]:
            best_opt = (rmse, opt, fb, Xa, Xb, model, pred, params if tune else chosen["xgb_full"])
    _, opt, fb_tab, Xtr, Xev, m5, preds[METHODS[4]], chosen["xgb_full"] = best_opt
    artifacts["xgb_full"] = (fb_tab, m5)
    if tune:
        chosen["tabular_option"] = opt
        grids["xgb_full"] = pd.concat([grids.pop(f"xgb_full_{o}") for o in options])

    # 3: Ridge.
    if tune:
        rows = [{"alpha": a, "dev_rmse": metrics(yev, fit_ridge(Xtr, ytr, a)(Xev))["rmse_log"]}
                for a in RIDGE_ALPHAS]
        grids["ridge"] = pd.DataFrame(rows)
        chosen["ridge_alpha"] = float(grids["ridge"].loc[grids["ridge"].dev_rmse.idxmin(), "alpha"])
    preds[METHODS[2]] = fit_ridge(Xtr, ytr, chosen["ridge_alpha"])(Xev)

    # 4: midterm-equivalent features.
    fb_mid = FeatureBuilder(["midterm"])
    _, preds[METHODS[3]] = xgb_method("xgb_midterm", fb_mid.fit_transform(tr), fb_mid.transform(ev))
    # 5: full tabular was fitted above while choosing the tabular option.
    # 6: residual from the baseline (base_margin), so trees model the deviation.
    m6, preds[METHODS[5]] = xgb_method("xgb_resid", Xtr, Xev, base_tr, base_ev)
    artifacts["xgb_resid"] = (fb_tab, m6)

    # 7: + image features; PCA size tuned with method 6's tree settings.
    if tune:
        rows, best = [], None
        for k in PCA_KS:
            fb = FeatureBuilder(fb_tab.groups + IMAGE_GROUPS, pca_k=k, clip=fb_tab.clip)
            Xa, Xb = fb.fit_transform(tr), fb.transform(ev)
            params = {kk: v for kk, v in chosen["xgb_resid"].items() if kk in ("max_depth", "min_child_weight")}
            model, p = fit_xgb(Xa, ytr, params, xgb_device, base_tr, Xb, yev, base_ev)
            pred = xgb_predict(model, Xb, base_ev)
            rmse = metrics(yev, pred)["rmse_log"]
            rows.append({"pca_k": k, **p, "dev_rmse": rmse})
            print(f"  xgb_resid_img pca={k} n={p['n_estimators']} dev={rmse:.4f}", flush=True)
            if best is None or rmse < best[0]:
                best = (rmse, k, p, model, pred, fb)
        grids["xgb_resid_img"] = pd.DataFrame(rows)
        _, chosen["pca_k"], chosen["xgb_resid_img"], m7, preds[METHODS[6]], fb_img = best
    else:
        fb_img = FeatureBuilder(fb_tab.groups + IMAGE_GROUPS, pca_k=chosen["pca_k"], clip=fb_tab.clip)
        m7, _ = fit_xgb(fb_img.fit_transform(tr), ytr, chosen["xgb_resid_img"], xgb_device, base_tr)
        preds[METHODS[6]] = xgb_predict(m7, fb_img.transform(ev), base_ev)
    artifacts["xgb_resid_img"] = (fb_img, m7)

    # 8: fusion MLP on the residual, in a child process (see module docstring).
    Mtr, Mev = mlp_inputs(Xtr, tr, fb_tab.clip), mlp_inputs(Xev, ev, fb_tab.clip)
    rtr, rev = ytr - base_tr, yev - base_ev
    job = {"device": device, "threads": N_JOBS, "seeds": MLP_SEEDS,
           "kw": {"device": device, "max_epochs": 15 if quick else 60}}
    arrays = {"Mtr": Mtr, "rtr": rtr, "Mev": Mev}
    if tune:
        job.update(mode="tune", grid=MLP_GRID, extra=MLP_EXTRA)
        arrays["rev"] = rev
    else:
        job.update(mode="fixed", cfg={k: v for k, v in chosen["mlp"].items() if k != "epochs"},
                   epochs=chosen["mlp"]["epochs"])
    mlp = run_mlp_job(job, arrays)
    if tune:
        grids["mlp"] = pd.DataFrame(mlp["rows"])
        chosen["mlp"] = {**mlp["cfg"], "epochs": mlp["epochs"]}
    seed_preds = [base_ev + r for r in mlp["resid_preds"]]
    preds[METHODS[7]] = np.mean(seed_preds, axis=0)
    artifacts["mlp"] = (fb_tab, mlp["models_path"])  # loaded only if the MLP is saved for predict.py
    mlp_seed_rmse = [metrics(yev, p)["rmse_log"] for p in seed_preds]

    print(f"  pair done in {time.time() - t_start:.0f}s", flush=True)
    return {"eval": ev, "preds": preds, "grids": grids, "chosen": chosen, "artifacts": artifacts,
            "mlp_seed_preds": seed_preds, "mlp_seed_rmse": mlp_seed_rmse}


def cached_pair(name: str, args, run) -> dict:
    """Finished dev pairs are cached under a hash of the data and the model
    code, so rerunning after a native crash resumes at the unfinished split."""
    h = hashlib.sha256(json.dumps([name, args.quick, args.device]).encode())
    src = Path(__file__).resolve().parent
    for f in [PRINTINGS_CSV, CLIP_NPZ, POPULARITY_CSV, src / "features.py", src / "train_v2.py", MLP_SCRIPT]:
        h.update(f.read_bytes())
    path = CACHE / f"pair_{name}_{h.hexdigest()[:16]}.pkl"
    if path.exists():
        print(f"  reusing finished pair {path.name}", flush=True)
        with open(path, "rb") as f:
            return pickle.load(f)
    res = run()
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(res, f)
    os.replace(tmp, path)
    return res


# ---------- saving ----------

def save_models(res_id, res_time, best_method):
    """Pickle the best ID-trained method for predict.py, with residual
    quantiles from ID dev (seen sets) and temporal dev (new sets)."""
    MODELS.mkdir(parents=True, exist_ok=True)

    def quantiles(res):
        resid = res["eval"]["log_price"].to_numpy() - res["preds"][best_method]
        return [float(q) for q in np.quantile(resid, INTERVAL)]

    kind = {"XGBoost (full tabular)": "xgb_full", "Residual XGBoost": "xgb_resid", "Residual XGBoost + image": "xgb_resid_img",
            "Fusion MLP": "mlp"}.get(best_method)
    if kind is None:
        print(f"best method {best_method} is not a saved model type; saving Residual XGBoost + image")
        kind, best_method = "xgb_resid_img", "Residual XGBoost + image"
    builder, model = res_id["artifacts"][kind]
    if kind == "mlp":
        # Unpickling imports torch; all XGBoost training is finished by now.
        with open(model, "rb") as f:
            model = pickle.load(f)
    builder.finalize()
    bundle = {"method": best_method, "kind": kind, "builder": builder, "model": model,
              "baseline": res_id["artifacts"]["baseline"],
              "interval": {"levels": list(INTERVAL), "id_dev": quantiles(res_id), "time_dev": quantiles(res_time)}}
    with open(MODELS / "best.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print(f"saved {best_method} -> {MODELS / 'best.pkl'}")


def dev_frame(split, res):
    ev = res["eval"]
    out = ev[["printing_id", "card_id", "name", "printing", "is_primary_printing", "rarity_canon",
              "rarity_tier", "log_price"]].copy()
    out.insert(0, "split", split)
    for m in METHODS:
        out[m] = res["preds"][m]
    return out


def summary_table(results):
    rows = []
    for m in METHODS:
        row = {"method": m}
        for split, res in results.items():
            ev = evaluate(res["eval"], res["preds"][m])
            row[f"{split}_rmse"] = ev["all"]["rmse_log"]
            row[f"{split}_prim_rmse"] = ev["primary"]["rmse_log"]
            row[f"{split}_w2x"] = ev["all"]["within_2x"]
            row[f"{split}_rho"] = ev["all"]["spearman"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------- main ----------

def main():
    global ALLOW_TEST
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", help="torch device: cpu (default), cuda, xpu")
    ap.add_argument("--quick", action="store_true", help="subsample training rows; smoke test only")
    ap.add_argument("--final-test", action="store_true",
                    help="evaluate ONCE on the ID and OOD test sets with choices from metrics_dev.json")
    args = ap.parse_args()
    np.random.seed(SEED)
    df = load_printings()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.final_test:
        ALLOW_TEST = True
        chosen = json.load(open(OUT / "metrics_dev.json"))["chosen"]
        results = {}
        for name, (col, trv, evv, dev_name) in TEST_SPLITS.items():
            print(f"== final test: {name} ==", flush=True)
            results[name] = run_pair(df, col, trv, evv, args.device,
                                     tuned=chosen[dev_name])
        out = {s: {m: evaluate(r["eval"], r["preds"][m]) for m in METHODS} for s, r in results.items()}
        json.dump(out, open(OUT / "metrics_test.json", "w"), indent=2)
        print(summary_table(results).round(3).to_string(index=False))
        return

    results = {}
    for name, (col, trv, evv) in DEV_SPLITS.items():
        print(f"== dev split: {name} ==", flush=True)
        results[name] = cached_pair(name, args, lambda: run_pair(df, col, trv, evv, args.device, quick=args.quick))

    metrics_out = {"chosen": {s: r["chosen"] for s, r in results.items()},
                   "mlp_seed_rmse": {s: r["mlp_seed_rmse"] for s, r in results.items()},
                   "results": {s: {m: evaluate(r["eval"], r["preds"][m]) for m in METHODS}
                               for s, r in results.items()},
                   "quick": args.quick, "device": args.device,
                   "runtime_s": round(time.time() - t0)}
    suffix = "_quick" if args.quick else ""
    json.dump(metrics_out, open(OUT / f"metrics_dev{suffix}.json", "w"), indent=2)
    pd.concat([dev_frame(s, r) for s, r in results.items()]).to_csv(
        OUT / f"dev_predictions{suffix}.csv", index=False, float_format="%.5f")
    if not args.quick:
        for s, r in results.items():
            for g, grid in r["grids"].items():
                grid.to_csv(OUT / f"{g}_grid_{s}.csv", index=False)
    table = summary_table(results)
    table.to_csv(OUT / f"summary_dev{suffix}.csv", index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False))
    for s, r in results.items():
        print(f"MLP {s} seeds rmse {np.mean(r['mlp_seed_rmse']):.4f} +- {np.std(r['mlp_seed_rmse']):.4f}")

    if not args.quick:
        candidates = METHODS[4:]  # model types predict.py can load
        best = min(candidates, key=lambda m: table.set_index("method").loc[m, "id_rmse"])
        save_models(results["id"], results["time"], best)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
