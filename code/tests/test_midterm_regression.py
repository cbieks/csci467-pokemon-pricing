"""Midterm regression: rebuilding the midterm models from cards.csv with the
saved hyperparameters reproduces results/metrics.json dev numbers.

Baselines and Ridge are deterministic and must match within 1e-3. XGBoost's
row subsampling depends on the thread count (on this machine, with train.py's
exact data read: saved dev log-RMSE 0.3044 from n_jobs=-1 = 22 threads; 0.3070
at n_jobs=1, 0.3002 at n_jobs=4), and the midterm ran with n_jobs=-1. Under the 4-thread CPU
budget the default test therefore uses a tolerance sized to that spread; the
exact 1e-3 check needs all cores and is opt-in (@slow + PKMN_ALL_CORES=1).
"""

import json
import os

import pandas as pd
import pytest
from xgboost import XGBRegressor

from conftest import CODE

TOL = 1e-3
# Thread-count spread of the midterm XGBoost (see module docstring).
XGB_TOL = {"rmse_log": 0.006, "spearman": 0.003, "within_2x": 0.02, "mae_usd_rel": 0.03}


@pytest.fixture(scope="module")
def midterm():
    import train
    saved = json.load(open(CODE / "results" / "metrics.json"))
    # Exactly train.py's read: default NA parsing turns the "None" rarity into
    # "none", which changes one-hot column order and hence XGBoost's colsample.
    df = train.base_features(pd.read_csv(CODE / "data" / "cards.csv", parse_dates=["release_date"]))
    tr, dv = df[df.split_id == "train"], df[df.split_id == "dev"]
    return train, saved, tr, dv


def _close(got: dict, want: dict, tol: dict | None = None):
    tol = tol or {"rmse_log": TOL, "spearman": TOL, "within_2x": TOL, "mae_usd_rel": TOL}
    assert got["n"] == want["n"]
    for k in ("rmse_log", "spearman", "within_2x"):
        assert abs(got[k] - want[k]) < tol[k], (k, got[k], want[k])
    assert abs(got["mae_usd"] - want["mae_usd"]) < tol["mae_usd_rel"] * want["mae_usd"], got["mae_usd"]


def test_midterm_baselines_and_ridge(midterm):
    train, saved, tr, dv = midterm
    want = saved["results"]["dev"]
    y = dv.log_price.to_numpy()
    _close(train.metrics(y, train.MedianBaseline([["rarity"]]).fit(tr).predict(dv)), want["Rarity median"])
    _close(train.metrics(y, train.MedianBaseline([["rarity", "serie"], ["rarity"]]).fit(tr).predict(dv)),
           want[r"Rarity $\times$ era median"])
    Xr_tr, (Xr_dv,) = train.design(tr, [dv], train.CAT_COLS, train.NUM_COLS)
    _close(train.metrics(y, train.fit_ridge(Xr_tr, tr.log_price, saved["best_alpha"])(Xr_dv)), want["Ridge"])


def _midterm_xgb(midterm, n_jobs):
    train, saved, tr, dv = midterm
    Xtr, (Xdv,) = train.design(tr, [dv], train.CAT_COLS + train.XGB_EXTRA_CAT,
                               train.NUM_COLS + train.XGB_EXTRA_NUM, te_cols=("illustrator", "set_id"))
    # train.fit_xgb's settings, with n_jobs made explicit and the CPU forced.
    m = XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=train.SEED, n_jobs=n_jobs,
                     tree_method="hist", device="cpu", **saved["best_xgb"]).fit(Xtr, tr.log_price)
    return train.metrics(dv.log_price.to_numpy(), m.predict(Xdv)), saved["results"]["dev"]["XGBoost"]


def test_midterm_xgboost_4_threads(midterm):
    got, want = _midterm_xgb(midterm, n_jobs=4)
    _close(got, want, XGB_TOL)


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("PKMN_ALL_CORES") != "1",
                    reason="uses every CPU core like the midterm run; set PKMN_ALL_CORES=1")
def test_midterm_xgboost_exact(midterm):
    got, want = _midterm_xgb(midterm, n_jobs=-1)
    _close(got, want)
