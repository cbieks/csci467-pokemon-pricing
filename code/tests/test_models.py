"""Determinism and overfit-small-batch sanity for XGBoost and the fusion MLP."""

import numpy as np
import pytest

import features as F
import train_v2
from models_mlp import MLPRegressor


@pytest.fixture(scope="module")
def tab(small_id):
    tr, dv = small_id
    tr = tr.sample(600, random_state=0)
    fb = F.FeatureBuilder(train_v2.TABULAR_OPTIONS["no_set_illustrator"])
    Xtr, Xdv = fb.fit_transform(tr), fb.transform(dv)
    Mtr, Mdv = train_v2.mlp_inputs(Xtr, tr, fb.clip), train_v2.mlp_inputs(Xdv, dv, fb.clip)
    return Xtr, tr["log_price"].to_numpy(), Xdv, dv["log_price"].to_numpy(), Mtr, Mdv


XGB_PARAMS = {"max_depth": 4, "min_child_weight": 1, "n_estimators": 60}


def test_xgb_deterministic(tab):
    Xtr, ytr, Xdv, ydv, *_ = tab
    preds = []
    for _ in range(2):
        m, _ = train_v2.fit_xgb(Xtr, ytr, XGB_PARAMS, "cpu")
        preds.append(train_v2.xgb_predict(m, Xdv))
    np.testing.assert_array_equal(preds[0], preds[1])


def test_xgb_early_stopping_deterministic(tab):
    Xtr, ytr, Xdv, ydv, *_ = tab
    out = [train_v2.fit_xgb(Xtr, ytr, {"max_depth": 4, "min_child_weight": 1}, "cpu",
                            Xdv=Xdv, ydv=ydv) for _ in range(2)]
    assert out[0][1] == out[1][1]  # same chosen n_estimators
    np.testing.assert_array_equal(train_v2.xgb_predict(out[0][0], Xdv), train_v2.xgb_predict(out[1][0], Xdv))


def test_mlp_deterministic(tab):
    _, ytr, _, ydv, Mtr, Mdv = tab
    kw = {"hidden": 64, "dropout": 0.1, "batch_size": 128, "device": "cpu"}
    p = [MLPRegressor(seed=0, **kw).fit(Mtr, ytr, epochs=5).predict(Mdv) for _ in range(2)]
    np.testing.assert_array_equal(p[0], p[1])
    # With early stopping on a validation set, too (the path train_v2 uses).
    a = MLPRegressor(seed=0, max_epochs=6, patience=2, **kw).fit(Mtr, ytr, Mdv, ydv)
    b = MLPRegressor(seed=0, max_epochs=6, patience=2, **kw).fit(Mtr, ytr, Mdv, ydv)
    assert a.best_epoch == b.best_epoch
    np.testing.assert_array_equal(a.predict(Mdv), b.predict(Mdv))
    # A different seed must actually change the model (else the seed is ignored).
    c = MLPRegressor(seed=1, **kw).fit(Mtr, ytr, epochs=5).predict(Mdv)
    assert not np.array_equal(p[0], c)


def test_mlp_device_flag():
    from models_mlp import resolve_device
    assert str(resolve_device("cpu")) == "cpu"
    import torch
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        with pytest.raises(SystemExit):
            resolve_device("xpu")


def test_cuda_hidden():
    import torch
    assert not torch.cuda.is_available(), "CUDA visible during tests; the suite must stay on CPU"


def test_xgb_overfits_small_batch(tab):
    Xtr, ytr, *_ = tab
    X, y = Xtr.iloc[:64], ytr[:64]
    m = train_v2.XGBRegressor(tree_method="hist", device="cpu", n_jobs=4, random_state=0,
                              n_estimators=500, learning_rate=0.3, max_depth=6,
                              min_child_weight=0, reg_lambda=0).fit(X, y)
    rmse = np.sqrt(np.mean((m.predict(X) - y) ** 2))
    assert rmse < 0.02, rmse


def test_xgb_train_fit_through_project_settings(tab):
    """Same check through fit_xgb (project defaults incl. subsampling): train
    error should fall far below the label spread."""
    Xtr, ytr, *_ = tab
    X, y = Xtr.iloc[:64], ytr[:64]
    m, _ = train_v2.fit_xgb(X, y, {"max_depth": 6, "min_child_weight": 0, "n_estimators": 1000}, "cpu")
    rmse = np.sqrt(np.mean((train_v2.xgb_predict(m, X) - y) ** 2))
    assert rmse < 0.1 * y.std(), (rmse, y.std())


def test_mlp_overfits_small_batch(tab):
    *_, Mtr, _ = tab
    ytr = tab[1]
    X, y = Mtr[:64], ytr[:64]
    m = MLPRegressor(hidden=256, dropout=0.0, weight_decay=0.0, lr=1e-3, batch_size=64,
                     seed=0, device="cpu").fit(X, y, epochs=300)
    rmse = np.sqrt(np.mean((m.predict(X) - y) ** 2))
    assert rmse < 0.05, rmse


def test_train_v2_keeps_torch_out_of_process():
    """train_v2 must not import torch: its OpenMP runtime next to XGBoost's
    crashed full runs on Windows. The MLP runs in a child process instead."""
    import subprocess
    import sys
    code = "import sys; sys.path.insert(0, 'src'); import train_v2; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=str(train_v2.ROOT))
    assert out.stdout.strip().endswith("False"), out.stdout


def test_mlp_child_process_matches_in_process(tab, tmp_path, monkeypatch):
    """The child-process MLP stage gives the same predictions as fitting here,
    and a second call reuses the cached result instead of retraining."""
    _, ytr, _, ydv, Mtr, Mdv = tab
    monkeypatch.setattr(train_v2, "CACHE", tmp_path)
    cfg = {"hidden": 64, "dropout": 0.1, "weight_decay": 1e-4, "lr": 1e-3}
    job = {"device": "cpu", "threads": 4, "seeds": [0, 1], "kw": {"device": "cpu", "max_epochs": 60},
           "mode": "fixed", "cfg": cfg, "epochs": [3, 3]}
    res = train_v2.run_mlp_job(job, {"Mtr": Mtr, "rtr": ytr, "Mev": Mdv})
    local = MLPRegressor(**cfg, seed=0, max_epochs=60, device="cpu").fit(Mtr, ytr, epochs=3).predict(Mdv)
    np.testing.assert_allclose(res["resid_preds"][0], local, rtol=0, atol=1e-6)
    assert res["models_path"].exists()
    mtime = (res["models_path"].parent / "result.pkl").stat().st_mtime_ns
    again = train_v2.run_mlp_job(job, {"Mtr": Mtr, "rtr": ytr, "Mev": Mdv})
    assert (again["models_path"].parent / "result.pkl").stat().st_mtime_ns == mtime
    np.testing.assert_array_equal(again["resid_preds"][1], res["resid_preds"][1])
