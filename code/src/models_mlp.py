"""Fusion MLP (decision 9, the new method): [standardized tabular || frozen CLIP]
-> residual from the rarity x era baseline.

Callers must hide CUDA (CUDA_VISIBLE_DEVICES='-1'; '' is a no-op on Windows)
before importing this module unless they really want the NVIDIA GPU;
train_v2.py and predict.py do that from their --device flag.

train_v2.py runs the MLP stage as a separate process (`python src/models_mlp.py
JOB_DIR --device cpu`, see run_job). Torch training here died intermittently
with native access violations in backward() (also in a torch-only process,
also at 1 thread), so every fit is checkpointed and the parent retries the
child, which resumes at the first unfinished fit.
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    _dev = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
    if not _dev.startswith("cuda"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # "-1": an empty value is a no-op on Windows

import copy
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def resolve_device(name: str) -> torch.device:
    if name == "xpu":
        # Intel Arc needs an Intel build of PyTorch; the default CUDA build has no xpu backend.
        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            raise SystemExit("--device xpu: this PyTorch build has no Intel GPU support")
    return torch.device(name)


class FusionMLP(nn.Module):
    def __init__(self, n_in: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MLPRegressor:
    """Standardizes inputs with training statistics, trains with AdamW and
    early stopping on a validation set (or for a fixed number of epochs)."""

    def __init__(self, hidden=256, dropout=0.1, weight_decay=1e-4, lr=1e-3, batch_size=512,
                 max_epochs=60, patience=8, seed=0, device="cpu"):
        self.hidden, self.dropout, self.weight_decay, self.lr = hidden, dropout, weight_decay, lr
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.seed, self.device = seed, device

    def _scale(self, X: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(((X - self.mu) / self.sd).astype(np.float32))

    def fit(self, X, y, X_val=None, y_val=None, epochs: int | None = None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = resolve_device(self.device)
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd < 1e-6] = 1.0  # constant columns (e.g. one-hot of a level absent in train)
        Xt, yt = self._scale(X).to(dev), torch.from_numpy(y.astype(np.float32)).to(dev)
        Xv = self._scale(X_val).to(dev) if X_val is not None else None
        self.model = FusionMLP(X.shape[1], self.hidden, self.dropout).to(dev)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        n_epochs = epochs or self.max_epochs
        best, best_state, bad, self.history = np.inf, None, 0, []
        for epoch in range(n_epochs):
            self.model.train()
            perm = torch.from_numpy(rng.permutation(len(Xt))).to(dev)
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                loss = nn.functional.mse_loss(self.model(Xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if Xv is None or epochs is not None:
                continue
            rmse = float(np.sqrt(np.mean((self._predict_t(Xv) - y_val) ** 2)))
            self.history.append(rmse)
            if rmse < best - 1e-4:
                best, best_state, bad, self.best_epoch = rmse, copy.deepcopy(self.model.state_dict()), 0, epoch + 1
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        else:
            self.best_epoch = n_epochs
        self.model.to("cpu")
        return self

    def _predict_t(self, Xt: torch.Tensor) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            return torch.cat([self.model(Xt[i:i + 4096]) for i in range(0, len(Xt), 4096)]).cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.to("cpu")
        return self._predict_t(self._scale(X))


# ---------- subprocess stage for train_v2.py ----------

def _rmse(pred, target):
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def _fit_cached(job_dir: Path, cfg: dict, seed: int, kw: dict, Mtr, rtr, Mev, rev=None, epochs=None):
    """One seeded fit, checkpointed to job_dir/fits/ so a crashed child resumes
    at the next unfinished fit. Each fit seeds itself, so resuming gives the
    same models as an uninterrupted run."""
    tag = json.dumps({"cfg": cfg, "seed": seed, "epochs": epochs}, sort_keys=True)
    path = job_dir / "fits" / f"{hash_str(tag)}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    m = MLPRegressor(**cfg, seed=seed, **kw)
    m = m.fit(Mtr, rtr, epochs=epochs) if epochs is not None else m.fit(Mtr, rtr, Mev, rev)
    out = {"model": m, "pred": m.predict(Mev), "epoch": m.best_epoch, "seconds": round(time.time() - t0, 1)}
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(out, f)
    os.replace(tmp, path)
    return out


def hash_str(s: str) -> int:
    # Python's hash() is salted per process; checkpoints must match across restarts.
    return int(hashlib.sha256(s.encode()).hexdigest()[:15], 16)


def run_job(job_dir: Path) -> None:
    """Tune (grid on dev, then extra settings, then more seeds) or refit with
    fixed settings. Inputs: inputs.npz (Mtr, rtr, Mev[, rev]) and job.json.
    Outputs: result.pkl (numpy/python only, so the parent never unpickles
    torch objects) and models.pkl (fitted MLPRegressors, for predict.py)."""
    job = json.loads((job_dir / "job.json").read_text())
    torch.set_num_threads(job["threads"])
    z = np.load(job_dir / "inputs.npz")
    Mtr, rtr, Mev = z["Mtr"], z["rtr"], z["Mev"]
    kw = job["kw"]
    if job["mode"] == "tune":
        rev = z["rev"]
        rows, best = [], None

        def try_cfg(cfg):
            nonlocal best
            fit = _fit_cached(job_dir, cfg, job["seeds"][0], kw, Mtr, rtr, Mev, rev)
            rmse = _rmse(fit["pred"], rev)  # residual error == total error (same baseline)
            rows.append({**cfg, "epochs": fit["epoch"], "dev_rmse": rmse, "seconds": fit["seconds"]})
            print(f"  mlp {cfg} ep={fit['epoch']} dev={rmse:.4f} ({fit['seconds']:.0f}s)", flush=True)
            if best is None or rmse < best[0]:
                best = (rmse, cfg, fit)

        for cfg in job["grid"]:
            try_cfg(cfg)
        base_cfg = dict(best[1])
        for extra in job["extra"]:
            try_cfg({**base_cfg, **extra})
        _, cfg, f0 = best
        fits = [f0] + [_fit_cached(job_dir, cfg, s, kw, Mtr, rtr, Mev, rev) for s in job["seeds"][1:]]
        result = {"rows": rows, "cfg": cfg, "epochs": [f["epoch"] for f in fits],
                  "resid_preds": [f["pred"] for f in fits]}
    else:
        cfg = job["cfg"]
        fits = [_fit_cached(job_dir, cfg, s, kw, Mtr, rtr, Mev, epochs=ep)
                for s, ep in zip(job["seeds"], job["epochs"])]
        result = {"cfg": cfg, "epochs": list(job["epochs"]), "resid_preds": [f["pred"] for f in fits]}
    with open(job_dir / "models.pkl", "wb") as f:
        pickle.dump([f_["model"] for f_ in fits], f)
    # Written last and renamed into place, so a crash never leaves a result
    # that the parent's cache would mistake for a finished job.
    tmp = job_dir / "result.pkl.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(result, f)
    os.replace(tmp, job_dir / "result.pkl")


if __name__ == "__main__":
    run_job(Path(sys.argv[1]))
