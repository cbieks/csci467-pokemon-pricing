"""Stretch goal: fine-tune CLIP ViT-B/32 on card images to predict the residual
log price after the rarity x era x printing median baseline.

Model: open_clip ViT-B-32 (laion2b_s34b_b79k, same weights as image_features.py),
last --unfreeze transformer blocks + ln_post + proj trainable, head = MLP over
[image embedding || learned printing embedding] -> log_price - baseline.
Rows without an image are left out of training and get the baseline at prediction.

Usage
  python src/finetune_clip.py --split id     # train split_id=train, early-stop on dev, predict dev + test
  python src/finetune_clip.py --split time   # train split_time=train, early-stop on dev, predict dev
  python src/finetune_clip.py --split ood    # train split_ood=train for the epoch count chosen on time dev, predict test

Test rows are only ever predicted: their labels are dropped before they reach
this code's prediction path and no metric is computed on them (decision 11).

Every epoch is checkpointed in results/v2/finetune/ckpt/<run>/ and a rerun
resumes there, because torch has crashed with native access violations on this
machine (see models_mlp.py).
"""

from __future__ import annotations

import os
import sys

# CUDA is the default here (unlike the CPU-first scripts); hide it only on request.
_dev = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cuda"
if not _dev.startswith("cuda"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import BASELINE_KEYS, MedianBaseline, load_printings, oof_baseline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "images"
OUT = ROOT / "results" / "v2" / "finetune"
CKPT = OUT / "ckpt"
CACHE_NPY = CKPT / "images224_u8.npy"
CACHE_IDS = CKPT / "images224_ids.txt"
MODEL, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"
SIZE = 224
BASELINE_MIN_COUNT = 1  # chosen on dev by train_v2.py for both splits (results/v2/metrics_dev.json)
SEED = 0
SPLIT_COL = {"id": "split_id", "time": "split_time", "ood": "split_ood"}
# OpenAI/open_clip normalisation constants for ViT-B-32.
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


# ---------- metrics (same definition as train_v2.metrics; copied because
# importing train_v2 hides CUDA unless --device is on the command line) ----------

def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    return {
        "rmse_log": float(np.sqrt(np.mean(err ** 2))),
        "spearman": float(spearmanr(y, pred).statistic) if len(y) > 2 and np.ptp(pred) > 0 else float("nan"),
        "within_2x": float(np.mean(np.abs(err) <= np.log10(2) + 1e-9)),
        "mean_signed_err": float(np.mean(err)),
        "n": int(len(y)),
    }


def evaluate(frame: pd.DataFrame, pred: np.ndarray) -> dict:
    y = frame["log_price"].to_numpy()
    prim = frame["is_primary_printing"].to_numpy() == 1
    return {"all": metrics(y, pred), "primary": metrics(y[prim], pred[prim])}


# ---------- image cache ----------

def _load_one(path: str) -> np.ndarray:
    # Squash the whole card to 224x224 instead of CLIP's centre crop: the crop
    # would cut off the name bar and the bottom text/number, which carry signal.
    im = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()


def build_cache() -> tuple[np.ndarray, dict]:
    if CACHE_NPY.exists() and CACHE_IDS.exists():
        ids = CACHE_IDS.read_text().split("\n")
        return np.load(CACHE_NPY), {c: i for i, c in enumerate(ids)}
    CKPT.mkdir(parents=True, exist_ok=True)
    paths = sorted(IMAGES.glob("*.webp"))
    t0 = time.time()
    arr = np.zeros((len(paths), 3, SIZE, SIZE), np.uint8)
    ok = np.zeros(len(paths), bool)
    with Pool(12) as pool:
        for i, a in enumerate(pool.imap(_safe_load, [str(p) for p in paths], chunksize=64)):
            if a is not None:
                arr[i], ok[i] = a, True
    ids = [p.stem for p, k in zip(paths, ok) if k]
    arr = arr[ok]
    np.save(CKPT / "images224_u8.part.npy", arr)
    (CKPT / "images224_u8.part.npy").replace(CACHE_NPY)
    CACHE_IDS.write_text("\n".join(ids))
    print(f"cached {len(ids)} images in {time.time() - t0:.0f}s", flush=True)
    return arr, {c: i for i, c in enumerate(ids)}


def _safe_load(path: str):
    try:
        return _load_one(path)
    except OSError:
        return None


# ---------- model ----------

class Regressor(nn.Module):
    def __init__(self, visual: nn.Module, n_printing: int, p_dim: int = 16, hidden: int = 256):
        super().__init__()
        self.visual = visual
        self.p_emb = nn.Embedding(n_printing, p_dim)
        self.ln = nn.LayerNorm(512)
        self.head = nn.Sequential(nn.Linear(512 + p_dim, hidden), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(hidden, 1))

    def forward(self, img: torch.Tensor, printing: torch.Tensor) -> torch.Tensor:
        z = self.ln(self.visual(img).float())
        return self.head(torch.cat([z, self.p_emb(printing)], 1)).squeeze(1)


def build_model(unfreeze: int, n_printing: int, device) -> Regressor:
    import open_clip

    clip, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    visual = clip.visual
    for p in visual.parameters():
        p.requires_grad = False
    blocks = visual.transformer.resblocks
    for b in blocks[len(blocks) - unfreeze:]:
        for p in b.parameters():
            p.requires_grad = True
    for p in visual.ln_post.parameters():
        p.requires_grad = True
    visual.proj.requires_grad = True
    return Regressor(visual, n_printing).to(device)


def trainable_state(model: nn.Module) -> dict:
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}


def to_input(cache: np.ndarray, idx: np.ndarray, device, augment: bool, gen: torch.Generator | None):
    x = torch.from_numpy(cache[idx]).to(device, non_blocking=True)
    x = x.float().div_(255)
    if augment:
        # Random resized crop, area scale 0.9-1, mild aspect jitter, no flips
        # (text matters): one affine grid per sample, done on the GPU.
        n = x.shape[0]
        area = torch.empty(n).uniform_(0.9, 1.0, generator=gen)
        ratio = torch.exp(torch.empty(n).uniform_(np.log(0.95), np.log(1.05), generator=gen))
        sx = torch.sqrt(area * ratio).clamp(max=1.0)
        sy = torch.sqrt(area / ratio).clamp(max=1.0)
        tx = (torch.rand(n, generator=gen) * 2 - 1) * (1 - sx)
        ty = (torch.rand(n, generator=gen) * 2 - 1) * (1 - sy)
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = sx, tx, sy, ty
        grid = F.affine_grid(theta.to(device), list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return (x - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def predict_residual(model, cache, img_idx, p_idx, device, batch=256) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(img_idx), batch):
        x = to_input(cache, img_idx[s:s + batch], device, False, None)
        p = torch.from_numpy(p_idx[s:s + batch]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(x, p).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# ---------- training run ----------

def run(args) -> None:
    device = torch.device(args.device)
    split = args.split
    col = SPLIT_COL[split]
    run_name = f"{split}_u{args.unfreeze}" + (f"_{args.tag}" if args.tag else "")
    rdir = CKPT / run_name
    rdir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    cache, cache_index = build_cache()
    df = load_printings()
    df["has_img_cache"] = df["card_id"].map(lambda c: c in cache_index)
    tr_all = df[df[col] == "train"]
    # Dev for id/time; the ood split has no dev, epochs come from the time run.
    dev = df[df[col] == "dev"] if split != "ood" else None
    # Test rows lose their labels here, before anything else touches them.
    test = df[df[col] == "test"].drop(columns=["log_price"]) if split in ("id", "ood") else None

    baseline = MedianBaseline(BASELINE_KEYS, BASELINE_MIN_COUNT).fit(tr_all)
    # Out-of-fold baseline for training targets, as in train_v2 (in-sample
    # medians would shrink small-group residuals to ~0).
    tr_all = tr_all.assign(base=oof_baseline(tr_all, min_count=BASELINE_MIN_COUNT))
    tr = tr_all[tr_all["has_img_cache"]]
    printings = sorted(tr_all["printing"].unique())
    p_map = {p: i + 1 for i, p in enumerate(printings)}  # 0 = unseen printing

    def arrays(frame):
        return (frame["card_id"].map(cache_index).fillna(-1).astype(int).to_numpy(),
                frame["printing"].map(p_map).fillna(0).astype(int).to_numpy())

    tr_img, tr_p = arrays(tr)
    tr_y = (tr["log_price"] - tr["base"]).to_numpy().astype(np.float32)

    if split == "ood":
        sel = json.loads((OUT / "selection_time.json").read_text())
        n_epochs, args.unfreeze_chosen = sel["best_epoch"], sel["unfreeze"]
        assert args.unfreeze == sel["unfreeze"], "ood must reuse the config chosen on time dev"
    else:
        n_epochs = args.epochs

    torch.manual_seed(SEED)
    model = build_model(args.unfreeze, len(printings) + 1, device)
    bb = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("visual.")]
    hd = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("visual.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr_backbone}, {"params": hd, "lr": args.lr_head}],
                            weight_decay=0.05)
    steps_per_epoch = int(np.ceil(len(tr_img) / args.batch))
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)  # smoke test only
    # Schedule horizon is always --epochs, so the ood run (stopped at the epoch chosen
    # on time dev) follows the same lr trajectory as the time run did up to that epoch.
    total = steps_per_epoch * args.epochs
    warm = min(200, steps_per_epoch // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    state = {"epoch": 0, "history": [], "best_rmse": float("inf"), "best_epoch": 0, "bad": 0}
    last = rdir / "last.pt"
    if last.exists():
        ck = torch.load(last, weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        print(f"[{run_name}] resumed after epoch {state['epoch']}", flush=True)

    if dev is not None:
        dv_base = baseline.predict(dev)
        dv_img, dv_p = arrays(dev)
        dv_has = dv_img >= 0

    def dev_pred() -> np.ndarray:
        pred = dv_base.copy()
        pred[dv_has] += predict_residual(model, cache, dv_img[dv_has], dv_p[dv_has], device)
        return pred

    print(f"[{run_name}] train rows {len(tr_img)}, epochs {n_epochs}, steps/epoch {steps_per_epoch}", flush=True)
    while state["epoch"] < n_epochs and state["bad"] < args.patience:
        ep = state["epoch"]
        if time.time() > args.deadline:
            print(f"[{run_name}] deadline reached before epoch {ep + 1}", flush=True)
            break
        model.train()
        gen = torch.Generator().manual_seed(SEED * 1000 + ep)
        order = torch.randperm(len(tr_img), generator=gen).numpy()
        t0, losses = time.time(), []
        for s in range(steps_per_epoch):
            b = order[s * args.batch:(s + 1) * args.batch]
            x = to_input(cache, tr_img[b], device, True, gen)
            p = torch.from_numpy(tr_p[b]).to(device)
            y = torch.from_numpy(tr_y[b]).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x, p)
            loss = F.mse_loss(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(bb + hd, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        rec = {"epoch": ep + 1, "train_mse": float(np.mean(losses)), "sec": time.time() - t0}
        state["epoch"] = ep + 1
        if dev is not None:
            ev = evaluate(dev, dev_pred())
            rec["dev_rmse"] = ev["all"]["rmse_log"]
            if rec["dev_rmse"] < state["best_rmse"] - 1e-4:
                state.update(best_rmse=rec["dev_rmse"], best_epoch=ep + 1, bad=0)
                torch.save(trainable_state(model), rdir / "best.pt")
            else:
                state["bad"] += 1
        else:
            torch.save(trainable_state(model), rdir / "best.pt")
            state["best_epoch"] = ep + 1
        state["history"].append(rec)
        print(f"[{run_name}] {rec}", flush=True)
        torch.save({"model": trainable_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": state}, rdir / "last.part.pt")
        (rdir / "last.part.pt").replace(last)

    # ---- predictions from the selected checkpoint ----
    model.load_state_dict(torch.load(rdir / "best.pt", weights_only=False), strict=False)
    summary = {"run": run_name, "split": split, "unfreeze": args.unfreeze, "best_epoch": state["best_epoch"],
               "epochs_run": state["epoch"], "history": state["history"], "n_train": int(len(tr_img)),
               "train_sec_total": sum(h["sec"] for h in state["history"]),
               "args": {k: v for k, v in vars(args).items() if k not in ("deadline", "no_write_preds")}}
    if dev is not None:
        pred = dev_pred()
        summary["dev"] = evaluate(dev, pred)
        summary["dev_baseline"] = evaluate(dev, dv_base)
        if not args.no_write_preds:
            write_preds(dev, pred, dv_base, dv_has, OUT / f"preds_{split}_dev.csv")
    if test is not None and not args.no_write_preds:
        te_base = baseline.predict(test)
        te_img, te_p = arrays(test)
        te_has = te_img >= 0
        pred = te_base.copy()
        pred[te_has] += predict_residual(model, cache, te_img[te_has], te_p[te_has], device)
        write_preds(test, pred, te_base, te_has, OUT / f"preds_{split}_test.csv")
    summary["wall_sec"] = time.time() - t_start
    (OUT / f"run_{run_name}.json").write_text(json.dumps(summary, indent=1))
    print(f"[{run_name}] done: best epoch {state['best_epoch']}"
          + (f", dev rmse {summary['dev']['all']['rmse_log']:.4f}" if dev is not None else ""), flush=True)


def write_preds(frame, pred, base, has, path: Path) -> None:
    pd.DataFrame({"printing_id": frame["printing_id"].to_numpy(), "pred_log_price": pred,
                  "baseline": base, "has_image": has.astype(int)}).to_csv(path, index=False)


def select() -> None:
    """Pick the unfreeze depth per split by dev log-RMSE over the grid runs."""
    for split in ("id", "time"):
        runs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"run_{split}_u*.json"))]
        runs = [r for r in runs if not r["args"].get("tag") and "dev" in r]
        if not runs:
            continue
        best = min(runs, key=lambda r: r["dev"]["all"]["rmse_log"])
        sel = {"unfreeze": best["unfreeze"], "best_epoch": best["best_epoch"],
               "dev_rmse": best["dev"]["all"]["rmse_log"],
               "grid": [{"unfreeze": r["unfreeze"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                         "dev_rmse": r["dev"]["all"]["rmse_log"]} for r in runs]}
        (OUT / f"selection_{split}.json").write_text(json.dumps(sel, indent=1))
        print(split, sel, flush=True)


def finalize(t0: float) -> None:
    out, cfg = {}, {"model": MODEL, "pretrained": PRETRAINED, "image_size": SIZE,
                    "preprocess": "squash full card to 224x224 (no centre crop)",
                    "baseline": "rarity_canon x serie x printing median, backoff, min_count 1, fit on split train",
                    "target": "log_price - baseline (OOF baseline on train rows)", "runs": {}}
    for split in ("id", "time", "ood"):
        sel_p = OUT / f"selection_{'time' if split == 'ood' else split}.json"
        if not sel_p.exists():
            continue
        sel = json.loads(sel_p.read_text())
        rp = OUT / f"run_{split}_u{sel['unfreeze']}.json"
        if not rp.exists():
            continue
        r = json.loads(rp.read_text())
        cfg["runs"][split] = {"unfreeze": r["unfreeze"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                              "n_train": r["n_train"], "train_sec": r["train_sec_total"], "args": r["args"],
                              "grid": sel["grid"] if split != "ood" else None}
        if "dev" in r:
            out[split] = {"finetuned_clip": r["dev"], "rarity_x_era_baseline": r["dev_baseline"],
                          "unfreeze": r["unfreeze"], "best_epoch": r["best_epoch"], "grid": sel["grid"]}
    (OUT / "metrics_dev.json").write_text(json.dumps(out, indent=1))
    (OUT / "config.json").write_text(json.dumps(cfg, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["id", "time", "ood"])
    ap.add_argument("--select", action="store_true", help="choose unfreeze depth per split from grid runs")
    ap.add_argument("--finalize", action="store_true", help="write metrics_dev.json and config.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--unfreeze", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-write-preds", action="store_true", help="grid runs: only the run json")
    ap.add_argument("--deadline", type=float, default=float("inf"), help="unix time; stop before a new epoch")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: cap steps per epoch")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cache_only:
        build_cache()
        return
    if args.select:
        select()
        return
    if args.finalize:
        finalize(time.time())
        return
    run(args)


if __name__ == "__main__":
    main()
