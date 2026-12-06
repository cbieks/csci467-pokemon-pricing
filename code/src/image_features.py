"""Frozen CLIP ViT-B/32 image features for every card image (decisions 5, 9).

Writes
  data/features/clip_vitb32.npz   card_id (str), emb (N x 512 float16, L2-normalized)
  data/features/clip_zeroshot.csv card_id, one cosine column per prompt, full_art_prob

Usage
  python src/image_features.py               # embed missing images, then score prompts
  python src/image_features.py --zeroshot-only   # re-score prompts from the saved embeddings
  python src/image_features.py --device cuda     # only when the GPU is free

The default device is CPU on purpose: the NVIDIA GPU is in use for other work
while this runs, so CUDA is hidden unless --device cuda is passed explicitly.
"""

import argparse
import os
import sys
import time

# Must happen before torch is imported, otherwise torch may initialise CUDA.
_requested = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
if not _requested.startswith("cuda"):
    # "-1", not "": on Windows an empty value deletes the variable and CUDA stays visible.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "images"
OUT = ROOT / "data" / "features"
EMB_PATH = OUT / "clip_vitb32.npz"
ZS_PATH = OUT / "clip_zeroshot.csv"

# LAION-2B weights rather than OpenAI's: higher zero-shot accuracy for the same
# ViT-B/32 cost (66.6% vs 63.3% ImageNet), and the LAION crawl contains many
# product photos and card scans, which is closer to our domain than OpenAI's data.
MODEL = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

# Column name -> prompt. full_art and standard form the two-way contrast for
# full_art_prob; the rest are kept as standalone similarity features.
# Wordings chosen on the rarity sanity check (see docs/research/clip_features.md).
PROMPTS = {
    "zs_full_art": "a full art Pokemon trading card where the illustration covers the entire card",
    "zs_alt_art": "an alternate art illustration Pokemon card",
    "zs_standard": "a standard Pokemon trading card with a framed picture box and white text area",
    "zs_gold": "a gold secret rare Pokemon card",
    "zs_rainbow": "a rainbow rare Pokemon card",
    "zs_holo": "a holographic shiny Pokemon card",
    "zs_trainer_person": "a trainer card with a person",
}
FULL_ART_PAIR = ("zs_full_art", "zs_standard")
SAVE_EVERY = 2000  # images between checkpoints, so an interrupted run loses little


def load_model(device: str):
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model.eval().to(device)
    tokenizer = open_clip.get_tokenizer(MODEL)
    return model, preprocess, tokenizer


def load_existing() -> tuple[list[str], list[np.ndarray]]:
    if not EMB_PATH.exists():
        return [], []
    z = np.load(EMB_PATH)
    return list(z["card_id"]), [z["emb"]]


def save(ids: list[str], chunks: list[np.ndarray]) -> None:
    emb = np.concatenate(chunks) if chunks else np.zeros((0, 512), np.float16)
    order = np.argsort(np.array(ids))  # sorted by card_id so output is independent of run history
    tmp = EMB_PATH.with_name(EMB_PATH.stem + ".part.npz")
    np.savez(tmp, card_id=np.array(ids)[order], emb=emb[order])
    tmp.replace(EMB_PATH)


def embed(model, preprocess, device: str, batch_size: int) -> None:
    ids, chunks = load_existing()
    done = set(ids)
    todo = sorted(p for p in IMAGES.glob("*.webp") if p.stem not in done)
    print(f"{len(done)} cached, {len(todo)} to embed", flush=True)
    t0 = time.time()
    since_save = 0
    for start in range(0, len(todo), batch_size):
        paths = todo[start : start + batch_size]
        batch, batch_ids = [], []
        for p in paths:
            try:
                batch.append(preprocess(Image.open(p).convert("RGB")))
                batch_ids.append(p.stem)
            except OSError as e:  # a corrupt file should not kill a 15-minute run
                print(f"skip {p.name}: {e}", flush=True)
        if not batch:
            continue
        with torch.no_grad():
            f = model.encode_image(torch.stack(batch).to(device)).float()
            f = f / f.norm(dim=-1, keepdim=True)
        chunks.append(f.cpu().numpy().astype(np.float16))
        ids.extend(batch_ids)
        since_save += len(batch_ids)
        if since_save >= SAVE_EVERY:
            save(ids, chunks)
            chunks = [np.concatenate(chunks)]
            since_save = 0
            rate = (start + len(paths)) / (time.time() - t0)
            print(f"{start + len(paths)}/{len(todo)}  {rate:.1f} img/s", flush=True)
    save(ids, chunks)
    print(f"embedded {len(todo)} images in {time.time() - t0:.0f}s; total {len(ids)}", flush=True)


def zeroshot(model, tokenizer, device: str) -> pd.DataFrame:
    z = np.load(EMB_PATH)
    img = torch.from_numpy(z["emb"].astype(np.float32))
    with torch.no_grad():
        t = model.encode_text(tokenizer(list(PROMPTS.values())).to(device)).float().cpu()
        t = t / t.norm(dim=-1, keepdim=True)
    sims = (img @ t.T).numpy()
    df = pd.DataFrame(sims, columns=list(PROMPTS))
    # Use the model's own learned temperature so the probability is CLIP's
    # calibrated two-way zero-shot classification, not an arbitrary scale.
    scale = float(model.logit_scale.exp())
    a, b = (df[c].to_numpy() for c in FULL_ART_PAIR)
    df["full_art_prob"] = 1.0 / (1.0 + np.exp(-scale * (a - b)))
    df.insert(0, "card_id", z["card_id"])
    df.to_csv(ZS_PATH, index=False, float_format="%.5f")
    print(f"wrote {ZS_PATH} ({len(df)} rows)", flush=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--zeroshot-only", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    model, preprocess, tokenizer = load_model(args.device)
    if not args.zeroshot_only:
        embed(model, preprocess, args.device, args.batch_size)
    zeroshot(model, tokenizer, args.device)


if __name__ == "__main__":
    main()
