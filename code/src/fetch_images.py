"""Download the front image of every card in data/raw/cards/ into data/images/.

Card artwork does not change after printing, so unlike prices the images can be
fetched after the November 2, 2026 price snapshot without breaking it. Files
are cached, so the script is resumable. high.webp (~600x825) is enough for
CLIP's 224px input and for the report's thumbnail grid.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_CARDS = ROOT / "data" / "raw" / "cards"
OUT = ROOT / "data" / "images"
QUALITY = "high.webp"

session = requests.Session()
session.headers["User-Agent"] = "csci467-course-project (USC)"


def fetch(card_id: str, base_url: str) -> str:
    dest = OUT / f"{card_id}.webp"
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    for attempt in range(5):
        try:
            r = session.get(f"{base_url}/{QUALITY}", timeout=30)
            if r.status_code == 404:
                return "missing"
            r.raise_for_status()
            # Write via a temp file so an interrupted run never leaves a truncated image.
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
            return "ok"
        except requests.RequestException:
            if attempt == 4:
                return "error"
            time.sleep(2**attempt)
    return "error"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for f in sorted(RAW_CARDS.glob("*.json")):
        card = json.loads(f.read_text(encoding="utf-8"))
        if card and card.get("image"):
            jobs.append((card["id"], card["image"]))
    print(f"{len(jobs)} cards with an image URL", flush=True)

    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, cid, url) for cid, url in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            status = fut.result()
            counts[status] = counts.get(status, 0) + 1
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)} {counts}", flush=True)
    print("done", counts, flush=True)
    if counts.get("error"):
        sys.exit(1)


if __name__ == "__main__":
    main()
