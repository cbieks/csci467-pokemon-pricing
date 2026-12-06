#!/usr/bin/env bash
# Fine-tune driver: grid on time + id dev, select, write preds, ood run. Retries resume from checkpoints.
cd C:/Users/camer/Projects/csci467-pokemon/code
PY=.venv/Scripts/python
START=$(date -d "2026-12-05 20:53:04" +%s)
DEADLINE=$((START + 87*60))   # no new epoch after 87 min; leaves time for preds/finalize
OUT=results/v2/finetune
runpy() { for a in 1 2 3; do $PY src/finetune_clip.py "$@" --deadline $DEADLINE && return 0; echo "attempt $a failed: $*"; done; return 1; }
for u in 2 4 6; do runpy --split time --unfreeze $u --no-write-preds; done
for u in 2 4 6; do runpy --split id --unfreeze $u --no-write-preds; done
$PY src/finetune_clip.py --select
UT=$($PY -c "import json;print(json.load(open('$OUT/selection_time.json'))['unfreeze'])")
UI=$($PY -c "import json;print(json.load(open('$OUT/selection_id.json'))['unfreeze'])")
runpy --split time --unfreeze $UT
runpy --split id --unfreeze $UI
runpy --split ood --unfreeze $UT
$PY src/finetune_clip.py --finalize
echo "DRIVER_END $(date)"
