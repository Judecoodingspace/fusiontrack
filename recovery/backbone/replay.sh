#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mountpoint -q /fusiontrackdata
r=/fusiontrackdata/results/04_backbone_view_embedding/$(date -u +%Y%m%dT%H%M%SZ)
rc=0
bash recovery/backbone/run.sh "$r" || rc=$?
python -Bu recovery/backbone/control.py "$r" 2>&1 | tee "$r/control.log"
python -Bu recovery/backbone/verify.py "$r" 2>&1 | tee "$r/verify.log"
exit "$rc"
