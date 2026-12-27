#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/../.."
mountpoint -q /fusiontrackdata
export M=${M:-/root/work/MeMOTR}
export R=${1:-/fusiontrackdata/results/04_backbone_view_embedding/$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$R"
mkdir "$R/raw"
echo "$R"
exec > >(tee "$R/suite.log") 2>&1
test "$(git -C "$M" rev-parse HEAD)" = eb7a177b9cbcb89742ec69b2545ab3af2ea31a80
git -C "$M" diff --quiet HEAD -- models/backbone.py models/position_embedding.py utils/nested_tensor.py
rc=0
for mode in cpu negative upper float length extra chain ppu; do
  start=$(date -u +%FT%TZ)
  status=0
  python -Bu recovery/backbone/audit.py "$mode" > "$R/$mode.log" 2>&1 || status=$?
  echo "$start $(date -u +%FT%TZ) $PWD python -Bu recovery/backbone/audit.py $mode exit=$status"
  tail -5 "$R/$mode.log"
  if [[ "$mode" != chain && $status != 0 ]]; then rc=1; fi
done
exit "$rc"
