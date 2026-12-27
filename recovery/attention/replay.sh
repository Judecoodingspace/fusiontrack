#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
T=$(cd "$(dirname "$0")" && pwd)
cd "$T/../../FusionTrack_code/models/ops"
work=$(mktemp -d /tmp/ft03-replay.XXXXXXXX)
export LIB="$work/lib"
export R="/fusiontrackdata/results/03_deformable_attention/$(date -u +%Y%m%dT%H%M%SZ)-replay"
mkdir "$R"
mkdir "$R/evidence"
echo "$R"
PYTHONPATH="$T" python -Bu -c 'import guard,runpy;runpy.run_path("setup.py",run_name="__main__")' build_ext --build-temp "$work/obj" --build-lib "$LIB" >"$R/build_compatibility.log" 2>&1
sha256sum "$LIB/"*.so | tee "$R/hash.txt"
export SHA=$(cut -d' ' -f1 "$R/hash.txt")
for action in import op layer chain; do
  python -Bu "$T/check.py" "$action" > "$R/$action.log" 2>&1 || { rc=$?; cat "$R/$action.log"; exit "$rc"; }
  cat "$R/$action.log"
done
