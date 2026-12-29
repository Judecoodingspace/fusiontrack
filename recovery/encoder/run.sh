#!/usr/bin/env bash
set -euo pipefail
mountpoint -q /fusiontrackdata
run=${1:-/fusiontrackdata/results/06_backbone_encoder/$(date -u +%Y%m%dT%H%M%SZ)}
mkdir "$run"
echo "$run"
for mode in cpu ppu; do
    if [[ $mode == cpu ]]; then
        export CUDA_VISIBLE_DEVICES=''
        script=entry
    else
        export CUDA_VISIBLE_DEVICES=0
        script=run06
    fi
    rc=0
    (set -x; pwd; git rev-parse HEAD; date -u; OMP_NUM_THREADS=2 python -Bu "recovery/encoder/$script.py" "$mode" "$run") > "$run/$mode.stdout" 2> "$run/$mode.stderr" || rc=$?
    echo "$rc" > "$run/$mode.exit"
    date -u >> "$run/$mode.stdout"
    tail -3 "$run/$mode.stdout"
    if ((rc)); then cat "$run/$mode.stderr"; exit "$rc"; fi
done
# A zero process exit means execution completed. Read individual comparisons separately.
