#!/usr/bin/env bash
set -eu
mountpoint -q /fusiontrackdata
run=${1:-/fusiontrackdata/results/05_backbone_view_checkpoint/$(date -u +%Y%m%dT%H%M%SZ)}
mkdir "$run"
echo "$run"
exitcode=0
for mode in ${2:-cpu ppu}; do
    case "$mode" in
        cpu) export CUDA_VISIBLE_DEVICES='' ;;
        ppu) export CUDA_VISIBLE_DEVICES="${PPU_SLOT:-0}" ;;
        *) exit 2 ;;
    esac
    d=$(mktemp -d /tmp/stage05.XXXXXXXX)
    rc=0
    (set -x; pwd; date -u; git rev-parse HEAD; OMP_NUM_THREADS=2 python -Bu recovery/backbone/stage05.py "$mode" "$d") > "$d/log" 2>&1 || rc=$?
    date -u >> "$d/log"
    echo "$rc" > "$d/exit"
    tail -6 "$d/log"
    cp -r "$d" "$run/$mode"
    if ((rc)); then exitcode=$rc; fi
done
exit "$exitcode"
