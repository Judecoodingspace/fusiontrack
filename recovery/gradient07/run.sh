#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
scope=${1:-all}
[[ $scope == all || $scope == synthetic ]]
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
d=$(mktemp -d /tmp/ft07.XXXXXXXX)
echo "$d"
mkdir "$d/public"
git rev-parse HEAD > "$d/head"
git status --short > "$d/status"
sha256sum recovery/gradient07/*.{py,md,sh} > "$d/scripts.sha256"
df -h /tmp > "$d/space"
step(){
    local key=$1 rc=0
    shift
    (pwd; date -u; printf '%q ' "$@"; echo) > "$d/$key.command"
    "$@" > "$d/$key.out" 2> "$d/$key.err" || rc=$?
    date -u >> "$d/$key.command"
    echo "$rc" > "$d/$key.exit"
    cat "$d/$key.out" "$d/$key.err"
    return "$rc"
}
step cpu python -Bu recovery/gradient07/replay.py cpu "$d" "$scope"
step ppu env CUDA_VISIBLE_DEVICES=0 python -Bu recovery/gradient07/replay.py ppu "$d" "$scope"
step analyze python -Bu recovery/gradient07/analyze.py "$d" "$scope"
step check python -B recovery/gradient07/check.py "$d/public"
(cd "$d"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS; sha256sum -c --quiet SHA256SUMS)
