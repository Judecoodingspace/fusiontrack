#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
g=recovery/gradient08
r=$(mktemp -d /tmp/ft08.XXXXXXXX)
echo "$r"
mkdir "$r/public"
df -h /tmp > "$r/space"
git rev-parse HEAD > "$r/head"
sha256sum "$g"/*.py "$g"/*.md "$g"/run.sh > "$r/code.sha256"
step(){
    local key=$1 rc=0
    shift
    (date -u; pwd; printf '%q ' "$@"; echo) > "$r/$key.command"
    "$@" > "$r/$key.out" 2> "$r/$key.err" || rc=$?
    echo "$rc" > "$r/$key.exit"
    date -u >> "$r/$key.command"
    cat "$r/$key.out" "$r/$key.err"
    return "$rc"
}
step history python -Bu "$g/history.py" "$r"
step replay env CUDA_VISIBLE_DEVICES=0 python -Bu "$g/replay.py" "$r"
for key in analyze intervention historical_test;do step "$key" python -Bu "$g/$key.py" "$r";done
step check python -B "$g/check.py" "$r/public"
(cd "$r";find . -type f ! -name SHA256SUMS -print0|sort -z|xargs -0 sha256sum > SHA256SUMS;sha256sum -c --quiet SHA256SUMS)
