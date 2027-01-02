#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
[[ "$1" == /tmp/* ]]
mkdir "$1"
g=recovery/supervision17
for v in "${@:2}"; do
    python -B "$g/prepare.py" "$1/$v" "$v"
    CUDA_VISIBLE_DEVICES=0 python -B "$g/run17.py" "$1/$v" formal
done
