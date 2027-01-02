#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
g=recovery/backward18
dst=$1/$2$3-$4
mkdir -p "$1"
python -B recovery/supervision17/prepare.py "$dst" D3
CUDA_VISIBLE_DEVICES=0 python -B "$g/run.py" "$dst" live "$2" "$3" "$4"
