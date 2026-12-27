export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MAX_JOBS=2 GIT_TERMINAL_PROMPT=0
export F=/root/work/FusionTrack_reproduction M=/root/work/MeMOTR R=/fusiontrackdata/results/03_deformable_attention/20261227T025152Z W=/tmp/ft03_20261227T025152Z
export D=$W/Deformable-DETR O=$F/FusionTrack_code/models/ops T=$F/recovery/attention
cd "$F" || exit 1

