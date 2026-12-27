cat > "$T/replay.sh" <<'END'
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
END
bash -n "$T/replay.sh"
git add recovery/attention/{replay.sh,check.py,guard.py}
git -c user.name="FusionTrack Reproduction" -c user.email="reproduction@localhost" commit -m '03: check fresh native bindings, FP32 reference gradients and real multi-scale attention on one PPU'
git diff --binary HEAD^ HEAD > "$R/patches/03_tests.patch"
git diff --binary 6538d0d HEAD > "$R/patches/full.patch"
git apply --reverse --check "$R/patches/full.patch"
git archive HEAD FusionTrack_code/models/ops recovery/attention recovery/MeMOTR.LICENSE recovery/Deformable-DETR.LICENSE > "$R/evidence/restored.tar"
cp "$T/"* "$R/tests/"
cp "$W/numerical_retry.log" "$R/numerical_comparison.log"
grep -E 'forward|native calls' "$W/numerical_retry.log" > "$R/operator_forward.log"
grep -E 'backward|native calls' "$W/numerical_retry.log" > "$R/operator_backward.log"
cp "$W"/compat/obj/build.ninja "$R/evidence/compat.ninja"
cp "$W"/original/obj/build.ninja "$R/evidence/original.ninja"
{ git status -sb; git rev-parse HEAD; git log -3 --oneline; git diff --stat 6538d0d; } | tee "$R/git_status_after.txt"
git diff --exit-code 6538d0d -- FusionTrack_code/models/{ffn,query_updater}.py
python - <<'PY'
import json,os,hashlib,pathlib
r=pathlib.Path(os.environ['R'])
for case,d in json.loads((r/'numerical_comparison.json').read_text()).items():
 for k,v in d.items():print(case,k,v['max_abs'],v['max_rel'],v['outside'])
f=r/'source_manifest.json'
a=json.loads(f.read_text())
a['final_sha256']={str(p.relative_to(pathlib.Path.cwd())):hashlib.sha256(p.read_bytes()).hexdigest() for p in pathlib.Path(os.environ['O']).rglob('*') if p.is_file()}
print('changed',[k for k,v in a['final_sha256'].items() if v!=a['F']['sha256'][k]])
f.write_text(json.dumps(a,indent=2))
PY
cat "$W/ms_deform_attn_module_test.log" | head -19
grep -n 'native returned' "$W/numerical_retry.log"
strings "$W/target.bin" | grep -oE -- '--mcpu=[a-z0-9]+' | sort -u
