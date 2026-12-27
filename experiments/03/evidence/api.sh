cd "$O"
nl -ba modules/ms_deform_attn.py | sed -n '88,130p'
grep -nE 'THC|atomicAdd|gpuAtomic|#include|__global__' src/cuda/ms_deform_im2col_cuda.cuh | head -28
grep -nE 'MSDA|def |class ' functions/ms_deform_attn_func.py
grep -nE 'ms_deform|WITH_CUDA' src/ms_deform_attn.h
grep -nE 'MSDeform|reset_parameters|spatial_shapes|level_start_index' ../deformable_transformer.py
grep -nE 'error:|FAILED|not found' "$W/build_original.log" | head -10 || :
ls /usr/local/lib/python3.10/site-packages/torch/include/{THC/THCAtomics.cuh,ATen/cuda/Atomic.cuh} || :
cat "$D/models/ops/make.sh" | tail -3
diff -u "$D/models/ops/functions/ms_deform_attn_func.py" functions/ms_deform_attn_func.py || :
