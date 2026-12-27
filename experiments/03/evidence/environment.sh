mkdir "$T"
cat > "$T/guard.py" <<'PY'
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
import torch
assert torch.cuda.device_count()==1
print('visible',torch.cuda.device_count(),torch.cuda.get_device_name(0),flush=True)
assert 'PPU-ZW810E' in torch.cuda.get_device_name(0)
PY
which python; python -V; which g++ nvcc; g++ --version; nvcc --version; readlink -f "$(which nvcc)"; ls /usr/local/PPU_SDK; command -v ninja || :
PYTHONPATH="$T" python -u - <<'PY'
from guard import torch
import sys,ctypes,torchvision
import torch.utils.cpp_extension as c
print(sys.executable,torch.__version__,torch.__file__,torchvision.__version__,torch.version.cuda,torch._C._GLIBCXX_USE_CXX11_ABI)
print(torch.cuda.get_device_properties(0),torch.cuda.get_device_capability(),torch.cuda.get_arch_list())
print(c.CUDA_HOME,c.CUDAExtension,c.is_ninja_available(),c.get_compiler_abi_compatibility_and_version('g++'))
try:print(c._get_cuda_arch_flags())
except Exception as e:print(e)
for lib,fn in [('libcuda.so.1','cuDriverGetVersion'),('libcudart.so.12','cudaRuntimeGetVersion')]:
 try:
  x=ctypes.c_int();print(lib,fn,getattr(ctypes.CDLL(lib),fn)(ctypes.byref(x)),x.value)
 except Exception as e:print(e)
print(sorted({l.split()[-1] for l in open('/proc/self/maps') if any(k in l for k in ['libcuda','libppu','libPPU'])}))
PY
