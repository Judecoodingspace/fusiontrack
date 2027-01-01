import os,sys,json,hashlib,inspect,random,csv,time,traceback
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
out=Path(sys.argv[1]).resolve()
assert out.is_relative_to('/tmp')
stage=sys.argv[2]
root=Path.cwd()/'FusionTrack_code' if stage=='original' else out/'FusionTrack_code'
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,x):
    (out/(name+'.json')).write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
import torch,torchvision,yaml,numpy as np
assert torch.cuda.device_count()==1 and torch.cuda.is_available() and not torch.distributed.is_initialized()
device='cuda:0'
card=torch.cuda.get_device_name(0)
assert 'PPU-ZW810E' in card and torch._C._GLIBCXX_USE_CXX11_ABI
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
for k in ['cpu','cuda']:torch.set_autocast_enabled(k,False)
def seed():
    random.seed(733)
    torch.manual_seed(733)
    np.random.seed(733)
seed()
torch.set_grad_enabled(False)
def config(k):
    return yaml.safe_load((root/'configs'/(k+'_uav_multiview_reid.yaml')).read_text())
train,submit=config('train'),config('submit')
train.update(AVAILABLE_GPUS='0',DEVICE='cuda',USE_DISTRIBUTED=False,USE_CHECKPOINT=False,RESUME1=None,RESUME2=None,PRETRAINED_MODEL=None)
submit.update(AVAILABLE_GPUS='0',DEVICE='cuda',USE_DISTRIBUTED=False,USE_CHECKPOINT=False)
extdir=Path('/fusiontrackdata/results/03_deformable_attention/20261227T025152Z/evidence')
so,=extdir.glob('MultiScaleDeformableAttention*.so')
binary=sha(so.read_bytes())
assert binary=='cb41957f79428459ec8988a9f3681a1b311bcf9743d15e0b57ba6fad24f850a4'
sys.path[:0]=[str(extdir),str(root)]
import MultiScaleDeformableAttention as native
assert Path(native.__file__).resolve()==so and inspect.isbuiltin(native.ms_deform_attn_forward)
save('environment_'+stage,dict(card=card,count=1,torch=torch.__version__,vision=torchvision.__version__,cuda=torch.version.cuda,python=sys.version.split()[0],abi=True,so=str(so),sha=binary,seed=733))
def fp(x):return sha(x.detach().contiguous().cpu().numpy().tobytes())
def model():
    from models import fusiontrack as ft
    print(ft.__file__)
    assert Path(ft.__file__)==root/'models/fusiontrack.py'
    if stage=='original':return ft.build(train)
    if stage=='enabled':return ft.build(train|{'USE_REID':True},disable_internal_reid=True)
    seed()
    net=ft.build(train,disable_internal_reid=True).eval().to(device)
    assert type(net)==ft.FusionTrack and net.query_reid is None and not net.reid
    assert net.use_dab and net.aux_loss and not net.use_checkpoint
    assert all(not m.training for m in net.modules())
    assert all(p.dtype==torch.float32 and str(p.device)==device for p in net.parameters())
    print('built',type(net),sum(p.numel() for p in net.parameters()))
    return net
if __name__=='__main__':model()
