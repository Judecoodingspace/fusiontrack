"""CPU registration metadata only. Use a fresh stage 13 prepare.py tree."""
import hashlib, json, os, sys
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import torch, yaml
torch.set_grad_enabled(False)
root=Path(sys.argv[1]).resolve()/'FusionTrack_code'
assert root.is_relative_to('/tmp')
ext=Path('/fusiontrackdata/results/03_deformable_attention/20261227T025152Z/evidence')
binary,=ext.glob('MultiScaleDeformableAttention*.so')
assert hashlib.sha256(binary.read_bytes()).hexdigest()=='cb41957f79428459ec8988a9f3681a1b311bcf9743d15e0b57ba6fad24f850a4'
sys.path[:0]=[str(ext),str(root)]
from models import fusiontrack as ft
assert Path(ft.__file__)==root/'models/fusiontrack.py'
c=yaml.safe_load((root/'configs/train_uav_multiview_reid.yaml').read_text())
c.update(DEVICE='cpu',USE_DISTRIBUTED=False,USE_CHECKPOINT=False,RESUME1=None,RESUME2=None,PRETRAINED_MODEL=None)
torch.manual_seed(733)
net=ft.build(c,disable_internal_reid=True).eval()
assert type(net)==ft.FusionTrack and net.query_reid is None
objs={k:(kind,v) for kind,fn in [('parameter',net.named_parameters),('buffer',net.named_buffers)] for k,v in fn(remove_duplicate=False)}
seen={}
reg={}
old=json.loads(Path('experiments/13/state.json').read_text())
for k,v in net.state_dict().items():
    kind,obj=objs[k]
    assert v.device.type=='cpu' and old[k][:2]==[list(v.shape),str(v.dtype)]
    reg[k]=[kind,seen.setdefault(id(obj),k),v.numel()]
assert reg.keys()==old.keys()
print(sys.version,torch.__version__,torch.__file__,len(reg),len(seen),sum(p.numel() for p in net.parameters()),list(net._modules))
Path(sys.argv[2]).write_text(json.dumps(reg,indent=1)+'\n')
