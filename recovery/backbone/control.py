"""Diagnose CPU batch sensitivity without altering the acceptance criteria."""
import sys,os
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
import torch
assert torch.cuda.device_count()==1 and 'PPU-ZW810E' in torch.cuda.get_device_name(0)
print('visible',torch.cuda.device_count(),torch.cuda.get_device_name(0),'CPU control')
import tempfile,shutil,json,yaml
torch.manual_seed(733)
torch.set_autocast_enabled('cpu',False)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
f=Path.cwd()/'FusionTrack_code'
r=Path(sys.argv[1])
data=torch.load(r/'raw/cpu.pt',weights_only=True,map_location='cpu')
temp=tempfile.TemporaryDirectory(dir='/tmp')
dest=Path(temp.name)/'control04'
dest.mkdir()
for name in ('position_embedding.py','view_embedding.py','backbone.py'):
    src=(f/'models'/name).read_bytes()
    if not (Path(torch.hub.get_dir())/'checkpoints/resnet50-11ad3fa6.pth').is_file():
        src=src.replace(b'weights=ResNet50_Weights.DEFAULT',b'weights=None')
    (dest/name).write_bytes(src)
def offline(event,args):
    if event=='socket.connect':raise RuntimeError('offline')
sys.addaudithook(offline)
sys.path[:0]=[temp.name,str(f)]
from control04.backbone import build
from utils.nested_tensor import NestedTensor
cfg=yaml.safe_load((f/'configs/train_uav_multiview_reid.yaml').read_text())
model=build(dict(cfg,USE_VIEW_EMBEDDING=False)).eval()
assert model.view_embedding is None
def features(s):
    with torch.no_grad():
        return [x.tensors for x in model(NestedTensor(data['images'][s],data['masks'][s]))[0]]
results=[]
raw={}
for enabled in (True,False):
    with torch.backends.mkldnn.flags(enabled=enabled):
        both=features(slice(None))
        split=[torch.cat(z) for z in zip(features([0]),features([1]))]
        raw[str(enabled)]=(both,split)
        for j,(x,y) in enumerate(zip(both,split)):
            if enabled:
                assert torch.equal(x,data['off2'][j][0])
                assert torch.equal(y,torch.cat([data['s0v0'][j][0],data['s1v1'][j][0]]))
            a,b=x.double(),y.double()
            d=(a-b).abs()
            i=int(d.flatten().argmax())
            row=dict(mkldnn=enabled,level=j,shape=list(x.shape),max_abs=float(d.max()),mean_abs=float(d.mean()),
                max_rel=float((d/b.abs().clamp_min(1e-12)).max()),index=[int(z) for z in torch.unravel_index(torch.tensor(i),d.shape)],
                actual=float(a.flatten()[i]),ref=float(b.flatten()[i]),outside=int((d>1e-5+1e-4*b.abs()).sum()),total=d.numel(),
                nan=int(a.isnan().sum()+b.isnan().sum()),inf=int(a.isinf().sum()+b.isinf().sum()))
            results.append(row)
            print(row)
torch.save(raw,r/'raw/control.pt')
(r/'control.json').write_text(json.dumps(results,indent=2))
