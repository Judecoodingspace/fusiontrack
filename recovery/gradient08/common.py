"""Shared read-only inputs and metrics. The shell isolates devices before import."""
import sys,os,hashlib,json,csv
from pathlib import Path
gpu=Path(sys.argv[0]).name=='replay.py'
assert os.environ['CUDA_VISIBLE_DEVICES']==('0' if gpu else '')
import torch
import numpy as np
assert torch.cuda.device_count()==int(gpu)
if gpu:assert 'PPU-ZW810E' in torch.cuda.get_device_name(0)
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
for k in ('cpu','cuda'):torch.set_autocast_enabled(k,False)
torch.manual_seed(733)
torch.set_num_threads(2)
root=Path(sys.argv[1])
pub=root/'public'
old=Path('/tmp/ftencoder06.q2vz6dcz/full3')
volume=Path('/fusiontrackdata/results/06_backbone_encoder/20261229T041050Z')
arch=Path('experiments/06')
cases=dict(P='base',R='repeat',F='all',V='valid_src',L='valid_pos',S='pad_src',E='pad_pos')
ext=Path('/fusiontrackdata/results/03_deformable_attention/20261227T025152Z/evidence')
so,=ext.glob('MultiScaleDeformableAttention*.so')
def filehash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
assert filehash(so)=='cb41957f79428459ec8988a9f3681a1b311bcf9743d15e0b57ba6fad24f850a4'
def host(x):return x.detach().cpu().contiguous()
def digest(x):return hashlib.sha256(host(x).numpy().tobytes()).hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def js(p):return json.loads(p.read_text())
def dump(n,obj):
    (pub/n).write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False,default=lambda v:v.tolist()))
def table(n,rows):
    if not rows:return
    with (pub/n).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def get(h):return load(old/f'ppu/base_B_{cases[h]}.pt')
def entry(h):
    p=load(old/'ppu/entry_pair_B.pt')
    c=load(old/'cpu/entry_pair_B.pt')
    for k in ('mask','shape','start','ratio','refs'):assert torch.equal(p[k],c[k]),k
    z={k:p[k].clone() for k in ['mask','shape','start','ratio','refs','src','pos']}
    m=z['mask']
    for k in ('src','pos'):
        if h=='F':z[k]=c[k].clone()
        elif cases[h].endswith('_'+k):
            sel=~m if h in 'VL' else m
            z[k][sel]=c[k][sel]
    return z
def u31(src,m):
    return (((torch.arange(src.numel())%31)-15).float()/1024).reshape(src.shape).masked_fill(m[...,None],0)
def flag(a,b):
    return (a.double()-b.double()).abs()>1e-5+1e-4*b.double().abs()
def stats(a,b):
    x,y=a.double(),b.double()
    assert x.shape==y.shape and x.isfinite().all() and y.isfinite().all()
    delta=x-y;e=delta.abs();bad=e>1e-5+1e-4*y.abs()
    peak=int(e.argmax());n=int(bad.sum())
    def ix(i):return '.'.join(map(str,np.unravel_index(i,x.shape)))
    norm=float(y.norm())
    return dict(n=x.numel(),changed=int((x!=y).sum()),outside=n,fraction=n/x.numel(),
        max=float(e.max()),mean=float(e.mean()),maxrel=float((e/y.abs().clamp_min(1e-12)).max()),
        l2=float(delta.norm()),refnorm=norm,relnorm=float(delta.norm())/norm if norm else None,
        first=ix(int(bad.byte().argmax())) if n else '',peak=ix(peak),
        actual=float(x.flatten()[peak]),ref=float(y.flatten()[peak]))
def layers(g):
    return [torch.cat([g[k].flatten() for k in sorted(g) if k.startswith(f'layers.{j}.')]) for j in range(6)]
def env():
    return dict(torch=str(torch.__version__),python=sys.version.split()[0],cuda=torch.version.cuda,
     devices=torch.cuda.device_count(),device=torch.cuda.get_device_name(0) if gpu else 'cpu',
     threads=torch.get_num_threads(),abi=torch._C._GLIBCXX_USE_CXX11_ABI,extension=filehash(so),seed=733)
