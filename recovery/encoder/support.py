"""Round 06 runtime guards, source fragments and comparison records."""
import os, sys, ast, hashlib, difflib, json, inspect, tempfile, importlib, copy, traceback
from pathlib import Path
mode, folder = sys.argv[1:]
gpu = mode=='ppu'
assert mode in ('cpu','ppu') and os.environ['CUDA_VISIBLE_DEVICES']==('0' if gpu else '')
import torch
from torch import nn
from torch.nn import functional as F
import torchvision, numpy as np, yaml

dev = torch.device('cuda:0' if gpu else 'cpu')
if gpu:
    assert torch.cuda.device_count()==1
    print('visible',torch.cuda.device_count(),torch.cuda.get_device_name(0))
    assert 'PPU-ZW810E' in torch.cuda.get_device_name(0)
assert torch._C._GLIBCXX_USE_CXX11_ABI
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
for kind in ['cpu','cuda']:
    torch.set_autocast_enabled(kind,False)
torch.manual_seed(733)
print(sys.executable,sys.version,torch.__file__,torch.__version__,torchvision.__version__,torch.version.cuda,
      'threads',torch.get_num_threads(),'ABI',torch._C._GLIBCXX_USE_CXX11_ABI,
      'mkldnn',torch.backends.mkldnn.enabled,'AMP/TF32 off',dev)

root=Path.cwd()/'FusionTrack_code'
out=Path(folder)/mode
out.mkdir()
sha=lambda x:hashlib.sha256(x).hexdigest()
extdir=Path('/fusiontrackdata/results/03_deformable_attention/20261227T025152Z/evidence')
so,=extdir.glob('MultiScaleDeformableAttention*.so')
assert sha(so.read_bytes())=='cb41957f79428459ec8988a9f3681a1b311bcf9743d15e0b57ba6fad24f850a4'
sys.path[:0]=[str(extdir),str(root)]
import MultiScaleDeformableAttention as native
assert Path(native.__file__).resolve()==so.resolve()
print(so,sha(so.read_bytes()))
symbols=(native.ms_deform_attn_forward,native.ms_deform_attn_backward)
assert all(map(inspect.isbuiltin,symbols))
from utils.nested_tensor import NestedTensor
from models import deformable_transformer as dt
from models.ops.functions.ms_deform_attn_func import MSDeformAttnFunction, ms_deform_attn_core_pytorch, MSDA
assert MSDA is native

def sync():
    if gpu:torch.cuda.synchronize()

def save(name,data):
    torch.save(data,out/(name+'.pt'))

def dump(name,x):
    (out/name).write_text(json.dumps(x,indent=1,ensure_ascii=False))

def read(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def host(t):
    return t.detach().cpu().contiguous()

def digest(t):
    return sha(host(t).numpy().tobytes())

def hashes(mod):
    return {k:digest(v) for k,v in mod.state_dict().items()}

def offline(event,args):
    if event=='socket.connect':raise RuntimeError('offline')
sys.addaudithook(offline)
temp=tempfile.TemporaryDirectory(dir='/tmp')
d=Path(temp.name)/'isolated06'
d.mkdir()
sys.path.insert(0,temp.name)
for file in ['backbone.py','position_embedding.py','view_embedding.py']:
    src=root/'models'/file
    before=src.read_bytes()
    data=before
    if file=='backbone.py' and not (Path(torch.hub.get_dir())/'checkpoints/resnet50-11ad3fa6.pth').exists():
        assert before.count(b'weights=ResNet50_Weights.DEFAULT')==1
        data=before.replace(b'weights=ResNet50_Weights.DEFAULT',b'weights=None')
        (out/'offline.diff').write_text(''.join(difflib.unified_diff(before.decode().splitlines(True),
            data.decode().splitlines(True),str(src),str(d/file))))
    (d/file).write_bytes(data)
    print(src,sha(before),d/file,sha(data))
from isolated06 import backbone as bb
for name,m in sorted(sys.modules.items()):
    if name.startswith(('models.','utils.nested_tensor','isolated06.')) and getattr(m,'__file__',None):
        print(name,m.__file__,sha(Path(m.__file__).read_bytes()))

class Explicit(ast.NodeTransformer):
    def visit_Attribute(self,node):
        if isinstance(node.value,ast.Name) and node.value.id=='self':
            return ast.copy_location(ast.Name(id=node.attr,ctx=node.ctx),node)
        return self.generic_visit(node)

def fragment(file,method,ranges,names):
    path=root/'models'/(file+'.py')
    src=path.read_text()
    tree=ast.parse(src)
    fn,=[f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name==method]
    nodes=[n for n in fn.body if any(a<=n.lineno and n.end_lineno<=b for a,b in ranges)]
    assert [(min(n.lineno for n in nodes if a<=n.lineno<=b),max(n.end_lineno for n in nodes
            if a<=n.lineno<=b)) for a,b in ranges]==ranges
    raw=ast.Module(body=nodes,type_ignores=[])
    mapped=Explicit().visit(copy.deepcopy(raw))
    original=ast.unparse(raw)
    new=ast.unparse(mapped)
    assert original.replace('self.','')==new
    assert ast.dump(ast.parse(new))==ast.dump(mapped)
    print(file,method,ranges,sha(path.read_bytes()),sha(ast.dump(raw).encode()),sha(ast.dump(mapped).encode()))
    (out/(file+method+'.txt')).write_text(original+'\n--- explicit ---\n'+new+'\n')
    code=compile(mapped,str(path),'exec')
    def call(**kwargs):
        scope=dict(torch=torch,nn=nn,F=F,NestedTensor=NestedTensor,**kwargs)
        exec(code,scope)
        return tuple(scope[k] for k in names.split())
    return call

make_proj=fragment('fusiontrack','__init__',[(64,79),(85,87)],'feature_projs')
project=fragment('fusiontrack','forward',[(103,124)],'features srcs masks pos')
flatten=fragment('deformable_transformer','forward',[(186,210)],
                 'src_flatten spatial_shapes level_start_index valid_ratios lvl_pos_embed_flatten mask_flatten')
encode=fragment('deformable_transformer','forward',[(213,222)],'memory')
old=Path('/fusiontrackdata/results/05_backbone_view_checkpoint/20261227T052803Z/final/cpu/inputs.pt')
assert sha(old.read_bytes())=='30d3d3aa4f308dc0425b1dfad1d4b057c14a46595c7f2a6a6f22a8aaec0b0ed0'
state,images,masks,_,_,cfg,_=read(old)
assert cfg==yaml.safe_load((root/'configs/train_uav_multiview_reid.yaml').read_text())
assert not cfg['USE_CHECKPOINT'] and not cfg['VISUALIZE']
print({k:cfg[k] for k in ('USE_CHECKPOINT','NUM_FEATURE_LEVELS','NUM_HEADS','NUM_ENC_POINTS',
    'NUM_ENC_LAYERS','HIDDEN_DIM','FFN_DIM','ACTIVATION','DROPOUT','VIEW_POINT')})
back=bb.build(cfg)
back.load_state_dict(state,strict=True)
torch.manual_seed(733)
projs,=make_proj(backbone=back,n_feature_levels=4,hidden_dim=256)
tr=dt.build(cfg)
assert not tr.encoder.use_checkpoint and len(tr.encoder.layers)==6
for l in tr.encoder.layers:
    a=l.self_attn
    assert (a.n_levels,a.d_model,a.n_heads,a.n_points)==(4,256,8,4)
modules=nn.ModuleDict(dict(back=back,proj=projs,tr=tr))
if gpu:
    shared=read(out.parent/'cpu/shared.pt')
    projs.load_state_dict(shared['proj'],strict=True)
    tr.load_state_dict(shared['tr'],strict=True)
else:
    save('shared',dict(proj=projs.state_dict(),tr=tr.state_dict()))
modules.eval().to(dev)
initial=hashes(modules)
dump('hashes.json',initial)
if gpu:assert initial==json.loads((out.parent/'cpu/hashes.json').read_text())
assert all(initial['back.'+k]==digest(t) for k,t in state.items())
E=back.view_embedding.view_embedding.weight
assert E.shape==(4,256)
generator=torch.Generator().manual_seed(733)
wide=torch.cat((images,torch.randn(2,3,96,32,generator=generator)),3)
wide_mask=torch.zeros(2,96,160,dtype=torch.bool)
wide_mask[0,:,128:]=True
wide_mask[1,64:]=True
wide[0,:,:,96:128]=torch.randn(3,96,32,generator=generator)
wide.masked_fill_(wide_mask[:,None],0)
inputs={'single':(images[:1],torch.zeros_like(masks[:1])),'pair':(images,masks),'wide':(wide,wide_mask)}
rng=torch.get_rng_state()
drng=torch.cuda.get_rng_state() if gpu else None
save('inputs',dict(inputs=inputs,rng=rng,drng=drng))
def reset():
    modules.zero_grad(set_to_none=True)
    torch.set_rng_state(rng)
    if gpu:torch.cuda.set_rng_state(drng)

def upstream(t,n=31):
    return (((torch.arange(t.numel())%n)-n//2).float()/1024).reshape(t.shape).to(t.device)

metrics=[]
def compare(name,a,b,exact=False):
    assert a.shape==b.shape and a.dtype==b.dtype,(name,a.shape,b.shape,a.dtype,b.dtype)
    x,y=host(a).numpy().astype('float64'),host(b).numpy().astype('float64')
    r=dict(name=name,shape=list(a.shape),dtype=str(a.dtype),n=int(x.size))
    if not x.size:
        metrics.append(dict(**r,status='EMPTY'))
        return True
    assert np.isfinite(x).all() and np.isfinite(y).all(),name
    delta=np.abs(x-y)
    discrete=exact or not a.is_floating_point()
    tol=np.zeros_like(y) if discrete else 1e-5+1e-4*np.abs(y)
    bad=delta>tol
    count=int(bad.sum())
    def where(i):
        return [list(map(int,np.unravel_index(i,x.shape))) if x.shape else [],
                float(x.flat[i]),float(y.flat[i]),float(tol.flat[i])]
    metrics.append(dict(**r,outside=count,changed=int(np.count_nonzero(delta)),max_abs=float(delta.max()),
        mean_abs=float(delta.mean()),max_rel=float((delta/np.maximum(np.abs(y),1e-12)).max()),
        first=where(bad.argmax()) if count else None,peak=where(delta.argmax()),
        worst_bad=where(np.where(bad,delta,-1).argmax()) if count else None,
        status='FAIL' if count else 'PASS'))
    return count==0

def stat(t):
    if t is None:return None
    v=host(t)
    assert torch.isfinite(v).all()
    return dict(shape=list(v.shape),norm=float(v.double().norm()),nz=int(v.count_nonzero()),finite=True)

def regions(name,a,b,m):
    a,b,m=map(host,(a,b,m))
    assert m.ndim in (2,3) and a.shape[:m.ndim]==m.shape and b.shape==a.shape
    for i in range(len(m)):
        for tag,select in [('valid',~m[i]),('pad',m[i])]:
            compare(f'{name}/{i}/{tag}',a[i][select],b[i][select])

def checkstate():
    sync()
    assert hashes(modules)==initial
