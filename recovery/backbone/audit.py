"""Local Backbone contract checks. No training or full model construction."""
import os,sys,ast,hashlib,tempfile,importlib,difflib,json,traceback
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
import torch
assert torch.cuda.device_count()==1 and 'PPU-ZW810E' in torch.cuda.get_device_name(0)
import torchvision,yaml
from torchvision.models import ResNet50_Weights
mode=sys.argv[1]
device=torch.device('cuda:0' if mode=='ppu' else 'cpu')
torch.manual_seed(733)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
for dev in ['cpu','cuda']:
    torch.set_autocast_enabled(dev,False)
print(sys.executable,sys.version,torch.__version__,torchvision.__version__,torch.version.cuda)
print('visible',torch.cuda.device_count(),torch.cuda.get_device_name(0),'test',device,'seed 733 FP32 eval AMP/TF32 off')
F=Path.cwd()/'FusionTrack_code'
M=Path(os.environ['M'])
R=Path(os.environ['R'])
sys.path.insert(0,str(F))
if mode=='chain':
    import models.fusiontrack
    sys.exit(0)
cfg=yaml.safe_load((F/'configs/train_uav_multiview_reid.yaml').read_text())
assert (cfg['HIDDEN_DIM'],cfg['VIEW_POINT'])==(256,4)
cache=Path(torch.hub.get_dir())/'checkpoints'/Path(ResNet50_Weights.DEFAULT.url).name
cached=cache.is_file()
if cached:
    assert hashlib.sha256(cache.read_bytes()).hexdigest().startswith(cache.stem.split('-')[-1])
print('cache',cache,cached)
tmp=tempfile.TemporaryDirectory(prefix='backbone04-',dir='/tmp')
sys.path.insert(0,tmp.name)
def prepare(folder,name):
    out=Path(tmp.name)/name
    out.mkdir()
    for file in ['backbone.py','position_embedding.py']+(['view_embedding.py'] if folder==F else []):
        raw=(folder/'models'/file).read_bytes()
        new=raw if cached else raw.replace(b'weights=ResNet50_Weights.DEFAULT',b'weights=None')
        if file=='backbone.py' and not cached:assert new!=raw
        (out/file).write_bytes(new)
        if mode=='cpu' and file=='backbone.py':
            (R/(name+'.diff')).write_text(''.join(difflib.unified_diff(raw.decode().splitlines(True),new.decode().splitlines(True),name+'/backbone.py','temporary/'+name+'/backbone.py')))
    return importlib.import_module(name+'.backbone')
# Both import the same real NestedTensor. Validate equivalence before sharing.
def tree(p):return ast.dump(ast.parse(p.read_bytes()))
assert tree(F/'utils/nested_tensor.py')==tree(M/'utils/nested_tensor.py')
from utils.nested_tensor import NestedTensor
ft=prepare(F,'ft04')
up=prepare(M,'up04')
def dump(name,data):
    (R/name).write_text(json.dumps(data,indent=2,ensure_ascii=False))
def source():
    lines=[]
    for root,files in [(M,['models/backbone.py','models/position_embedding.py','utils/nested_tensor.py']),
                       (F,['models/backbone.py','models/fusiontrack.py','models/position_embedding.py','models/view_embedding.py','data/uav_lazy.py','data/utils.py','train_engine_fixed.py','submit_engine.py','utils/nested_tensor.py','configs/train_uav_multiview_reid.yaml','configs/submit_uav_multiview_reid.yaml'])]:
        for file in files:
            b=(root/file).read_bytes()
            lines.append(f'{root.name}/{file} sha256={hashlib.sha256(b).hexdigest()}')
            if file.endswith('.yaml'):
                lines.extend(f'{i} {s}' for i,s in enumerate(b.decode().splitlines(),1) if any(k in s for k in ('VIEW_POINT','USE_VIEW_EMBEDDING','BATCH_SIZE','HIDDEN_DIM','BACKBONE:','NUM_FEATURE_LEVELS')))
                continue
            module=ast.parse(b)
            for n in sorted(ast.walk(module),key=lambda n:getattr(n,'lineno',0)):
                if isinstance(n,ast.FunctionDef) and n.name in ['forward','__init__','build','n_inter_layers','n_inter_channels','build_view_embedding']:
                    lines.append(f'{n.lineno} {n.name}({ast.unparse(n.args)})')
                if isinstance(n,(ast.Call,ast.Name,ast.Assign,ast.ImportFrom)) and hasattr(n,'lineno'):
                    s=ast.unparse(n)
                    if len(s)<380 and any(k in s for k in ('BackboneWithPE','view_id','self.backbone(','checkpoint(self.backbone','build_backbone','self.model(frame','build_model(','build_reid_model(','view_embedding')):
                        lines.append(f'{n.lineno} {s}')
    (R/'interfaces.txt').write_text('\n'.join(lines))
if mode=='cpu':source()
# No HTTP fallback even for a cache race.
def offline(event,args):
    if event=='socket.connect':raise RuntimeError('Network disabled for backbone audit')
sys.addaudithook(offline)
on=ft.build(cfg).eval()
images=torch.randn(2,3,96,128)
masks=torch.zeros(2,96,128,dtype=torch.bool)
masks[0,:,96:]=True
masks[1,64:,:]=True
images.masked_fill_(masks[:,None],0)
types={'negative':[-1],'upper':[4],'float':[0.0,1.0],'length':[0,1,2],'extra':[0,1]}
if mode in types:
    b=1 if mode in ('negative','upper','extra') else 2
    ids=torch.tensor(types[mode])
    print('B',b,'ids',ids,ids.dtype)
    try:
        with torch.no_grad():a,p=on(NestedTensor(images[:b],masks[:b]),ids)
    except (IndexError,RuntimeError):
        traceback.print_exc()
        print('REJECTED')
    else:
        print('ACCEPTED',[(list(i.tensors.shape),list(j.shape)) for i,j in zip(a,p)])
        torch.save((images[:b],masks[:b],ids,[(i.tensors,i.masks,j) for i,j in zip(a,p)]),R/'raw'/(mode+'.pt'))
    sys.exit(0)
base=up.build(cfg).eval()
two_arg=ft.BackboneWithPEVE(base.backbone,base.position_embedding)
assert two_arg.view_embedding is None and two_arg.strides==base.strides
print("two argument wrapper construction PASS")
off=ft.build(dict(cfg,USE_VIEW_EMBEDDING=False)).eval()
for model in (base,off):
    model.load_state_dict({k:v for k,v in on.state_dict().items() if not k.startswith('view_embedding.')},strict=True)
assert off.view_embedding is None
assert set(on.state_dict())-set(base.state_dict())=={'view_embedding.view_embedding.weight'}
def layout(m):
    return [(n,type(a).__name__) for n,a in m.backbone.named_modules()]
assert layout(on)==layout(off)==layout(base)
states={}
for k,m in [('base',base),('off',off),('on',on)]:
    m.to(device)
    assert not m.training and m.strides==[8,16,32] and m.n_inter_layers()==3
    assert m.num_channels==m.n_inter_channels()==[512,1024,2048]
    ps=dict(m.named_parameters())
    states[k]={n:[list(a.shape),str(a.dtype),'parameter' if n in ps else 'buffer',a.requires_grad] for n,a in m.state_dict(keep_vars=True).items()}
    print(k,type(m).__name__,len(ps),len(list(m.buffers())),sum(p.numel() for p in ps.values()),'params')
for k,v in base.state_dict().items():
    for tag,m in [('on',on),('off',off)]:
        assert states['base'][k]==states[tag][k] and torch.equal(m.state_dict()[k],v)
dump(mode+'_state.json',dict(states=states,layout=layout(on)))
E=on.view_embedding.view_embedding.weight
assert tuple(E.shape)==(4,256)
table=E.detach().cpu().clone()
raw={'images':images,'masks':masks,'table':table}
events=[]
def hook(module,args,result):
    events.append(dict(name=label,ids=args[0].tolist(),size=list(args[0].shape),spatial=args[1],out=list(result.shape)))
on.view_embedding.register_forward_hook(hook)
metrics=[]
def compare(name,x,y):
    assert x.shape==y.shape and x.dtype==y.dtype
    a,b=x.double(),y.double()
    d=(a-b).abs()
    i=int(d.flatten().argmax())
    bad=(d!=0) if x.dtype==torch.bool else ~(d<=1e-5+1e-4*b.abs())
    metrics.append(dict(test=name,shape=list(x.shape),device=str(device),dtype=str(x.dtype),max_abs=float(d.max()),mean_abs=float(d.mean()),
        max_rel=float((d/b.abs().clamp_min(1e-12)).max()),index=[int(z) for z in torch.unravel_index(torch.tensor(i),d.shape)],
        ref=float(b.flatten()[i]),actual=float(a.flatten()[i]),outside=int(bad.sum()),total=d.numel(),
        nan=int(a.isnan().sum()+b.isnan().sum()),inf=int(a.isinf().sum()+b.isinf().sum())))
def sync():
    if mode=='ppu':torch.cuda.synchronize()
def call(name,model,rows,ids=None,grad=False):
    global label
    label=name
    nt=NestedTensor(images[rows].to(device),masks[rows].to(device))
    before=len(events)
    with torch.set_grad_enabled(grad):
        feats,pos=model(nt) if ids is None else model(nt,view_ids=torch.tensor(ids,device=device))
        sync()
    print("call",name,"input",list(nt.tensors.shape),"ids",ids,"hooks",len(events)-before)
    calls=events[before:]
    assert len(calls)==(3 if model is on and ids is not None else 0)
    assert all(e['ids']==ids for e in calls)
    assert len(feats)==len(pos)==3
    result=[]
    for j,(f,p) in enumerate(zip(feats,pos)):
        x,y=f.decompose()
        b,c,h,w=len(rows),512*2**j,12//2**j,16//2**j
        assert x.shape==(b,c,h,w) and y.shape==(b,h,w) and p.shape==(b,256,h,w)
        assert x.dtype==p.dtype==torch.float32 and y.dtype==torch.bool
        assert all(a.device==device for a in (x,y,p))
        assert torch.equal(y.cpu(),masks[rows,::8*2**j,::8*2**j])
        result.append(tuple(t.detach().cpu() for t in (x,y,p)))
    raw[name]=result
    return pos if grad else result
def pair(name,a,b):
    for j in range(3):
        for t,x,y in zip(('F','mask','P'),a[j],b[j]):compare(f'{name}/{j}/{t}',x,y)
for b in (1,2):
    rows=list(range(b))
    ref=call('base'+str(b),base,rows)
    for k,m,ids in [('off',off,None),('none',on,None),('off_ids',off,rows)]:
        key=k+str(b)
        pair('equiv/'+key,call(key,m,rows,ids),ref)
single={}
for i in (0,1):
    for v in (0,1):
        single[i,v]=call(f's{i}v{v}',on,[i],[v])
pair('repeat',call('repeat',on,[0],[0]),single[0,0])
for j in range(3):
    a,b=single[0,0][j],single[0,1][j]
    for i in (0,1):
        compare(f'formula/{j}/fixed{i}',a[i],b[i])
        p=single[0,i][j][2]
        compare(f'formula/{j}/id{i}',p-raw['none1'][j][2],table[i][None,:,None,None].expand_as(p))
    compare(f'formula/{j}/delta',a[2]-b[2],(table[0]-table[1])[None,:,None,None].expand_as(a[2]))
for ids in ([0,1],[1,0],[0,0],[0]):
    key='batch'+''.join(map(str,ids))
    out=call(key,on,[0,1],ids)
    for i,v in enumerate(ids if len(ids)==2 else [0,0]):
        pair(key+'/'+str(i),[tuple(t[i:i+1] for t in z) for z in out],single[i,v])
    for j,z in enumerate(out):
        intended=table[ids if len(ids)==2 else [0,0]][:,:,None,None]
        compare(f'mapping/{key}/{j}',z[2]-raw['none2'][j][2],intended.expand_as(z[2]))
        if len(ids)==1:
            compare(f'broadcast/{j}',z[2],raw['batch00'][j][2])
            print('B2 singleton accepted level',j,'max difference vs [0,1]',float((z[2]-raw['batch01'][j][2]).abs().max()))
# Integer multiples of 1/1024 keep all reductions exactly representable in FP32.
grads={}
for key,model,ids in [('g01',on,[0,1]),('g00',on,[0,0]),('missing',on,None),('disabled',off,[0,1])]:
    model.zero_grad(set_to_none=True)
    pos=call(key,model,[0,1],ids,True)
    if model is off or ids is None:
        assert all(not p.requires_grad for p in pos) and E.grad is None
        grads[key]='parameter absent' if model is off else 'None, no grad graph'
        continue
    weights=[((torch.arange(p.numel()).view(p.shape)+3*j)%23+1).float()/1024 for j,p in enumerate(pos)]
    raw[key+'upstream']=weights
    for part,indices in [('0',[0]),('1',[1]),('2',[2]),('all',[0,1,2])]:
        model.zero_grad(set_to_none=True)
        torch.autograd.backward([pos[j] for j in indices],[weights[j].to(device) for j in indices],retain_graph=part!='all')
        sync()
        assert E.grad is not None and E.grad.device==device
        actual=E.grad.cpu().clone()
        ref=torch.zeros_like(table,dtype=torch.float64)
        for i,v in enumerate(ids):
            for j in indices:ref[v]+=weights[j][i].double().sum((1,2))
        ref=ref.float()
        name=key+'/'+part
        compare('grad/'+name,actual,ref)
        raw[name]=(actual,ref)
        grads[name]=dict(norms=actual.norm(dim=1).tolist(),nonzero=actual.count_nonzero(dim=1).tolist(),finite=bool(actual.isfinite().all()))
        assert all(bool(row.count_nonzero())==(i in ids) for i,row in enumerate(actual))
assert torch.equal(E.detach().cpu(),table)
dump(mode+'_metrics.json',metrics)
dump(mode+'_hooks.json',events)
dump(mode+'_grads.json',grads)
torch.save(raw,R/'raw'/(mode+'.pt'))
print('hooks',len(events),'metrics',len(metrics),'grads',grads)
for family in sorted(set(x['test'].split('/')[0] for x in metrics)):
    group=[x for x in metrics if x['test'].split('/')[0]==family]
    print(family,len(group),sum(x['outside'] for x in group),'/',sum(x['total'] for x in group),'max',max(x['max_abs'] for x in group))
if any(x['outside'] or x['inf'] or x['nan'] for x in metrics):sys.exit(2)
