"""Round 05. Run from the reproduction root through run05.sh."""
import os, sys, tempfile, subprocess, json, difflib, hashlib, traceback, importlib
from pathlib import Path

mode, dest = sys.argv[1:]
out = Path(dest)
assert 'CUDA_VISIBLE_DEVICES' in os.environ
import torch
import torchvision
import yaml

gpu = mode == 'ppu'
dev = torch.device('cuda:0' if gpu else 'cpu')
if gpu:
    print(torch.cuda.device_count(), torch.cuda.get_device_name(0))
    assert torch.cuda.device_count() == 1 and 'PPU-ZW810E' in torch.cuda.get_device_name(0)
else:
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''

def sync():
    if gpu:
        torch.cuda.synchronize()

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
for backend in ('cpu', 'cuda'):
    torch.set_autocast_enabled(backend, False)
print(sys.executable, sys.version, torch.__version__, torch.__file__, torchvision.__version__,
      torch.version.cuda, torch.get_num_threads(), torch.backends.mkldnn.enabled, dev)
root = Path.cwd()/'FusionTrack_code'
tmp = tempfile.TemporaryDirectory(dir='/tmp')
sys.path[:0] = [tmp.name, str(root)]
old = '78b4cdf61ae900f26e92e19bd4dde27a2468b4cc'
sha = lambda b: hashlib.sha256(b).hexdigest()

def offline(event, args):
    if event == 'socket.connect':
        raise RuntimeError('offline only')

sys.addaudithook(offline)
cache = Path(torch.hub.get_dir())/'checkpoints/resnet50-11ad3fa6.pth'
def load(version):
    d = Path(tmp.name)/version
    d.mkdir()
    for name in ('backbone.py','view_embedding.py','position_embedding.py'):
        src = root/'models'/name
        data = (subprocess.check_output(['git','show',old+':FusionTrack_code/models/'+name])
                if version == 'r04' else src.read_bytes())
        raw = data
        if name == 'backbone.py' and not cache.is_file():
            assert data.count(b'weights=ResNet50_Weights.DEFAULT') == 1
            data = data.replace(b'weights=ResNet50_Weights.DEFAULT', b'weights=None')
            (out/(version+'.diff')).write_text(''.join(difflib.unified_diff(
                raw.decode().splitlines(True), data.decode().splitlines(True), str(src), str(d/name))))
        (d/name).write_bytes(data)
        print(version, src, sha(raw), d/name, sha(data))
    return importlib.import_module(version+'.backbone')

new, prior = load('r05'), load('r04')
from utils.nested_tensor import NestedTensor, tensor_list_to_nested_tensor
from utils.view_ids import train_view_ids, submit_view_ids

def config(name):
    path = root/'configs'/f'{name}_uav_multiview_reid.yaml'
    print(path, sha(path.read_bytes()))
    return yaml.safe_load(path.read_text())

cfg, sub = config('train'), config('submit')
torch.manual_seed(733)
on = new.build(cfg).eval()
images = torch.randn(2,3,96,128)
masks = torch.zeros(2,96,128,dtype=torch.bool)
masks[0,:,96:] = True
masks[1,64:,:] = True
images.masked_fill_(masks[:,None],0)
key = 'view_embedding.view_embedding.weight'
state = on.state_dict()
table = state[key].clone()
assert table.shape == (4,256) and table.unique(dim=0).shape[0] == 4
archive = Path('/fusiontrackdata/results/04_backbone_view_embedding/20261227T032901Z/retry02/raw/cpu.pt')
if archive.is_file():
    orig = torch.load(archive, map_location='cpu', weights_only=True)
    print('04 inputs', archive, sha(archive.read_bytes()))
    for k,x in [('images',images),('masks',masks),('table',table)]:
        print(k,torch.equal(orig[k],x))
        assert torch.equal(orig[k],x)
    images, masks = orig['images'], orig['masks']
else:
    print('reconstructed 04 seed 733')
offcfg = dict(cfg, USE_VIEW_EMBEDDING=False)
off, oldon, oldoff = new.build(offcfg), prior.build(cfg), prior.build(offcfg)
assert set(state)-set(off.state_dict()) == {key}
def digest(x):
    return sha(x.detach().cpu().contiguous().numpy().tobytes())

def hashes(model):
    return {k:[list(x.shape),str(x.dtype),digest(x)] for k,x in model.state_dict().items()}

base = hashes(on)
(out/'state.json').write_text(json.dumps(base))
for model in (oldon,off,oldoff,on):
    full = model.view_embedding is not None
    model.load_state_dict({k:v for k,v in state.items() if full or k != key}, strict=True)
    model.eval().to(dev)
    assert hashes(model) == {k:v for k,v in base.items() if full or k != key}
    assert model.strides == [8,16,32] and model.num_channels == [512,1024,2048]
rng = torch.get_rng_state()
drng = torch.cuda.get_rng_state() if gpu else None
torch.save((state,images,masks,rng,drng,cfg,sub), out/'inputs.pt')
for name,mod in list(sys.modules.items()):
    if name.startswith(('utils.', 'r04.', 'r05.', 'data.utils')) and getattr(mod,'__file__',None):
        print(name,mod.__file__,sha(Path(mod.__file__).read_bytes()))

pool, refs, events, negatives, failures = {}, {}, {}, {}, {}
def keep(name, tensors):
    record = {}
    for k,x in tensors.items():
        if x is None:
            record[k] = None
        else:
            a = x.detach().cpu().contiguous()
            h = str(a.dtype)+str(list(a.shape))+digest(a)
            if h not in pool:
                pool[h] = a.clone()
            record[k] = h
    refs[name] = record

from metrics05 import metrics, compare

def check(name, fn, *args):
    i = len(metrics)
    try:
        fn(*args)
        print(name, 'FAIL' if any(m['outside'] for m in metrics[i:]) else 'PASS',len(metrics)-i)
    except Exception:
        failures[name] = traceback.format_exc()
        print(name,'FAIL',failures[name])

phase = 'forward'
trace = []
def hook(kind):
    def observe(module,args,kwargs):
        ids = kwargs.get('view_ids') if kind == 'backbone' else args[0]
        trace.append(dict(phase=phase,kind=kind,ids=None if ids is None else ids.tolist(),
                          shape=list(args[0].tensors.shape if kind=='backbone' else args[0].shape)))
    return observe

for k,m in [('backbone',on),('VE',on.view_embedding),('lookup',on.view_embedding.view_embedding)]:
    m.register_forward_pre_hook(hook(k),with_kwargs=True)

def check_events(ids,replay):
    expected = None if ids is None else ids.tolist()
    calls = [t for t in trace if t['kind']=='backbone']
    assert [t['phase'] for t in calls] == ['forward'] + ['backward']*int(replay),trace
    assert all(t['ids']==expected for t in trace if t['kind']!='boundary'),trace
    for kind in ('lookup','VE'):
        assert sum(t['phase']=='forward' and t['kind']==kind for t in trace) == (0 if ids is None else 3)

def frame(rows, valid=False, grad=False):
    return NestedTensor(images[rows].clone().to(dev).requires_grad_(grad),
                        (torch.zeros_like(masks[rows]) if valid else masks[rows].clone()).to(dev))

def outputs(result,nt):
    sync()
    feats,pos = result
    B = len(nt.tensors)
    assert len(feats)==len(pos)==3
    tensors = {}
    for j,(f,p,c) in enumerate(zip(feats,pos,[512,1024,2048])):
        s = 8<<j
        assert f.tensors.shape == (B,c,96//s,128//s) and p.shape == (B,256,96//s,128//s)
        assert f.tensors.dtype==p.dtype==torch.float32 and f.masks.dtype==torch.bool
        assert f.tensors.device==p.device==f.masks.device==dev
        assert torch.equal(f.masks,nt.masks[:,::s,::s])
        tensors.update({'f'+str(j):f.tensors,'p'+str(j):p,'m'+str(j):f.masks})
    return tensors

def reset():
    global phase
    phase = 'forward'
    trace.clear()
    torch.set_rng_state(rng)
    if gpu:
        torch.cuda.set_rng_state(drng)
    on.zero_grad(set_to_none=True)

def as_ids(ids):
    return None if ids is None else torch.tensor(ids,device=dev,dtype=torch.long)

def infer(name,nt,ids,model=on,grad=False,cp=False):
    reset()
    with torch.set_grad_enabled(grad):
        if model is on:
            result = new.run_backbone(on,nt,view_ids=ids,use_checkpoint=cp,checkpoint_level=2)
        else:
            result = model(nt) if ids is None else model(nt,view_ids=ids)
        z = outputs(result,nt)
    events[name] = trace.copy()
    if model is on:
        check_events(ids,False)
    keep(name,{**z,'image':nt.tensors,'mask':nt.masks,'ids':ids})
    return {k:v.detach().cpu() for k,v in z.items()}

def match(name,a,b):
    assert a.keys()==b.keys()
    for k in a:
        assert (a[k] is None)==(b[k] is None), k
        if a[k] is not None:
            compare(name+'/'+k,a[k],b[k])

def regression(B):
    nt = frame(list(range(B)))
    for tag,a,b in [('table',on,oldon),('off',off,oldoff)]:
        name = f'T1/{B}/{tag}'
        ref = infer(name+'/04',nt,None,b)
        match(name,infer(name+'/05',nt,None,a),ref)
        if a is off:
            for model,label in [(a,'05'),(b,'04')]:
                match(name+'/ids'+label,infer(name+'/ids'+label,nt,as_ids(list(range(B))),model),ref)

def formula(B):
    nt = frame(list(range(B)),B==1)
    name = f'T3/{B}/'
    ref = infer(name+'A',nt,None)
    for idx,ids in enumerate(([[0],[1],[0],[3]] if B==1 else [[0,1],[1,0],[0,0]])):
        case = name+str(idx)
        z = infer(case,nt,as_ids(ids))
        if idx==0:
            first=z
        if idx==2 and B==1:
            match(case+'/repeat',z,first)
        for k,v in z.items():
            for b,row in enumerate(ids):
                x,y = v[b],ref[k][b]
                if k.startswith('p'):
                    x,y = x-y, table[row,:,None,None].expand_as(x)
                compare(case+f'/{b}/'+k,x,y)
    if B==2:
        inv = infer(name+'swap',frame([1,0]),as_ids([1,0]))
        match(name+'swap',{k:x.flip(0) for k,x in inv.items()},first)

stats = {}
def path(name,ids,B,cp,level,image_grad,grad,reference):
    global phase
    reset()
    nt = frame(list(range(B)),B==1,image_grad)
    rows = as_ids(ids)
    with torch.set_grad_enabled(grad):
        result = new.run_backbone(on,nt,view_ids=rows,use_checkpoint=cp,checkpoint_level=level)
        z = outputs(result,nt)
        upstream = {}
        terms = []
        for k,v in z.items():
            if k[0]=='m':
                continue
            ar = torch.arange(v.numel()).reshape(v.shape)
            g = ((ar+3*int(k[1]))%23+1).float()/1024 if k[0]=='p' else ((ar%17)-8).float()/4096
            upstream[k] = g
            terms.append((v*g.to(dev)).sum())
        z['loss'] = sum(terms)
        assert z['loss'].requires_grad == grad
        if grad:
            phase = 'backward'
            trace.append(dict(kind='boundary',phase='enter'))
            z['loss'].backward()
            sync()
            trace.append(dict(kind='boundary',phase='exit'))
    events[name] = trace.copy()
    z = {k:v.detach().cpu() for k,v in z.items()}
    grads = {'input':nt.tensors.grad,**dict((k,v.grad) for k,v in on.named_parameters())}
    z.update({k:None if v is None else v.detach().cpu() for k,v in grads.items()})
    keep(name,z)
    keep(name+'/inputs',dict(upstream,image=nt.tensors,mask=nt.masks,ids=rows))
    stats[name] = {}
    for k,g in grads.items():
        x = z[k]
        stats[name][k] = None if g is None else dict(norm=float(x.norm()),nonzero=int(x.count_nonzero()),
                                                      finite=bool(x.isfinite().all()))
    check_events(rows,grad and cp and level!=3)
    assert hashes(on)==base
    for k,record in stats[name].items():
        needed = image_grad if k=='input' else on.get_parameter(k).requires_grad
        needed = grad and needed and (k!=key or ids is not None)
        assert (record is not None)==needed, k
        if needed:
            assert record['finite'] and record['nonzero'],k
    if ids is not None and grad:
        expected = torch.zeros_like(table,dtype=torch.float64)
        for b,row in enumerate(ids):
            for j in range(3):
                expected[row] += upstream['p'+str(j)][b].double().sum((1,2))
        compare(name+'/oracle',z[key],expected.float())
        assert [i for i,v in enumerate(z[key]) if v.count_nonzero()]==sorted(set(ids))
    if not cp:
        reference.update(z)
    match(name,z,reference)

def diagnostic(tag,ids,enabled):
    name = 'T5/'+tag
    with torch.backends.mkldnn.flags(enabled=enabled):
        both = infer(name+'/batch',frame([0,1]),as_ids(ids))
        parts = [infer(name+'/'+str(i),frame([i]),None if ids is None else as_ids([ids[i]])) for i in range(2)]
        match(name,both,{k:torch.cat([p[k] for p in parts]) for k in both})

def reject(label,fn,reason,exc=ValueError):
    trace.clear()
    try:
        fn()
    except Exception as error:
        negatives[label] = dict(error=type(error).__name__,message=str(error),stack=traceback.format_exc(),
                                lookups=sum(t['kind']=='lookup' for t in trace))
        assert type(error)==exc and reason in str(error) and not negatives[label]['lookups']
        return
    raise AssertionError('accepted '+label)

def invalid():
    cases = [('singleton',2,[0]),('extra',1,[0,1]),('scalar',1,0),('column',2,[[0],[1]]),
             ('float',2,[0.,1.]),('bool',2,[True,False])]
    if not gpu:
        cases.extend([('negative',1,[-1]),('index4',1,[4])])
    for tag,B,values in cases:
        ids = torch.tensor(values,device=dev)
        reason = 'torch.long' if ids.dtype!=torch.long else ('shape' if ids.shape!=(B,) else '[0, 4)')
        check(tag,reject,tag,lambda:on(frame(list(range(B))),ids),reason,
              TypeError if ids.dtype!=torch.long else ValueError)
        if tag in negatives:
            negatives[tag].update(B=B,values=values,dtype=str(ids.dtype))
    other = torch.empty(1,dtype=torch.long,device='cpu' if gpu else 'meta')
    check('device',reject,'device',lambda:on(frame([0]),other),'device must')

tc,sc = [dict(c,FORWARD_VIEW_IDS=True) for c in (cfg,sub)]
def collate():
    from data.utils import collate_fn_multiview_multiclip
    print(collate_fn_multiview_multiclip.__code__.co_filename,sha((root/'data/utils.py').read_bytes()))
    samples = []
    for b,(h,w) in enumerate([(96,96),(64,128)]):
        clip = {}
        for row,c in enumerate(['c001','c002']):
            marks = [100*b+10*row+t+1 for t in range(2)]
            clip[c] = dict(imgs=torch.stack([torch.full((3,h,w),float(i)) for i in marks]),
                           infos=[dict(view_name=c,view_id=row,marker=i) for i in marks])
        samples.append(dict(clips=[clip]))
    grouped = collate_fn_multiview_multiclip(samples)['clips'][0]
    for row,c in enumerate(['c001','c002']):
        batch = grouped[c]
        for t in range(2):
            nt = tensor_list_to_nested_tensor([fs[t] for fs in batch['imgs']]).to(dev)
            for b in range(2):
                assert nt.tensors[b,0,0,0].item()==batch['infos'][b][t]['marker']==100*b+10*row+t+1
            for group,conf in [('A',cfg),('B',tc)]:
                for grad in (True,False):
                    with torch.set_grad_enabled(grad):
                        ids = train_view_ids(conf,on,nt,batch,c,t)
                        assert ids is None if group=='A' else ids.tolist()==[row,row]
                        for cp in [False,True]:
                            infer(f'T2/train/{group}/{c}/{t}/{grad}/{cp}',nt,ids,grad=grad,cp=cp)
    import copy
    for label,edit,reason in [
        ('missing-frame',lambda seq:seq.pop(),'misaligned'),('missing-id',lambda seq:seq[1].pop('view_id'),'expected view_id'),
        ('id-conflict',lambda seq:seq[1].update(view_id=0),'expected view_id'),
        ('group',lambda seq:seq[1].update(view_name='c001',view_id=0),'expected view_name')]:
        bad = copy.deepcopy(batch)
        edit(bad['infos'][1])
        check(label,reject,label,lambda:train_view_ids(tc,on,nt,bad,c,1),reason)
    check('no-table',reject,'no-table',lambda:train_view_ids(tc,off,nt,batch,c,1),'requires a view')

def submit():
    nt = frame([0])
    for idx,order in enumerate([['c001','c002'],['c002','c001'],['c002'],[None]]):
        for c in order:
            paths = [f'S10P1/{c}/00000001.jpg']
            assert submit_view_ids(sub,cfg,on,nt,c,paths) is None
            infer(f'T2/submitA/{idx}/{c}',nt,None)
            if c:
                ids = submit_view_ids(sc,tc,on,nt,c,paths)
                assert ids.tolist()==[{'c001':0,'c002':1}[c]]
                infer(f'T2/submit/{idx}/{c}',nt,ids)
    for label,train,camera,reason in [('single',tc,None,'metadata'),('mismatch',cfg,'c001','conflict'),
                                      ('fifth',tc,'c005','outside'),('wrong-path',tc,'c002','does not match')]:
        check(label,reject,label,lambda:submit_view_ids(sc,train,on,nt,camera,['c001/1.jpg']),reason)

for B in [1,2]:
    check(f'T1/{B}',regression,B)
check('invalid',invalid)
check('collate',collate)
check('submit',submit)
for B in [1,2]:
    check(f'T3/{B}',formula,B)
for group,ids,B in [('A',None,2),('B',[0,1],2),('repeat',[0,0],2),('A',None,1),('B',[0],1)]:
    for tag,ig,g in [('main',True,True)]+([('param',False,True),('nograd',False,False)] if B==2 and group!='repeat' else []):
        reference = {}
        for cp,level,label in [(False,2,'plain'),(True,2,'checkpoint'),(True,3,'level3')]:
            name = f'T4/{group}/{B}/{tag}/{label}'
            check(name,path,name,ids,B,cp,level,ig,g,reference)
for group,ids in [('A',None),('B',[0,1])]:
    for flag in [torch.backends.mkldnn.enabled]+([] if gpu else [False]):
        check('T5/'+group+str(flag),diagnostic,group+str(flag),ids,flag)
for name,obj in dict(metrics=metrics,events=events,failures=failures,negative=negatives,grads=stats,refs=refs).items():
    (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False))
torch.save(pool,out/'pool.pt')
print('outside',[(x['name'],x['outside']) for x in metrics if x['outside']])
sys.exit(int(bool(failures) or any(x['outside'] for x in metrics)))

