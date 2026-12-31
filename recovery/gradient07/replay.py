"""CPU reference and single-device replay. Run via run.sh."""
import os,sys,hashlib,json,inspect
from pathlib import Path
mode,target,scope=sys.argv[1:]
ppu=mode=='ppu'
assert mode in ('cpu','ppu') and os.environ['CUDA_VISIBLE_DEVICES']==('0' if ppu else '')
import torch
import numpy as np
from reference import Oracle
out=Path(target)
pub=out/'public'
old=Path('/tmp/ftencoder06.q2vz6dcz')
base=Path('/fusiontrackdata/results')
ext=base/'03_deformable_attention/20261227T025152Z/evidence'
so,=ext.glob('MultiScaleDeformableAttention*.so')
prev=base/'05_backbone_view_checkpoint/20261227T052803Z/final/cpu/inputs.pt'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
assert sha(so)=='cb41957f79428459ec8988a9f3681a1b311bcf9743d15e0b57ba6fad24f850a4'
assert torch._C._GLIBCXX_USE_CXX11_ABI
if ppu:
    assert torch.cuda.device_count()==1 and 'PPU-ZW810E' in torch.cuda.get_device_name(0)
else:assert torch.cuda.device_count()==0
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
for d in ('cpu','cuda'):torch.set_autocast_enabled(d,False)
torch.manual_seed(733)
sys.path[:0]=[str(ext),str(Path('FusionTrack_code/models/ops/functions').resolve())]
from ms_deform_attn_func import MSDeformAttnFunction,ms_deform_attn_core_pytorch,MSDA
assert Path(MSDA.__file__).resolve()==so.resolve()
symbols=[MSDA.ms_deform_attn_forward,MSDA.ms_deform_attn_backward]
assert all(map(inspect.isbuiltin,symbols))
device='cuda' if ppu else 'cpu'
env=dict(version=torch.__version__,git=torch.version.git_version,cuda=torch.version.cuda,
         threads=torch.get_num_threads(),visible=torch.cuda.device_count(),abi=torch._C._GLIBCXX_USE_CXX11_ABI,
         name=torch.cuda.get_device_name(0) if ppu else 'cpu',extension=sha(so),seed=733,step=64)
print(sys.version,torch.__file__,MSDA.__file__,env)
def dump(name,obj):
    (pub/name).write_text(json.dumps(obj,indent=1,allow_nan=False))
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def describe(x):
    if torch.is_tensor(x):return [list(x.shape),str(x.dtype)]
    if isinstance(x,(list,tuple)):return list(map(describe,x))
    if isinstance(x,dict):return {k:describe(v) for k,v in x.items()}
    return type(x).__name__
keys=['value0','loc0','weight0','shape','start']
names=['out']+keys[:3]
def inventory():
    sums={k:h for h,k in (s.split('  ',1) for s in (old/'SHA256SUMS').read_text().splitlines())}
    assert sha(prev)=='30d3d3aa4f308dc0425b1dfad1d4b057c14a46595c7f2a6a6f22a8aaec0b0ed0'
    records={}
    def item(k,p,h=None):
        if not p.is_file():
            records[k]={'exists':False}
            return
        z=records[k]=dict(exists=True,bytes=p.stat().st_size,sha256=sha(p),historic=h)
        z['match']=z['sha256']==h if h else None
        return z
    item('03/extension',so,env['extension'])
    item('05/final/cpu/inputs.pt',prev,'30d3d3aa4f308dc0425b1dfad1d4b057c14a46595c7f2a6a6f22a8aaec0b0ed0')
    files=['ppu/'+s+'.pt' for s in ['pair_A','pair_B','op_A','op_B','sensitive_A','sensitive_B','op_sensitive']]
    for rel in files+['cpu/shared.pt','cpu/inputs.pt','ppu/inputs.pt','ppu.stdout','cpu.stdout','ppu/hashes.json','ppu/initial.json','ppu/sensitive.json']:
        p=old/'full3'/rel
        z=item('local/'+rel,p,sums.get('./full3/'+rel))
        assert z and z['match'],rel
        if rel in files:
            x=load(p)
            if 'raw' in x:
                z.update(role='raw inputs, requires upstream',fields=describe({k:x['raw'][k] for k in keys+['native0']}))
            else:z.update(role='old outputs, upstream and gradient pairs only',fields=describe(x))
    for run in ['full1','full2','full3']:
        for rel in files:
            p=base/'06_backbone_encoder/20261229T041050Z'/run/rel
            z=item('volume/'+run+'/'+rel,p)
            if z:
                z['same_as_local']=z['sha256']==records['local/'+rel]['sha256']
                z['fields_like']=rel if z['same_as_local'] else None
                if not z['same_as_local']:
                    x=load(p)
                    live=load(old/'full3'/rel)
                    if 'raw' in x:
                        z['tensor_match']={k:torch.equal(x['raw'][k],live['raw'][k]) for k in keys}
                    else:
                        z['tensor_match']={k:torch.equal(x[k],live[k]) for k in ('up','native','reference')}
                        for k in keys[:3]:
                            z['tensor_match'][k]=[torch.equal(a,b) for a,b in zip(x[k],live[k])]
                    z['fields']=describe({k:x['raw'][k] for k in keys} if 'raw' in x else x)
    dump('evidence_inventory.json',records)

def original(group):
    r=load(old/'full3/ppu'/('sensitive_B.pt' if group=='sensitive' else 'pair_'+group+'.pt'))['raw']
    op=load(old/f'full3/ppu/op_{group}.pt')
    u=op['up']
    assert torch.equal(u.flatten(),((torch.arange(u.numel())%29)-14).float()/1024)
    a=[r[k] for k in keys]+[u]
    hist=[r['native0'],op['native'],op['reference']]+[v for k in keys[:3] for v in op[k]]
    if not ppu:
        np.savez(out/f'{group}_old.npz',*[x.numpy() for x in hist])
    return [x.numpy() for x in a]

def controls():
    sh=np.array([[4,8],[8,4],[6,12],[3,5]],dtype=np.int64)
    start=np.r_[0,sh.prod(1).cumsum()[:-1]]
    values=[]; points=[]; tags=[]
    for lev,(h,w) in enumerate(sh):
        y,x=np.indices((h,w))
        f=(3+x*x-2*y*y+2*x*y+(-1.)**x*4+(-1.)**y*3)/32
        values.append(f.reshape(-1,1)*(1+np.arange(32)%5)/8)
        for axis,n in enumerate([w,h]):
            def add(v,tag):
                points.append((lev,axis,v)); tags.append(tag)
            for k in [-1,0,1,n-1,n]:
                c=np.float32((k+.5)/n)
                for side in [-1,0,1]:
                    add((k+side/32+.5)/n,'offset'+str(side))
                for d in [-np.inf,np.inf]:
                    add(np.nextafter(c,np.float32(d)),'ulp')
            for z in [-2,1.25,n-1.25,n+1]:add((z+.5)/n,'smooth' if 0<z<n else 'outside')
    N=len(points)
    v=np.concatenate(values)[None,:,None,:].astype('f')
    l=np.full((1,N,1,4,1,2),.375,dtype='f')
    w=np.zeros(l.shape[:-1],dtype='f')
    for i,(lev,axis,c) in enumerate(points):
        l[0,i,0,lev,0,axis]=c
        l[0,i,0,lev,0,1-axis]=1.75/sh[lev,axis]
        w[0,i,0,lev,0]=1
    u=np.tile((np.arange(32)%7+1)/256,(1,N,1)).astype('f')
    u[:,1::2]*=-1
    if not ppu: (out/'tags.json').write_text(json.dumps([(int(z),a,t) for (z,a,_),t in zip(points,tags)]))
    return [v,l,w,sh,start,u]

events={}
def run(label,data):
    v,l,w,sh,st,u=map(torch.from_numpy,data)
    assert torch.equal(st,torch.cat([torch.zeros(1,dtype=torch.long),sh.prod(1).cumsum(0)[:-1]]))
    assert int(sh.prod(1).sum())==v.shape[1] and sh.min()>0 and l.shape[:-1]==w.shape
    assert v.shape[2]==l.shape[2] and l.shape[3]==len(sh) and v.shape[3]==32
    assert all(x.isfinite().all() and x.dtype==torch.float32 for x in (v,l,w,u))
    args=[x.contiguous().to(device).detach().requires_grad_() for x in [v,l,w]]
    events[label]=[]
    def trace(frame,event,arg):
        if event=='c_return' and any(arg is s for s in symbols):events[label].append(arg.__name__)
    if ppu:
        sys.setprofile(trace)
        try:
            y=MSDeformAttnFunction.apply(args[0],sh.cuda(),st.cuda(),*args[1:],64)
            torch.cuda.synchronize()
            sys.setprofile(None)
            def begin(g):sys.setprofile(trace)
            def end(ins,outs):sys.setprofile(None)
            y.register_hook(begin)
            y.grad_fn.register_hook(end)
            y.backward(u.cuda())
            torch.cuda.synchronize()
        finally:sys.setprofile(None)
        assert events[label]==[s.__name__ for s in symbols],events[label]
    else:
        y=ms_deform_attn_core_pytorch(args[0],sh,*args[1:])
        y.backward(u)
    result=[x.detach().cpu().numpy() for x in [y]+[a.grad for a in args]]
    assert all(np.isfinite(x).all() for x in result)
    np.savez(out/f'{label}_{mode}.npz',**dict(zip(names,result)))
    return result[2]

def main():
    if not ppu and scope=='all':inventory()
    inputs={'control':controls()}
    if scope=='all':
        inputs.update({g:original(g) for g in ['A','B','sensitive']})
        print('A/B identical', [np.array_equal(a,b) for a,b in zip(inputs['A'],inputs['B'])])
    for label,data in inputs.items():
        if not ppu:np.savez(out/f'{label}.npz',*data)
        else:
            with np.load(out/f'{label}.npz') as z:
                assert all(np.array_equal(x,z[k]) for x,k in zip(data,z.files))
        if label=='B' and not ppu:
            mini=out/'B.npz'
            dump('minimal.json',dict(filename='B.npz',sha256=sha(mini),bytes=mini.stat().st_size,
              arrays=[dict(name=k,shape=x.shape,dtype=str(x.dtype),bytes=x.nbytes,
                    sha256=hashlib.sha256(x.tobytes()).hexdigest()) for k,x in zip(keys+['up'],data)]))
        run(label,data)
        run(label+'_repeat',data)
    if scope=='all':
        data=inputs['B']
        o=Oracle(data)
        a,b,c=o.predictions()
        bad=abs(b-c)>1e-5+1e-4*abs(c)
        interior=((o.b>0)&(o.b<o.size-1)).all(-1,keepdims=True)
        choices=[int(abs(b-c).argmax()),int(np.flatnonzero(bad&interior)[0]),int(np.flatnonzero(bad&(o.b==-1))[0])]
        if not ppu:
            old_pair=np.load(out/'B_old.npz')
            x,y=old_pair['arr_5'].astype('d'),old_pair['arr_6'].astype('d')
            actual=abs(x-y)>1e-5+1e-4*abs(y)
            assert choices==[int(abs(x-y).argmax()),int(np.flatnonzero(actual&interior)[0]),int(np.flatnonzero(actual&(o.b==-1))[0])]
            dump('choices.json',choices)
        for j,i in enumerate(choices):
            for k,step in enumerate([-1/64,1/64,3/8]):
                new=data.copy()
                new[1]=data[1].copy()
                new[1].flat[i]=(round(o.a.flat[i])+step+.5)/o.size.flat[i]
                assert (new[1]!=data[1]).sum()==1
                run(f'move{j}_{k}',new)
    dump(mode+'_events.json',dict(environment=env,events=events))
if __name__=='__main__':main()
