"""只许可本机新目录。先 CPU，再单卡。"""
import os, sys, json, csv, ast, hashlib, random, traceback, copy, inspect, textwrap
from pathlib import Path
from importlib.metadata import version
from collections import defaultdict
dev, dest = sys.argv[1:3]
assert dev in ('cpu','ppu')
gpu = dev=='ppu'
assert os.environ.get("CUDA_VISIBLE_DEVICES")==("0" if gpu else "")
out=Path(dest).resolve()
assert out.is_relative_to('/tmp')
out.mkdir()
private=out/'raw'
private.mkdir()
root=Path(__file__).resolve().parents[2]/'FusionTrack_code'
sys.path.insert(0,str(root))
import numpy as np, yaml, torch
D='cuda:0' if gpu else 'cpu'
count=torch.cuda.device_count()
assert count==int(gpu) and torch.cuda.is_available()==gpu
name=torch.cuda.get_device_name(0) if gpu else 'CPU'
assert not gpu or 'ZW810E' in name
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(2)
print(dev,name,count,torch.__version__,flush=True)
import models.reid_model_reversible_mlp as source
from models.memory_bank import MemoryBank
from models.utils import get_model
from utils.utils import distributed_rank
from torch.nn import functional as fn

def seed(i):
    random.seed(i)
    np.random.seed(i)
    torch.manual_seed(i)

def sync():
    if gpu:
        torch.cuda.synchronize()

def save(key,obj):
    (out/(key+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False)+'\n')

def digest(b):
    return hashlib.sha256(b).hexdigest()

def block(x):
    return x.detach().cpu().contiguous()

def fp(x):
    return digest(block(x).numpy().tobytes())

def state(m):
    return digest(''.join(k+fp(v) for k,v in m.state_dict().items()).encode())

def read(mode):
    f=root/'configs'/(mode+'_uav_multiview_reid.yaml')
    c=yaml.safe_load(f.read_bytes())
    assert c==yaml.load(f.read_bytes(),Loader=yaml.FullLoader)
    return c
train,submit=read('train'),read('submit')
path=Path(source.__file__).resolve()
assert path==root/'models/reid_model_reversible_mlp.py'
engine=root/'train_engine_fixed.py'
lines=engine.read_text().splitlines()
tree=ast.parse(engine.read_bytes())
slices={}
def frag(a,b):
    code=textwrap.dedent('\n'.join(lines[a-1:b]))
    slices[str(a)+'-'+str(b)]=digest(ast.dump(ast.parse(code)).encode())
    return compile('\n'*(a-1)+code,str(engine),'exec')
for n in tree.body:
    if isinstance(n,ast.FunctionDef) and n.name in ['extract_multiframe_queries_from_memorybank','get_param_groups_reid']:
        exec(frag(n.lineno,n.end_lineno))
data=defaultdict(list)
def row(table,**kw):
    data[table].append(kw)
def fail(tag):
    txt=traceback.format_exc().replace(str(root),'FusionTrack_code').replace(str(Path(__file__).parent),'recovery/reid11')
    with (out/'failures.txt').open('a') as f:print(tag,txt,file=f)
    return txt.strip().splitlines()[-1]
def safe(label,task):
    try:task()
    except Exception:
        print('unexpected',label,fail(label))
        row('unexpected',case=label)
def make(c,i=733):
    seed(i)
    m=source.build_reversible_reid(dict(c,AVAILABLE_GPUS=None,DEVICE=D))
    assert type(m) is source.ReversibleDualLayerReID
    assert all(p.device==torch.device(D) and p.dtype==torch.float32 for p in m.parameters())
    return m
def compare(x,y):
    x,y=block(x).double().flatten(),block(y).double().flatten()
    assert x.shape==y.shape
    err=(x-y).abs()
    norm=y.norm().item()
    l2=err.norm().item()
    both=norm*x.norm().item()
    return dict(equal=torch.equal(x,y),bad=int(((err>1e-5+1e-4*y.abs())|~torch.isfinite(x+y)).sum()),
                maximum=float(err.max()),l2=l2,relative=l2/norm if norm else None,cosine=float(x@y)/both if both else None)
def desc(x):
    if x is None:return dict(kind='None',nz=None,norm=None,finite=None)
    a=block(x).double()
    return dict(kind='signal' if a.count_nonzero() else 'zero',nz=int(a.count_nonzero()),norm=float(a.norm()),finite=bool(torch.isfinite(a).all()))
def vec(x):
    return 'x'.join(map(str,x.shape)) or 'scalar'
def mask(x):
    return '/'.join(''.join(map(str,r)) for r in block(x).int().tolist())
def probe(x):
    a=torch.arange(x.numel(),device='cpu').reshape(x.shape)
    return (x*((a%37-18).float()/128).to(D)).sum()
def capture(m,x,log):
    def watch(frame,event,arg):
        if event=='return':
            for k in 'queries query_mask query_features per_frame_reid_features sum_reid_features num_valid reid_features reconstructed_queries reconstructed_reid'.split():
                if k in frame.f_locals:
                    log[frame.f_code.co_name+'.'+k]=block(frame.f_locals[k]).clone()
        return watch
    def dispatch(frame,event,arg):
        if frame.f_code in (type(m).forward.__code__, type(m).forward_transform.__code__):
            return watch
    before=sys.gettrace()
    sys.settrace(dispatch)
    try:return m(x,None)
    finally:sys.settrace(before)

from structures.track_instances import TrackInstances
def metrics(a,b):
    return dict(total=b.numel(),finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),**compare(a,b))
def audit(case,item,x,y):
    row('math',case=case,item=item,**metrics(x,y))

changes={'R0':{},'R1':{'USE_REVERSIBILITY_LOSS':False},
         'R3':{'REID_QUERY_WINDOW_SIZE':2},'R6':{'REID_QUERY_WINDOW_SIZE':5,'MAX_QUERY_SEQ_LEN':6},
         'R7':{'MAX_QUERY_SEQ_LEN':7},'Rc':{'USE_MULTIFRAME_REID':False}}
cfg={k:train|v for k,v in changes.items()}
init=frag(453,464)
assemble=frag(1001,1016)
push=frag(1193,1197)
lookup=frag(964,977)
record=frag(1038,1047)
subfile=root/'submit_engine.py'
sub_lines=subfile.read_text().splitlines()
def subfrag(j):
    code=sub_lines[j-1].strip()
    slices['submit_'+str(j)]=digest(ast.dump(ast.parse(code)).encode())
    return compile(code,str(subfile),'exec')
subin=subfrag(207)
subunit=subfrag(224)
def bank_new(s):
    seed(s)
    env=dict(config=train)
    exec(init,globals(),env)
    return env['memory_bank']
def window(bank,mode,now,cam='c001',tid=5):
    env=dict(config=cfg[mode],memory_bank=bank,tid=tid,view=cam,query_feat=now)
    exec(assemble,globals(),env)
    return env['query_input']
def stack(z):
    return torch.stack([v.reshape(256) for v in z])
def track(ids,q,o):
    t=TrackInstances(hidden_dim=256,use_dab=True)
    t.ids=torch.tensor(ids,dtype=torch.long,device=D)
    t.query_embed=q
    t.output_embed=o
    t.ref_pts=torch.zeros(len(ids),4,device=D)
    assert len(t)==len(ids)
    return t
def mapping(t):
    env=dict(config=train,enable_reid_training=True,previous_tracks=[t],new_tracks=[])
    exec(lookup,globals(),env)
    return env['id_to_feature_map']

def identity(tag,m,z,training=True,local=True,details=False):
    seed(S)
    m.train(training)
    m.zero_grad(set_to_none=True)
    if isinstance(z,list):
        leaf=stack(z).detach().clone().requires_grad_() if local else None
        if local:z=list(leaf.unbind())
        expected=stack(z)[None]
    else:
        leaf=z.detach().clone().requires_grad_()
        z=expected=leaf
    if not local:z[-1].retain_grad()
    log={}
    losses=[None,None]
    y=None
    error=''
    try:
        result=capture(m,z,log)
        sync()
        y=result[0] if training else result
        if training:losses=[float(v.detach()) for v in result[1:]]
    except RuntimeError as e:
        if 'shape' not in str(e) or '768' not in str(e):raise
        error=fail(tag)
    def f(k):return log['forward.'+k]
    def g(k):return log['forward_transform.'+k]
    raw=f('queries')
    n,t,c=raw.shape
    bit=f('query_mask')
    keep=g('query_mask')
    a=g('per_frame_reid_features')
    pool=g('reid_features')
    k=min(m.max_seq_len,t)
    assert torch.equal(raw,block(expected)) and torch.equal(bit,raw.double().abs().sum(2)>1e-6)
    assert torch.equal(keep,bit[:,:k]) and torch.equal(g('query_features'),raw[:,:k])
    ref=(a.double()*keep[:,:,None]).sum(1)/keep.sum(1,keepdim=True).clamp(min=1)
    audit(tag,'mean',pool,ref)
    if y is not None and training and m.use_reversibility_loss:
        den=256*int(bit.sum())
        err=((f('reconstructed_queries').double()-raw)**2*bit[:,:,None]).sum()
        e2=(f('reconstructed_reid').double()-pool).square().sum(-1)
        r1=err/max(den,1)*m.reversibility_weight1
        r2=e2.sum()/(n*256)*m.reversibility_weight2
        for j,r in enumerate([r1,r2]):audit(tag,'loss'+str(j+1),torch.tensor(losses[j]),r)
        row('reconstruction',case=tag,n=n,valid=int(bit.sum()),sum1=float(err),den1=den,ref1=float(r1),
            per_target2=str(e2.tolist()),den2=n*256,ref2=float(r2),actual1=losses[0],actual2=losses[1])
    grad=None
    if y is not None:
        probe(y).backward(retain_graph=details and training)
        sync()
        grad=leaf.grad if local else z[-1].grad
        if grad is not None:grad=block(grad).clone()
        if details:
            params(tag,m,'identity')
            if training and m.use_reversibility_loss:
                m.zero_grad(set_to_none=True)
                (result[1]+result[2]).backward()
                sync()
                params(tag,m,'rebuild')
        if grad is not None:
            grad=block(grad).clone()
            for j,v in enumerate(grad.reshape(-1,256)):
                row('gradients',case=tag,scope='local' if local else 'current',target=j//t,slot=j%t if local else t-1,**desc(v))
    row('windows',case=tag,train=training,n=n,t=t,limit=m.max_seq_len,used=k,mask=mask(bit),after=mask(keep),valid=int(keep.sum()),
        shape=vec(y) if y is not None else '',norm=float(block(y).norm()) if y is not None else None,
        loss1=losses[0],loss2=losses[1],grad=desc(grad)['kind'],error=error)
    log.update(output=block(y) if y is not None else None,grad=grad)
    if details or tag.startswith(('orig','A_','supervise','time')):torch.save(log,private/(tag+'.pt'))
    return dict(y=log['output'],grad=grad,pool=pool,per=a,raw=raw,loss=losses)
def params(tag,m,goal):
    for key,p in m.named_parameters():
        row('parameters',case=tag,goal=goal,key=key,**desc(p.grad))

def contrast(tag,x,y):
    if x['y'] is None or y['y'] is None:return
    for key in ['y','pool','per','grad','raw']:
        a,b=x[key],y[key]
        if a is None or b is None or a.shape!=b.shape:continue
        row('interventions',case=tag,item=key,dl1=None if x['loss'][0] is None else x['loss'][0]-y['loss'][0],
            dl2=None if x['loss'][1] is None else x['loss'][1]-y['loss'][1],**metrics(a,b))

def attention(tag,b,w,q,keys,dt,obs):
    # CPU FP64, using only projections' state and recorded inputs
    def lin(x,key):return x@w[key+'.weight'].T+w[key+'.bias']
    def norm(x,key):
        u=x-x.mean(-1,keepdim=True)
        return u/(u.square().mean(-1,keepdim=True)+getattr(b,key).eps).sqrt()*w[key+'.weight']+w[key+'.bias']
    raw=q.double()[None]
    mat=torch.stack(keys).double()
    Q=lin(raw,'q_proj').reshape(1,8,32)
    K=lin(mat,'k_proj').reshape(-1,8,32)
    V=lin(mat,'v_proj').reshape(-1,8,32)
    dot=(Q*K).sum(-1).T/(32**0.5)
    decay=-0.25*torch.tensor(dt,dtype=torch.float64)
    scores=dot+decay
    p=(scores-scores.max(dim=1,keepdim=True).values).exp()
    p=p/p.sum(1,keepdim=True)
    joined=(p.T[:,:,None]*V).sum(0).reshape(1,256)
    first=norm(raw+lin(joined,'out_proj'),'norm1')
    h=lin(first,'ffn.0')
    residual=first+lin(h*0.5*(1+(h/2**0.5).erf()),'ffn.3')
    end=norm(residual,'norm2')
    for name,ref in [('dot',dot),('log_w',decay),('logits',scores),('attn',p),('joined',joined),('first',first),('residual',residual),('out',end)]:
        audit(tag,name,obs[name],ref)
    for j,delta in enumerate(dt):
        row('attention',case=tag,key=j,delta=delta,head=0,dot=float(obs['dot'][0,j]),decay=float(obs['log_w'][j]),
            score=float(obs['logits'][0,j]),prob=float(obs['attn'][0,j]),ref=float(p[0,j]))
def observe(bank,frames,t,manual=False):
    cache=[]
    def watch(f,event,arg):
        loc=f.f_locals
        if event=='line' and f.f_lineno==439:
            cache.append(dict(dot=block(loc['logits']),dt=loc['deltas'],keys=loc['keys'],q=block(loc['q'])))
        if event=='line' and f.f_lineno in [447,452,453]:
            key={447:'joined',452:'first',453:'residual'}[f.f_lineno]
            cache[-1][key]=block(loc['out'] if key!='residual' else loc['out']+loc['out2'])
        if event=='return' and arg is not None:
            for k in ['out','log_w','logits','attn']:cache[-1][k]=block(loc[k])
        return watch
    def dispatch(f,event,arg):
        if f.f_code is MemoryBank._attend_with_decay.__code__:return watch
    env=dict(cur_frame_view=[0],frame_idx=t,frame_all_view_tracks=frames,memory_bank=bank)
    sys.settrace(dispatch)
    try:
        if manual:bank.push_from_views(frames,t)
        else:exec(push,globals(),env)
        sync()
    finally:sys.settrace(None)
    return cache

a,b,c,d=('c001',5),('c001',9),('c002',5),('c002',12)
people=[a,b,c,d]
def trajectories(j,targets,edit):
    frames={}
    for cam in dict.fromkeys(k[0] for k in targets):
        ids=[k[1] for k in targets if k[0]==cam]
        q=[];o=[]
        for tid in ids:
            key=(cam,tid)
            r=people.index(key) if key in people else 0
            q.append(Q[j,r,2 if edit==(j,key) else 0])
            o.append(Q[j,r,1])
        frames[cam]=[track(ids,torch.stack(q).clone().requires_grad_(),torch.stack(o).clone().requires_grad_())]
    if not frames:frames['c001']=[track([],Q.new_empty(0,256),Q.new_empty(0,256))]
    return frames

def series(tag,plan,bank,edit=None,times=None,full=False,clock=None,execute=False):
    bank.clear()
    assert not len(bank.deque)
    log=[]
    prior=[]
    w={k:block(t).double() for k,t in bank.state_dict().items()} if full else None
    for j,targets in enumerate(plan):
        t=times[j] if times else j
        frames=trajectories(j,targets,edit)
        before=copy.deepcopy(list(bank.deque))
        assert [f['t'] for f in before]==[v[0] for v in prior]
        raw={}
        for cam,ls in frames.items():
            obj=ls[0]
            ids=mapping(obj)
            for r,tid in enumerate(obj.ids.tolist()):
                if tid<0:continue
                key=(cam,tid)
                q=block(obj.query_embed[r])
                cur=ids[tid]
                assert torch.equal(cur,obj.output_embed[r]) and not torch.equal(q,block(cur))
                raw[key]=q
                if not execute:continue
                for mode in (['R3','R6','R7','Rc'] if key==a else ['R7']):
                    z=window(bank,mode,cur,*key)
                    need=len(z)-1
                    history=prior[-need:] if need else []
                    exp=[torch.zeros(256)]*(need-len(history))+[m.get(key,torch.zeros(256)) for _,m in history]+[block(cur)]
                    assert torch.equal(block(stack(z)),torch.stack(exp))
                    assert not any(v.requires_grad for v in z[:-1])
                    uid=f'A_{tag}_{j}_{cam}_{tid}_{mode}'
                    result=identity(uid,M[mode],z,local=False)
                    assert result['grad'] is not None
                    row('timeline',case=uid,cam=cam,tid=tid,t=t,pre=str([v[0] for v in prior]),source=str([u if key in m else None for u,m in history]),input=fp(result['raw']),current=fp(cur),current_grad=float(result['grad'].norm()),history_grad=any(v.requires_grad for v in z[:-1]))
        if full:obs=observe(bank,frames,t,times is not None)
        else:bank.push_from_views(frames,t)
        after=bank.deque[-1]
        got={(cam,tid):r['feat'] for cam,ls in after['views'].items() for tid,r in ls.items()}
        assert set(got)==set(raw)
        assert all(not v.requires_grad and v.grad_fn is None for v in got.values())
        if full:
            assert len(obs)==len(raw)
            for (key,q),item in zip(raw.items(),obs):
                ref=([(t,q)]+[(u,m[key]) for u,m in reversed(prior) if key in m])[:6]
                delta=[t-u for u,_ in ref]
                assert delta==item['dt'] and torch.equal(q,item['q'][0])
                assert all(torch.equal(x,y) for x,(_,y) in zip(item['keys'],ref))
                assert torch.equal(got[key],item['out'][0])
                uid=f'{tag}_{j}_{key[0]}_{key[1]}'
                attention(uid,bank,w,q,[v for _,v in ref],delta,item)
                row('memory',case=uid,index=j,video=clock[j] if clock else j,t=t,cam=key[0],tid=key[1],keys=str([u for u,_ in ref]),
                    delta=str(delta),raw=fp(q),post=fp(got[key]),change=float((got[key]-q).norm()),requires=got[key].requires_grad)
            log.append((before,frames,obs,after))
        prior.append((t,got))
    if full:torch.save(log,private/(tag+'.pt'))
    sync()
    return prior

def original():
    plan=[[a],[a,b],[a,b,c,d],[a,c],[a,d],[a,b,c,d],[a],[a,b,c,d]]
    series('main',plan,B,full=True,execute=True)
    series('gap',[[a],[],[('c001',-1)],[a],[b,c],[a,b,c,d]],B,full=True,execute=True)
    series('full',[[a]]*7,B,full=True,execute=True)
    for mode in changes:
        q=window(B,mode,X)
        identity('orig_'+mode,M[mode],q,details=True)
    assert all(p.grad is None for p in B.parameters())

def setup(s):
    global S,M,B,Q,X
    S=s
    M={k:make(v,s) for k,v in cfg.items()}
    assert len({state(v) for v in M.values()})==1
    B=bank_new(s+100)
    assert all(str(p.device)==D for p in B.parameters())
    Q=torch.randn(10,4,3,256,generator=torch.Generator().manual_seed(s+91)).to(D)
    X=Q[7,0,1]
    row('initial',seed=s,reid=sum(p.numel() for p in M["R7"].parameters()),reid_trainable=sum(p.numel() for p in M["R7"].parameters() if p.requires_grad),bank_seed=s+100,bank=state(B),model=state(M['R0']),inputs=fp(Q),trainable=sum(p.numel() for p in B.parameters() if p.requires_grad),
        buffers=len(list(B.buffers())),training=B.training,bank_len=B.bank_len,k=B.temporal_k,alpha=B.decay_alpha)
    torch.save((B.state_dict(),M['R0'].state_dict(),Q),private/f'seed{s}.pt')

def flush():
    for key,rows in data.items():
        if not rows:continue
        with (out/(key+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    save('source',dict(paths={str(p.relative_to(root)):digest(p.read_bytes()) for p in [path,subfile,engine,Path(inspect.getfile(MemoryBank)),Path(inspect.getfile(TrackInstances)),*root.glob('configs/*.yaml')]},ast=slices))
save('environment',dict(python=sys.version.split()[0],torch=torch.__version__,vision=version('torchvision'),cuda=torch.version.cuda,numpy=np.__version__,device=name,count=count,threads=2,tf32=False,amp=False,dtype='FP32'))
save('config',dict(overrides=dict(AVAILABLE_GPUS=None,DEVICE=D),diff=changes,original={k:train.get(k) for k in 'USE_MULTIFRAME_REID REID_QUERY_WINDOW_SIZE MAX_QUERY_SEQ_LEN USE_REVERSIBILITY_LOSS SAMPLE_LENGTHS TEMPORAL_K DECAY_ALPHA NUM_HEADS USE_DAB'.split()}))
setup(733)
safe('original',original)

modes=['R1','R3','R6','R7','Rc']
def interventions():
    stem=str(S)+'_'
    plan=[[a,b,c]]*7
    hist=series(stem,plan,B)
    baseline={}
    for mode in modes:
        z=window(B,mode,X)
        assert torch.equal(block(stack(z)),torch.stack([m[a] for t,m in hist[8-len(z):]]+[block(X)]))
        for tr in [False,True]:
            key=mode+('_train' if tr else '_eval')
            tag=stem+key
            def run(case,seq):
                return identity(tag+'_'+case,M[mode],seq,tr)
            ref=run('base',z)
            baseline[mode,tr]=ref
            actions={'repeat':z,'current':z[:-1]+[Q[7,0,2]]}
            if len(z)>1:
                actions.update(early=[Q[0,0,2]]+z[1:],recent=z[:-2]+[Q[6,0,2],X],
                    delete=z[:-2]+[torch.zeros_like(X),X],reverse=z[:-1][::-1]+[X],swap=[X]+z[1:-1]+[z[0]])
            for ix in range(len(z)):
                actions["slot"+str(ix)]=z[:ix]+[Q[7,0,2]]+z[ix+1:]
            for act,seq in actions.items():
                contrast(tag+'_'+act,run(act,seq),ref)
    outside=copy.deepcopy(B)
    outside.deque[0]['views']['c001'][5]['feat']=block(Q[0,0,2])
    for label,edit in [('outside',None),('pre0',(0,a)),('pre6',(6,a)),('target',(6,b)),('camera',(6,c))]:
        bank=outside if edit is None else B
        if edit:series(label,plan,B,edit)
        for mode in modes:
            for tr in [False,True]:
                tag=stem+mode+('_train_' if tr else '_eval_')+label
                contrast(tag,identity(tag,M[mode],window(bank,mode,X),tr),baseline[mode,tr])

def dependence():
    stem=f'state{S}_'
    ids={id(p) for g in get_param_groups_reid(train,M['R7'])[0] for p in g['params']}
    saved=copy.deepcopy(B.state_dict())
    alt=bank_new(S+101)
    clone=bank_new(S+102)
    clone.load_state_dict(saved,strict=True)
    assert state(clone)==state(B) and not len(clone.deque)
    assert not ids.intersection(map(id,B.parameters()))
    baseline={}
    for label,bank,n in [('base',B,7),('repeat',B,7),('new',alt,7),('empty',clone,0),('restore',clone,7),('short',B,2)]:
        hist=series(label,[[a]]*n,bank)
        row('state',case=stem+label,model=state(bank),cache=len(hist),t=str([j for j,_ in hist]),
            last=fp(hist[-1][1][a]) if n else '',device=next(bank.parameters()).device,shared=len(ids.intersection(map(id,bank.parameters()))))
        for mode in ['R7','Rc']:
            for tr in [False,True]:
                tag=stem+label+'_'+mode+('_train' if tr else '_eval')
                r=identity(tag,M[mode],window(bank,mode,X),tr)
                if label=='base':baseline[mode,tr]=r
                else:contrast(tag,r,baseline[mode,tr])
    assert all(p.grad is None for p in B.parameters())

def scaling():
    stem=f'N{S}_'
    ref=identity(stem+'single',M['Rc'],[X],False)
    for n in range(8):
        series('len',[[a]]*n,B)
        for mode in ['R7','R6','R3']:
            key=stem+str(n)+'_'+mode
            z=window(B,mode,X)
            r=identity(key,M[mode],z,False)
            count=min(n+1,len(z))
            audit(key,'inverseN',r['grad'][-1],ref['grad'][-1]/count)
            r2=identity(key+'_change',M[mode],z[:-1]+[Q[7,0,2]],False)
            row('scale',case=key,n=count,g=float(r['grad'][-1].double().norm()),single=float(ref['grad'].double().norm()),
                response=compare(r2['y'],r['y'])['l2'])
            if mode=='R7':full=r
            else:contrast(key+'_vs7',r,full)
            if n==1:
                moved=[z[-2]]+z[:-2]+[X]
                contrast(key+'_move',identity(key+'_move',M[mode],moved,False),r)
    for n in [0,1,2]:
        series("cold",[[a]]*n,B)
        for k in ["R1","R3","R6","R7"]:
            z=window(B,k,X)
            tag=f"cold{S}_{n}_{k}"
            base=identity(tag,M[k],z,False)
            contrast(tag,identity(tag+"_change",M[k],z[:-1]+[Q[7,0,2]],False),base)
    series("full",[[a]]*7,B)
    m=copy.deepcopy(M['R7'])
    z=stack(window(B,'R7',X))
    cold=z.clone();cold[:-1]=0
    gap=z.clone();gap[[1,3]]=0
    empty=torch.zeros_like(z)
    for j in ['initial','bias']:
        if j=='bias':
            with torch.no_grad():
                [p for name,p in m.inverse_mlp.named_parameters() if name.endswith('bias')][-1].add_(0.125)
        for label,items in [('one',[z]),('mix',[z,empty]),('all',[empty]),('varied',[z,gap,cold,empty])]:
            identity('supervise'+str(S)+'_'+j+'_'+label,m,torch.stack(items),True,details=True)
    # 同一形状下，保留第一行 dropout 位置，消除随机性歧义
    ev=copy.deepcopy(M['R7'])
    for label,items in [('one',[z]),('mix',[z,empty]),('all',[empty])]:
        for module in ev.modules():
            if isinstance(module,torch.nn.Dropout):module.p=0
        identity('supervise'+str(S)+'_nodrop_'+label,ev,torch.stack(items))

def clocks():
    for real in [False,True]:
        for j,clock in enumerate([[100,101,102,103],[100,103,106,109],[100,101,105,110]]):
            tag='time'+('raw' if real else 'clip')+str(j)
            series(tag,[[a]]*4,B,times=clock if real else None,full=True,execute=True,clock=clock)
            # 重放前三次写入，隔离第四帧读取
            series(tag,[[a]]*3,B,times=clock[:3] if real else None)
            r=identity(tag,M['R7'],window(B,'R7',Q[3,0,1]),False)
            if not j:base=r
            else:contrast(tag,r,base)

def duplicate():
    sub=make(submit).eval()
    for order in [[0,1],[1,0]]:
        q=Q[0,order,0]
        o=Q[0,order,1]
        t=track([0,0],q,o)
        now=mapping(t)[0]
        env=dict(query_feat=now)
        exec(subin,globals(),env)
        env['reid_feat']=sub(env['query_embed_list'],None)[0]
        exec(subunit,globals(),env)
        rec=dict(reid_feat=M['R7'].eval()([now],None),tid=0,view='c001',reid_features_dict={},current_frame_reid_features={})
        exec(record,globals(),rec)
        B.clear()
        B.push_from_views({'c001':[t]},0)
        h=B.deque[-1]['views']['c001'][0]['feat']
        B.clear()
        B.push_from_views({'c001':[track([0],q[1:],o[1:])]},0)
        row('duplicate',order=str(order),last=torch.equal(o[-1],now),history_last=torch.equal(h,B.deque[-1]['views']['c001'][0]['feat']),
            current=fp(now),memory=fp(h),record=fp(rec['current_frame_reid_features']['c001',0]),submit=fp(env['reid_feat']))
    B.clear()
    B.push_from_views({'c001':[track([1],q[:1],o[:1]),track([2],q[1:],o[1:])]},0)
    save('multi_batch',list(B.deque[-1]['views']['c001']))
for s in [733,734,735]:
    if s!=733:setup(s)
    for job in ([clocks,duplicate] if s==733 else [])+[interventions,scaling,dependence]:
        safe(str(s)+job.__name__,job)
    assert len({state(v) for v in M.values()}|{data["initial"][-1]["model"]})==1 and state(B)==data["initial"][-1]["bank"]
    flush()
    print(s,'complete',flush=True)
if data.get('unexpected'):sys.exit(1)
