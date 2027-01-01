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
from models.loss.triplet_loss import build_triplet_loss
from models.loss.uncertainty_loss import build_uncertainty_loss
from models.memory_bank import MemoryBank
from models.utils import get_model
from utils.utils import distributed_rank
from models.loss.reversibility_weight import build_reversibility_weight_learner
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
diff={'A':{},'B':{'USE_REVERSIBILITY_LOSS':False},'C':{'MAX_QUERY_SEQ_LEN':7},'D':{'MAX_QUERY_SEQ_LEN':10},'E':{},'L':{'MAX_QUERY_SEQ_LEN':7}}
keys='MAX_QUERY_SEQ_LEN USE_MULTIFRAME_REID REID_QUERY_WINDOW_SIZE USE_REVERSIBILITY_LOSS USE_SIMPLE_REID REID_START_EPOCH USE_MLP_MAPPING SAMPLE_LENGTHS NUM_CLIPS_PER_SAMPLE NO_GRAD_FRAMES REID_LOSS NUM_CLASS REID_DROPOUT'.split()
save('config',dict(train={k:train.get(k) for k in keys},submit={k:submit.get(k) for k in keys},overrides=dict(AVAILABLE_GPUS=None,DEVICE=D),diff=diff,eval=['E','L']))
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
loop=next(n for n in ast.walk(tree) if isinstance(n,ast.For) and n.lineno==934)
parents={child:n for n in ast.walk(tree) for child in ast.iter_child_nodes(n)}
def nested(line):
    p=next(n for n in ast.walk(tree) if isinstance(n,ast.stmt) and n.lineno==line)
    while p in parents:
        if p is loop:return True
        p=parents[p]
    return False

data=defaultdict(list)
def row(table,**kw):
    data[table].append(kw)
def fail(tag):
    txt=traceback.format_exc().replace(str(root),'FusionTrack_code').replace(str(Path(__file__).parent),'recovery/reid10')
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

seed(733)
env0=dict(config=train)
exec(frag(453,464),globals(),env0)
bank=env0['memory_bank']
assembly=frag(1005,1013)
normal=frag(1027,1035)
no_grad=frag(1131,1137)
def history(q,indices,empty=False):
    bank.clear()
    for j in range(min(indices,default=6),6):
        views={'c001':{5:{'feat':q[j].detach().cpu()}}} if j in indices else {}
        bank.deque.append({'views':views,'t':j})
    env=dict(config=train,memory_bank=bank,tid=5,view='c001',query_feat=q[6]*int(not empty))
    exec(assembly,globals(),env)
    got=torch.stack(env['query_input'])
    wanted=torch.stack([q[j] if j in indices or (j==6 and not empty) else q[j]*0 for j in range(7)])
    assert torch.equal(got,wanted)
    return got
def sequence(m,tag,q,fmt='list',grad=True):
    seed(i)
    m.zero_grad(set_to_none=True)
    x=q.detach().clone().requires_grad_()
    z=list(x.unbind()) if fmt=='list' else [x] if fmt=='wrap' else x
    log={}
    error=''
    losses=[]
    y=None
    backward=False
    try:
        with torch.set_grad_enabled(grad):
            r=capture(m,z,log)
            sync()
            y=r[0] if isinstance(r,tuple) else r
            log['output']=block(y)
            if isinstance(r,tuple):
                losses=list(map(float,[v.detach() for v in r[1:]]))
                log['second']=block(r[1])
            if grad:
                probe(y).backward()
                sync()
                backward=True
    except Exception:
        error=fail(tag)
    raw=log['forward.queries']
    bits=log['forward.query_mask']
    tr=lambda key:log['forward_transform.'+key]
    cut=tr('query_features')
    b=tr('query_mask')
    per=tr('per_frame_reid_features')
    h=tr('reid_features')
    n,t,_=raw.shape
    k=min(m.max_seq_len,t)
    refbits=raw.double().abs().sum(-1)>float(torch.tensor(1e-6))
    assert torch.equal(bits,refbits) and torch.equal(cut,raw[:,:k]) and torch.equal(b,bits[:,:k])
    refsum=(per.double()*b.unsqueeze(-1)).sum(1)
    den=b.sum(1,keepdim=True).clamp(min=1)
    assert torch.equal(den,tr('num_valid'))
    checks={'pool':(h,refsum/den),'sum':(tr('sum_reid_features'),refsum)}
    if losses and m.use_reversibility_loss:
        u=log['forward.reconstructed_queries'].double()
        v=log['forward.reconstructed_reid'].double()
        checks['loss1']=(torch.tensor(losses[0]),((u-raw)**2*bits.unsqueeze(-1)).sum()/(256*max(int(bits.sum()),1))*m.reversibility_weight1)
        checks['loss2']=(torch.tensor(losses[1]),(v-h).square().mean()*m.reversibility_weight2)
    if y is not None and not m.training:
        bn=m.bottleneck
        checks['bn']=(y,(h.double()-block(bn.running_mean))/(block(bn.running_var).double()+bn.eps).sqrt()*block(bn.weight)+block(bn.bias))
    for key,(a,v) in checks.items():row('reference',case=tag,item=key,**compare(a,v))
    row('shapes',case=tag,form=fmt,train=m.training,grad=grad,limit=m.max_seq_len,rebuild=m.use_reversibility_loss,
        shape=vec(raw),cut=vec(per),elements=per.numel(),request=raw.numel(),before=mask(bits),after=mask(b),valid=int(b.sum()),
        denom=str(den.flatten().tolist()),sum_norm=float(tr('sum_reid_features').norm()),pool_norm=float(h.norm()),
        output=vec(y) if y is not None else '',norm=float(block(y).norm()) if y is not None else None,
        finite=bool(torch.isfinite(block(y)).all()) if y is not None else None,loss1=losses[0] if losses else None,
        loss2=losses[1] if losses else None,second=vec(log['second']) if losses else '',backward=backward,error=error)
    if tag.startswith('E_') and m.training and y is not None:
        seed(i)
        env=dict(reid_model=m,query_input=z,frame_reversibility_losses=[])
        with torch.set_grad_enabled(grad):
            exec(normal if grad else no_grad,globals(),env)
            sync()
        chosen=env['reid_feat']
        row('engine',case=tag,shape=vec(chosen),same_output=torch.equal(chosen,y),same_loss1=torch.equal(chosen,r[1]))
    if x.grad is not None:log['grad']=block(x.grad)
    if tag=='A_original':
        torch.save(dict(queries=raw,seed=i),private/'minimum.pt')
    for j,v in enumerate(raw.reshape(-1,256)):
        row('slots',case=tag,target=j//t,slot=j%t+1,l1=float(v.double().abs().sum()),valid=bool(bits.flatten()[j]),kept=j%t<k,
            frame_norm=float(per[j//t,j%t].norm()) if j%t<k else None,**desc(None if x.grad is None else x.grad.reshape(-1,256)[j]))
    torch.save(log,private/(tag+'.pt'))
    return log

def matrix():
    global i,m,x
    for i in [733,734,735]:
        rng=torch.Generator().manual_seed(i+91)
        q=torch.randn(24,256,generator=rng).to(D)
        x=history(q,range(6))
        m={k:make(train|diff[k],i).train(k not in ('E','L')) for k in diff}
        assert len({state(a) for a in m.values()})==1
        row('initial',seed=i,weight=state(m['A']),queries=fp(q),input=fp(x))
        torch.save([block(q),m['A'].state_dict()],private/f'seed{i}.pt')
        if i==733:
            sequence(m['A'],'A_original',x)
            for k in 'ABCDE':
                for length in (7,3,4,1,2,6,10,11):
                    sequence(m[k],f'B_{k}_{length}',q[:length])
        for k in 'BECL':
            tag=f'C_{i}_{k}_'
            ref=sequence(m[k],tag+'base',x)
            for j in range(9):
                v=x.clone()
                if j<7:v[j]=q[12+j]
                if j==8:v[[0,6]]=v[[6,0]]
                case=tag+str(j+1)
                got=sequence(m[k],case,v)
                for key in ('output','forward_transform.reid_features','forward_transform.per_frame_reid_features','forward.reconstructed_queries','grad'):
                    if key in ref and key in got:
                        row('interventions',seed=i,mode=k,edit=j+1,item=key,**compare(got[key],ref[key]))
        if i==733:
            for j,ids in enumerate([[],[5],[4,5],range(6),[0,2,5],[],[1]],1):
                v=history(q,ids,j==6)
                for k in 'ABECL':sequence(m[k],f'D_{k}_{j}',v)
            for z in [0,0.99e-6,1e-6,1.01e-6]:
                v=torch.zeros_like(q[:1])
                v[0,0]=z
                sequence(m['A'],'threshold_'+str(z),v)
            for j,(v,f) in enumerate([(x[:1],'list'),(x[:1],'wrap'),(x,'list'),(x,'wrap'),(x,'tensor'),(x[None],'tensor'),(q[:14].reshape(2,7,256),'tensor')],1):
                for k in 'AE':
                    for g in [True,False]:sequence(m[k],f'E_{j}_{k}_{int(g)}',v,f,g)
        assert len({state(a) for a in m.values()})==1

def flush():
    for key,rows in data.items():
        with (out/(key+'.csv')).open('w') as s:
            w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    save('extract',dict(sha=source_hash,ast=slices,view_loop=[934,loop.end_lineno],inside={k:nested(k) for k in [945,1162,1172,1175]}))

source_hash={str(f.relative_to(root)):digest(f.read_bytes()) for f in [engine,path,root/'submit_engine.py',root/'models/memory_bank.py',root/'models/backbones/metric_learning.py',*root.glob('configs/*.yaml')]}
save('environment',dict(python=sys.version.split()[0],torch=torch.__version__,vision=version("torchvision"),cuda=torch.version.cuda,numpy=np.__version__,device=name,count=count,threads=torch.get_num_threads(),module=source.__name__,file=str(path.relative_to(root)),cls=source.ReversibleDualLayerReID.__name__,tf32=False,amp=False))
if len(sys.argv)==4:
    i=733
    q=torch.randn(24,256,generator=torch.Generator().manual_seed(i+91)).to(D)
    sequence(make(train),'A_original',history(q,range(6)))
    flush()
    print(data['shapes'][0])
    sys.exit(int(bool(data['shapes'][0]['error'])))
safe('matrix',matrix)
flush()

def grad_report(label,model,x):
    for key,p in [('query',x),*model.named_parameters()]:
        row('gradients',case=label,key=key,requires=p.requires_grad,**desc(p.grad))
def objectives(model,x,j):
    y,a,b=model(x)
    sync()
    if j<=4:return [probe(y),a,b,a+b][j-1]
    f=fn.normalize(y,dim=-1)
    row('reference',case='F'+str(j),item='norm',**compare(f,block(y).double()/block(y).double().norm(dim=1,keepdim=True)))
    if j in [6,7]:
        trip=build_triplet_loss(train)(f[:1],f[1:2],f[2:])
        if j==6:return trip
    labels=torch.tensor([5,5,9],device=D)
    ce=fn.cross_entropy(model.classifier(f,labels),labels)
    if j==5:return ce
    weighted,_=build_reversibility_weight_learner(train).to(D)(a,b)
    combined,_=build_uncertainty_loss(train).to(D)(torch.tensor(1.,device=D),ce+trip*train['TRIPLET_LOSS_WEIGHT'])
    return combined+weighted

def loss_run(j):
    seed(733)
    model=make(train).train()
    x=inputs.detach().clone().requires_grad_()
    try:
        loss=objectives(model,x,j)
        loss.backward()
        sync()
        row('losses',task=j,value=float(loss.detach()),finite=bool(loss.isfinite()),error='')
        grad_report('F'+str(j),model,x)
    except Exception:
        err=fail('F'+str(j))
        row('losses',task=j,value=None,finite=None,error=err)
        if gpu or j not in [5,7] or 'cuda' not in err.lower():raise

def run_g():
    from torch.optim import AdamW
    # Preserve the actual guards and exclude only logging, distributed wrapping and diagnostics.
    pieces={}
    for name,num,selected in [('freeze',441,[443,445]),('warm',667,None),('unfreeze',691,[698,712])]:
        n=copy.deepcopy(next(x for x in ast.walk(tree) if isinstance(x,ast.If) and x.lineno==num))
        if selected:n.body=[x for x in n.body if x.lineno in selected]
        else:
            sub=next(x for x in n.body if isinstance(x,ast.If))
            sub.body=[a for a in sub.body if a.lineno<=685]
        astmod=ast.Module(body=[n],type_ignores=[])
        pieces[name]=compile(astmod,str(engine),'exec')
        slices[name]=dict(code=ast.unparse(astmod),hash=digest(ast.dump(astmod).encode()))
    def setup(snapshot=None):
        model=make(train)
        env=dict(reid_start_epoch=train['REID_START_EPOCH'],reid_model=model,config=train,AdamW=AdamW)
        exec(pieces['freeze'],env)
        groups,env['lr_names']=get_param_groups_reid(train,model)
        env['param_groups']=groups
        exec(frag(542,542),env)
        opt=env['optimizer']
        if snapshot:
            model.load_state_dict(snapshot[0],strict=True)
            opt.load_state_dict(copy.deepcopy(snapshot[1]))
        return env
    s=setup()
    for idx,epoch in enumerate([39,40,41,41,60],1):
        if idx>=4:s=setup(snap)
        s['epoch']=epoch
        exec(frag(662,666),s)
        exec(pieces['warm'],s)
        exec(pieces['unfreeze'],s)
        exec(frag(829,829) if s['enable_reid_training'] else frag(836,836),s)
        model=s['reid_model']
        opt=s['optimizer']
        opt.zero_grad(set_to_none=True)
        old={k:block(p).clone() for k,p in model.state_dict().items()}
        ids=[id(p) for g in opt.param_groups for p in g['params']]
        assert len(set(ids))==len(ids)==len(list(model.parameters()))
        seed(733)
        query=inputs.clone().requires_grad_()
        loss=None
        if s['enable_reid_training']:
            loss=objectives(model,query,7 if gpu else 4)
            loss.backward()
            sync()
        grad_report('G'+str(idx),model,query)
        prev=len(opt.state)
        opt.step()
        sync()
        changed=[]
        for key,p in model.state_dict().items():
            d=block(p).double()-old[key]
            if d.count_nonzero():changed.append(key)
            row('steps',stage=idx,key=key,changed=int(d.count_nonzero()),delta=float(d.norm()))
        row('optimizer',stage=idx,epoch=epoch,resume=idx>=4,training=model.training,registered=len(ids),
            trainable=sum(p.requires_grad for p in model.parameters()),bn_bias=model.bottleneck.bias.requires_grad,
            lr=str([g['lr'] for g in opt.param_groups]),states_before=prev,states_after=len(opt.state),
            changed=len(changed),buffers=sum(k in changed for k,_ in model.named_buffers()),query_grad=desc(query.grad)['norm'])
        if idx==2:snap=copy.deepcopy((model.state_dict(),opt.state_dict()))
    save('memory',dict(parameters=sum(p.numel() for p in bank.parameters()),covered=sum(id(p) in ids for p in bank.parameters()),keys=list(bank.state_dict())))

def compat():
    a,b=make(train),make(submit)
    models={'train':a,'submit':b}
    for name,m in models.items():
        for key,p in m.state_dict().items():
            row('state_keys',model=name,key=key,type='parameter' if key in dict(m.named_parameters()) else 'buffer',shape=vec(p),size=p.numel(),hash=fp(p))
        row('counts',model=name,total=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),keys=len(m.state_dict()))
    results=[]
    for src,u in models.items():
        for dst,v in models.items():
            for strict in (True,False):
                z=copy.deepcopy(v)
                us,vs=u.state_dict(),v.state_dict()
                both=us.keys()&vs.keys()
                same={k for k in both if us[k].shape==vs[k].shape}
                pars=dict(z.named_parameters())
                rec=dict(src=src,dst=dst,strict=strict,missing=sorted(vs.keys()-us.keys()),unexpected=sorted(us.keys()-vs.keys()),shape=sorted(both-same),matched=len(same),total=len(vs),eligible=sum(p.numel() for k,p in pars.items() if k in same),parameters=sum(p.numel() for p in pars.values()))
                try:
                    status=z.load_state_dict(us,strict=strict)
                    assert sorted(status.missing_keys)==rec['missing'] and sorted(status.unexpected_keys)==rec['unexpected']
                    assert all(torch.equal(z.state_dict()[k],us[k]) for k in same)
                    rec.update(ok=True,loaded=len(same))
                except RuntimeError:
                    rec.update(ok=False,error=fail('load '+src+' '+dst))
                results.append(rec)
    save('compatibility',results)
    b.load_state_dict(a.state_dict(),strict=False)
    common=a.state_dict().keys()&b.state_dict().keys()
    def forward(m):
        seed(733)
        with torch.no_grad():
            y=m.eval()(inputs)
            seed(733)
            f,r,t=m.train()(inputs)
            sync()
            return dict(eval=y,train=f,loss1=r,loss2=t)
    base=forward(a)
    for name,m in models.items():
        original=forward(m)
        changed=copy.deepcopy(m)
        with torch.no_grad():
            for key,p in changed.named_parameters():
                if key not in common:p.add_(torch.randn_like(p)*0.025)
        new=forward(changed)
        for item in original:
            for label,x,y in [('shared',original,base),('perturb',new,original)]:
                row('mapping',model=name,test=label,item=item,before=float(y[item].norm()),after=float(x[item].norm()),**compare(x[item],y[item]))
        m.zero_grad(set_to_none=True)
        q=inputs.clone().requires_grad_()
        probe(m.eval()(q)).backward()
        sync()
        grad_report('eval_'+name,m,q)
        if name=='submit':
            for j in [1,2,3]:
                m.zero_grad(set_to_none=True)
                q=inputs.clone().requires_grad_()
                objectives(m.train(),q,j).backward()
                sync()
                grad_report('shared_'+str(j),m,q)
def weights():
    for val in [0.,1.]:
        for mode in ['outside','inside','eq9']:
            m=build_uncertainty_loss(train).to(D)
            x=torch.tensor(1.,device=D)
            r=torch.tensor(2.,device=D)
            if mode=='outside':loss=m(x,r)[0]+val
            else:loss=m(x,r+val)[0]*(2 if mode=='eq9' else 1)
            loss.backward()
            sync()
            row('omega',mode=mode,rc=val,loss=float(loss.detach()),derivative=float(m.omega2.grad))

seed(733)
inputs=torch.randn(3,3,256,device='cpu').to(D)
for j in range(1,8):safe('loss'+str(j),lambda:loss_run(j))
for task in (run_g,compat,weights):safe(task.__name__,task)
flush()
if data.get('unexpected'):sys.exit(1)
