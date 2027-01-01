"""One device per process. M1 is run separately after M0."""
from shared import *
import shared as h
from utils.utils import set_seed
from models.loss.triplet_loss import build_triplet_loss
try:
    from models.reid_pool import build as build_reid_pool
except ImportError:
    build_reid_pool=None
    fail('pool import')
trial=sys.argv[3]
assert trial in ['base','repeat']
rank=distributed_rank()
assert rank==0
pool_init=frag(448,450)
view_init=frag(409,409)
def create(branch,cond):
    initial=S+(10000 if cond in ['M3','M4','fixed'] else 0)
    if branch=='split':
        seed(initial+100)
    else:
        set_seed(initial)
        # Only the reachable subchain, never reseed after building this ReID.
        other=source.build_reversible_reid(dict(train,AVAILABLE_GPUS=None,DEVICE=D))
        if cond not in ['M3','M4','fixed']:assert state(other)==state(h.M['R7'])
        env=dict(config=train)
        exec(view_init,globals(),env)
        if build_reid_pool:exec(pool_init,globals(),env)
    if cond=='M2':torch.rand(257,device='cpu')
    rng=fp(torch.get_rng_state())
    env=dict(config=train)
    exec(init,globals(),env)
    bank=env['memory_bank']
    return bank,rng
def feat(node):
    return node['views']['c001'][5]['feat']
def cache(b):
    return [(r['t'],fp(feat(r))) for r in b.deque]
def evaluate(bank,t,mode,tr,obj):
    seed(S)
    model=h.M[mode].train(tr)
    model.zero_grad(set_to_none=True)
    cur=mapping(obj)[5]
    z=window(bank,mode,cur)
    x=stack(z)
    assert not any(v.requires_grad for v in z[:-1])
    assert torch.equal(x[-1],cur)
    frames=list(bank.deque)
    past=frames[max(0,len(frames)-len(z)+1):]
    ref=[torch.zeros(256)]*(len(z)-1-len(past))+[feat(r) for r in past]+[block(cur)]
    assert torch.equal(block(x),torch.stack(ref))
    y=model(z,None)
    sync()
    loss=torch.empty(0)
    if tr:
        y,r1,r2=y
        loss=torch.stack([r1,r2]).detach().cpu()
    unit=fn.normalize(y,dim=-1)
    param=list(model.named_parameters())
    gs=torch.autograd.grad(probe(y),[cur]+[p for _,p in param if p.requires_grad],allow_unused=True)
    sync()
    names=[k for k,p in param if p.requires_grad]
    active=[k for k,v in zip(names,gs[1:]) if v is not None]
    assert gs[0] is not None
    pg=torch.cat([v.detach().flatten() for v in gs[1:] if v is not None])
    return dict(x=flat(x),y=flat(y),unit=flat(unit),cur=flat(gs[0]),pg=flat(pg),loss=loss,active=active,mask=mask((x.abs().sum(1)>1e-6)[None]))
def delta(v,u):
    diff=v.double()-u.double()
    n=v.norm().item()
    r=u.norm().item()
    l=diff.norm().item()
    return (int((diff.abs()>1e-5+1e-4*u.double().abs()).sum()),diff.abs().max().item(),l,l/r if r else None,float(v.double()@u.double())/(v.double().norm().item()*u.double().norm().item()) if r*n else None)
def reads(tag,bank,j,frames,base,store=False):
    for mode in ['R3','R6','R7','Rc']:
        for tr in [False,True]:
            key=f'{j}_{mode}_'+('T' if tr else 'E')
            x=evaluate(bank,j,mode,tr,frames['c001'][0])
            if store:base[key]=x
            b=base[key]
            assert b['active']==x['active']
            fields={}
            for k in ['x','y','unit','cur','pg','loss']:
                v,u=x[k],b[k]
                assert v.shape==u.shape
                if not v.numel():continue
                finite(v)
                score=delta(v,u)
                for metric,val in zip(['bad','max','l2','rel','cos'],score):
                    fields[k+'_'+metric]=val
            row('effects',case=tag,t=j,mode=mode,train=tr,slots=str([i[0] for i in cache(bank)][-(int(x['x'].numel()/256)-1):] if mode!='Rc' else []),
                mask=x['mask'],reference_mask=b['mask'],input=fp(x['x']),output=fp(x['y']),normalized=fp(x['unit']),current=fp(x['cur']),
                params=fp(x['pg']),grad_norm=float(x['cur'].norm()),params_norm=float(x['pg'].norm()),losses=str(x['loss'].tolist()),
                **({k+'_'+q:None for k in ['loss'] for q in ['bad','max','l2','rel','cos']}|fields))
            if store and j==1 and S==733:
                row('paths',case=tag,mode=mode,train=tr,active=str(x['active']),parameter_elements=x['pg'].numel())
def dump_state(bank):
    for name,p in bank.named_parameters():
        row('registry',key=name,shape=vec(p),size=p.numel(),trainable=p.requires_grad,registered=name in bank.state_dict(),grad=desc(p.grad)['kind'])
    save('attributes',{k:v for k,v in vars(bank).items() if not k.startswith('_') and isinstance(v,(str,bool,float,int))}|
         dict(device=str(bank.runtime_device),attn_dropout=bank.attn_drop.p,ff_dropout=bank.ffn[2].p,buffers=list(dict(bank.named_buffers())),keys=list(bank.state_dict()),rank=rank,seed=train['SEED'],pool_import=bool(build_reid_pool)))
def objective(bank):
    # Same synthetic camera/ID pairs across three real cached histories.
    from models.loss.triplet_loss import build_triplet_loss
    model=h.M['R7'].train()
    frames=h.trajectories(7,[a,b,c],None)
    for kind in ['triplet','ArcFace']:
        if not gpu and kind=='ArcFace':
            row('real_loss',seed=S,kind=kind,loss=None,current=None,classifier=None,error='BLOCKED explicit cuda')
            continue
        seed(S)
        model.zero_grad(set_to_none=True)
        seq=[]
        for cam,tid in [a,c,b]:
            seq.append(stack(window(bank,'R7',mapping(frames[cam][0])[tid],cam,tid)))
        x=torch.stack(seq)
        x.retain_grad()
        try:
            y=model(x,None)[0]
            f=fn.normalize(y,dim=-1)
            if kind=='triplet':loss=build_triplet_loss(train)(f[:1],f[1:2],f[2:])
            else:
                labels=torch.tensor([5,5,9],device=D)
                loss=fn.cross_entropy(model.classifier(f,labels),labels)
            sync()
            loss.backward()
            sync()
            row('real_loss',seed=S,kind=kind,loss=loss.item(),current=desc(x.grad[:,-1])['norm'],classifier=desc(model.classifier.weight.grad)['kind'],error='')
        except Exception:
            row('real_loss',seed=S,kind=kind,loss=None,current=None,classifier=None,error=fail(kind))
def run(branch):
    prefix=f'{branch}_{S}'
    print('BEGIN',prefix,trial,flush=True)
    file=private/(prefix+'.pt')
    if trial=='repeat':
        file=out.parent/'b'/'raw'/file.name
        saved=torch.load(file,map_location='cpu',weights_only=True)
        base=saved['base']
        todo=['M1']
    else:
        base={}
        todo=['M0','M2','M3','M4','M5','decay']
        if branch=='split':todo+=['q','k','v','out','ffn','one','empty','short','fixed','prefix']
    for cond in todo:
        label=prefix+'_'+cond
        if cond=='M5':
            bank,rng=original,'reuse'
            assert len(bank.deque)==8
            bank.clear()
        else:bank,rng=create(branch,cond)
        prior=state(bank)
        if cond in ['M4','prefix','empty','short','decay']:
            restored=torch.load(file,map_location='cpu',weights_only=True)
            bank.load_state_dict(restored['weights'],strict=True)
            assert not len(bank.deque)
            del restored
        if cond=='decay':bank.decay_alpha=0.
        if cond=='one':bank.temporal_k=1
        if cond in ['q','k','v','out','ffn']:
            with torch.no_grad():
                p=bank.ffn[3] if cond=='ffn' else getattr(bank,cond+'_proj')
                p.weight.zero_()
        if cond=='M0':
            original=bank
            if S==733 and branch=='split':dump_state(bank)
        assert not len(bank.deque)
        if cond=='fixed':
            bank.deque=copy.deepcopy(cut)
        start=3 if cond in ['fixed','empty','short'] else 0
        if cond=='short':
            tmp=copy.deepcopy(cut)
            bank.deque.append(tmp[-1])
        first=state(bank)
        conf=(bank.bank_len,bank.temporal_k,bank.decay_alpha,bank.attn_drop.p,bank.ffn[2].p)
        row('states',case=label,initial=prior,state=first,config=str(conf),config_sha=digest(str(conf).encode()),reid=state(h.M['R7']),q=fp(h.Q),rng=rng,cache=str(cache(bank)))
        if cond=='M1':
            assert saved['state']==first and saved['reid']==state(h.M['R7']) and saved['Q']==fp(h.Q)
        if cond=='M0':recorded=[]
        seed(S)
        for j in range(start,8):
            if cond=='M0' and j==3:cut=copy.deepcopy(bank.deque)
            if cond=='prefix' and j==3:assert cache(bank)==[(r['t'],fp(feat(r))) for r in cut]
            frames=h.trajectories(j,[a],None)
            if j in [1,2,3,4,7]:
                reads(label,bank,j,frames,base,cond=='M0')
            else:
                with torch.no_grad():
                    h.M['R7'].eval()(window(bank,'R7',mapping(frames['c001'][0])[5]),None)
            hooks={}
            def observe_proj(k):
                def hook(m,args,res):hooks[k]=flat(res)
                return hook
            handles=[getattr(bank,k+'_proj').register_forward_hook(observe_proj(k)) for k in ['q','k','v']]
            try:item=observe(bank,frames,j)[0]
            finally:
                for hook in handles:hook.remove()
            v=feat(bank.deque[-1])
            assert not v.requires_grad and item['dt']==[j-t for t,_ in cache(bank)[::-1][:bank.temporal_k]]
            assert not any(p.grad is not None for p in bank.parameters())
            if cond=='M0':recorded.append(dict(feat=v,attn=item['attn'],**hooks))
            elif cond=='M1':recorded=saved['records']
            fields={}
            for key,val in dict(feat=v,attn=item['attn'],**hooks).items():
                ref=recorded[j][key]
                fields[key]=fp(finite(val))
                fields[key+'_bad']=compare(val,ref)['bad'] if val.numel()==ref.numel() else None
                fields[key+'_norm']=float(val.norm())
            row('attention',case=label,t=j,query=fp(item['q']),keys=str([j-x for x in item['dt']]),dt=str(item['dt']),
                head0=str(item['attn'][0].tolist()),decay=str(item['log_w'].tolist()),cache=digest(str(cache(bank)).encode()),**fields)
        assert state(bank)==first
        if cond=='M0':
            torch.save(dict(base=base,weights=bank.state_dict(),state=first,records=recorded,Q=fp(h.Q),reid=state(h.M['R7'])),file)
            if branch=='split':
                # Additional three-target loss control, ordered reads before each write
                extra=copy.deepcopy(bank)
                h.series('loss'+str(S),[[a,b,c]]*7,extra,execute=True)
                objective(extra)
                for key in ["timeline","windows","gradients","math","reconstruction"]:data.pop(key,None)
    flush()
for S in ([733,734,735,train['SEED']]):
    h.setup(S)
    if S!=train['SEED']:run('split')
    run('order')
