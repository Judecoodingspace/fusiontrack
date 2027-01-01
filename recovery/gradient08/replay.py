"""Full-batch encoder only. No changes to production modules or their forwards."""
from common import *
from torch import nn
sys.path[:0]=[str(ext),str(Path('FusionTrack_code').resolve())]
from models.deformable_encoder import DeformableEncoder,DeformableEncoderLayer
from models.ops.functions.ms_deform_attn_func import MSDA
assert Path(MSDA.__file__).resolve()==so.resolve() and torch._C._GLIBCXX_USE_CXX11_ABI
print(env(),MSDA.__file__)
enc=DeformableEncoder(DeformableEncoderLayer(256,2048,0.,'ReLU',4,8,4,False),6,False)
state={k[8:]:v for k,v in load(old/'cpu/shared.pt')['tr'].items() if k.startswith('encoder.')}
enc.load_state_dict(state,strict=True)
enc.eval().cuda()
assert not enc.use_checkpoint and len(enc.layers)==6
assert all(isinstance(l.activation,nn.ReLU) and l.activation.inplace and all(d.p==0 and not d.training for d in (l.dropout1,l.dropout2,l.dropout3)) for l in enc.layers)
def check():
    assert all(torch.equal(host(v),state[k]) for k,v in enc.state_dict().items())
    return hashlib.sha256(''.join(digest(x) for x in enc.state_dict().values()).encode()).hexdigest()
signature=check()
rng=load(old/'ppu/inputs.pt')
symbols=[MSDA.ms_deform_attn_forward,MSDA.ms_deform_attn_backward]
records={}
def run(label,h,observe=True,patch=None):
    assert check()==signature
    enc.zero_grad(set_to_none=True)
    torch.set_rng_state(rng['rng']);torch.cuda.set_rng_state(rng['drng'])
    parts=entry(h)
    z={k:t.cuda().detach().requires_grad_(k in ['src','pos']) for k,t in parts.items()}
    store={};live={};handles=[];events=[];masks={}
    def profile(frame,event,fn):
        if event=='c_return' and fn in symbols:events.append(fn.__name__)
    def begin(g):sys.setprofile(profile)
    def end(ins,outs):sys.setprofile(None)
    def setup(i,l):
        def snap(key,x):store[key+str(i)]=x.detach().clone()
        def record(key,x):
            snap(key,x)
            def grad(t):snap('g'+key,t)
            x.register_hook(grad)
        def affine(module,args,t):
            snap('X',args[0])
            snap('Z',t)  # before ReLU mutates the storage
            node=t.grad_fn.next_functions[0][0]
            assert type(node).__name__=='AddmmBackward0'
            def dz(ins):
                flat,=ins
                g=flat.reshape_as(store['Z'+str(i)])
                u=store['U'+str(i)]
                gate=store['Z'+str(i)]>0
                assert torch.equal(g,u*gate)
                if patch is not None and i in patch:
                    selector,donor=patch[i]
                    selector=selector.cuda()
                    altered=torch.where(selector,donor.cuda(),gate)
                    masks[i]=[int(selector.sum()),int((gate!=altered).sum())]
                    g=u*altered
                    assert torch.equal(g[~selector],(u*gate)[~selector])
                snap('D',g)
                if patch is not None and i in patch:return (g.reshape_as(flat),)
            node.register_prehook(dz)
        def relu(module,args,t):
            snap('A',t)
            if i==0 and label=='P':print('relu',type(t.grad_fn).__name__,type(t._base.grad_fn).__name__)
            def da(g):snap('U',g)
            t.register_hook(da)
        def attention(module,args,t):
            node=args[0].grad_fn
            assert type(node).__name__=='MSDeformAttnFunctionBackward'
            value,sh,idx,loc,w=node.saved_tensors
            assert torch.equal(sh,z['shape']) and torch.equal(idx,z['start'])
            snap('loc',loc);snap('weight',w)
            args[0].register_hook(begin);node.register_hook(end)
        def attin(module,args):
            assert torch.equal(args[1],z['refs'])
            record('input',args[2])
        def norm(module,args,t):
            record('res2' if module is l.norm2 else 'res1',args[0])
            record('mem' if module is l.norm2 else 'norm1',t)
        def second(module,args,t):record('linear2',t)
        handles.append(l.self_attn.register_forward_pre_hook(attin))
        for mod,func in [(l.linear1,affine),(l.activation,relu),(l.linear2,second),(l.norm1,norm),
                         (l.norm2,norm),(l.self_attn.output_proj,attention)]:
            handles.append(mod.register_forward_hook(func))
    if observe:
        for i,l in enumerate(enc.layers):setup(i,l)
    try:
        if observe:sys.setprofile(profile)
        y=enc(z['src'],z['shape'],z['start'],z['ratio'],z['pos'],z['mask'])
        sys.setprofile(None)
        torch.cuda.synchronize()
        u=u31(parts['src'],parts['mask']).cuda()
        objective=(u*y).sum()
        objective.backward()
        torch.cuda.synchronize()
    finally:
        sys.setprofile(None)
        for handle in handles:handle.remove()
    if patch is not None:assert set(masks)==set(patch)
    if observe:assert events==[f.__name__ for f in symbols for _ in range(6)],events
    assert all(torch.equal(host(v),parts[k]) for k,v in z.items())
    g={k:host(t.grad) for k,t in enc.named_parameters()}
    g.update(src=host(z['src'].grad),pos=host(z['pos'].grad))
    t={k:host(v) for k,v in store.items()}
    t.update(y=host(y),loss=host(objective),up=host(u))
    if observe:
        for i in map(str,range(6)):
            assert 'D'+i in t and 'U'+i in t
            assert torch.equal(t['A'+i],t['Z'+i].clamp_min(0))
            assert torch.equal(t['X'+i],t['norm1'+i])
            assert torch.equal(t['X'+i]+t['linear2'+i],t['res2'+i])
            assert torch.equal(t['glinear2'+i],t['gres2'+i])
            assert torch.equal(t['ginput'+i],g['src'] if i=='0' else t['gmem'+str(int(i)-1)])
            g['in'+i]=t['ginput'+i]
    assert all(torch.isfinite(a).all() for a in [*t.values(),*g.values()])
    assert check()==signature
    records[label]=dict(group=h,loss=float(objective.detach()),events=events,masks=masks,
        input_hashes={k:digest(x) for k,x in parts.items()},state=signature,up=digest(u))
    dump('run_records.json',dict(env=env(),inplace=True,checkpoint=False,dropout=0,runs=records))
    return dict(t=t,g=g)

def equivalent(key,x,y):
    # Same forward and same objective, including every observed intermediate.
    for k,v in x['t'].items():
        if k in y['t'] and not k.startswith(('g','D','U')):assert torch.equal(v,y['t'][k]),(key,k)
    for k in y['g']:
        if k not in x['g']:continue
        assert not flag(x['g'][k],y['g'][k]).any(),(key,k)
    for k in x['t'].keys()&y['t'].keys():
        assert not flag(x['t'][k],y['t'][k]).any(),(key,k)
    print(key,'equivalent')
def save(label,x):
    torch.save(x,root/(label+'.pt'))
def current(h):return load(root/(h+'.pt'))
def standard():
    raw=run('plain','P',False)
    save('plain',raw)
    po=run('P','P')
    equivalent('observed',po,raw);save('P',po)
    rep=run('plain2','P',False)
    equivalent('plain2',rep,raw);save('plain2',rep)
    for h in 'RFVLSE':
        obj=run(h,h)
        save(h,obj)
        for i in map(str,range(6)):
            q=((obj['t']['Z'+i]>0)!=(po['t']['Z'+i]>0)).nonzero()
            if len(q):print(h,i,q.tolist()[:12],len(q))
        print(h,[int(flag(a,b).sum()) for a,b in zip(layers(obj['g']),layers(po['g']))])
def intervene():
    masks={h:[current_obj['t']['Z'+str(i)]>0 for i in range(6)]
           for h in 'PFV' for current_obj in [current(h)]}
    def test(label,h,d,sel,selftest=False):
        patch={j:(s,masks[d][j]) for j,s in sel.items()}
        obj=run(label,h,patch=patch)
        rec=current(h)
        for j,chosen in sel.items():
            net=torch.where(chosen,masks[d][j],masks[h][j])
            assert torch.equal(obj['t']['D'+str(j)],obj['t']['U'+str(j)]*net)
            assert records[label]['masks'][j][1]==int((net!=masks[h][j]).sum())
        for k,v in obj['t'].items():
            if not k.startswith(('g','U','D')):assert torch.equal(v,rec['t'][k]),(label,k)
        if selftest:equivalent(label,obj,rec)
        records[label]['same_receiver_forward']=True
        records[label]['verified_self']=selftest
        records[label]['gate_records']=[]
        for j,chosen in sel.items():
            if label.startswith('I0'):continue
            for idx in chosen.nonzero().tolist():
                b,q,i=idx
                records[label]['gate_records'].append(dict(layer=j+1,index=idx,
                  before=int(masks[h][j][b,q,i]),after=int(masks[d][j][b,q,i]),
                  u=float(obj['t']['U'+str(j)][b,q,i]),d=float(obj['t']['D'+str(j)][b,q,i])))
        dump('run_records.json',dict(env=env(),inplace=True,checkpoint=False,dropout=0,runs=records))
        torch.save(obj['g'],root/(label+'.pt'))
        print(label,records[label]['masks'])
    for h in 'PFV':
        test('I0_'+h,h,h,{j:torch.ones_like(masks[h][j]) for j in range(6)},True)
    for alt in 'FV':
        changed=[x!=y for x,y in zip(masks['P'],masks[alt])]
        c=torch.zeros_like(changed[4])
        c[:,:,1150]=changed[4][:,:,1150]
        other=changed[4]&~c
        negative=torch.zeros_like(c)
        for i in range(max(1,int(c.sum()))):
            b,q=(~changed[4][:,:,1150]&~entry('P')['mask']).nonzero()[i]
            negative[b,q,1150]=True
        for h,d in [(alt,'P'),('P',alt)]:
            suffix='_'+h+d
            test('I5'+suffix,h,d,{4:negative},True)
            if c.any():test(('I1' if d=='P' else 'I2')+suffix,h,d,{4:c})
            test('I3'+suffix,h,d,{4:other},not other.any())
            test('I4'+suffix,h,d,{4:changed[4]})
            rest={j:s for j,s in enumerate(changed) if j!=4 and s.any()}
            if rest:
                for j,s in rest.items():test('I6L'+str(j+1)+suffix,h,d,{j:s})
                test('I6all'+suffix,h,d,{4:changed[4],**rest})
standard()
intervene()
