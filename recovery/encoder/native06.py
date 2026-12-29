"""Observe real C returns on the executing thread and inspect the actual autograd node."""
from entry import *
logs={}
def call_encoder(enc,z):
    memory,=encode(use_checkpoint=False,checkpoint_level=cfg['CHECKPOINT_LEVEL'],encoder=enc,
        src_flatten=z['src'],spatial_shapes=z['shape'],level_start_index=z['start'],
        valid_ratios=z['ratio'],lvl_pos_embed_flatten=z['pos'],mask_flatten=z['mask'])
    sync()
    return memory

def local(label,z,enc,full=True,save_raw=True):
    import threading
    trace=[]
    handles=[]
    watch={}
    meta={}
    def profile(frame,event,fn):
        if event=='c_return' and fn in symbols:
            trace.append([fn.__name__,threading.get_ident()])
    def backward_begin(g):
        sys.setprofile(profile)
    def backward_end(ins,outs):
        sys.setprofile(None)
    def observer(j):
        def onset(module,args):
            q,r,x,sh,idx,m=args
            assert torch.equal(r,z['refs']) and torch.equal(sh,z['shape']) and torch.equal(idx,z['start'])
            assert torch.equal(m,z['mask']) and torch.isfinite(q).all() and torch.isfinite(x).all()
            assert torch.equal(x,z['src'] if j==0 else watch[f'mem{j-1}'])
            assert torch.equal(q,x+z['pos'])
            watch[f'query{j}']=q
            watch[f'input{j}']=x
        def operator(module,args):
            t=args[0]
            node=t.grad_fn
            assert type(node).__name__=='MSDeformAttnFunctionBackward',type(node)
            value,sh,idx,loc,w=node.saved_tensors
            assert torch.equal(sh,z['shape']) and torch.equal(idx,z['start'])
            assert value[z['mask']].count_nonzero()==0
            assert all(torch.isfinite(v).all() for v in (value,loc,w,t))
            for k,v in [('value',value),('loc',loc),('weight',w),('native',t)]:
                watch[k+str(j)]=v
            t.register_hook(backward_begin)
            node.register_hook(backward_end)
        def finish(module,args,result):
            assert torch.isfinite(result).all()
            watch[f'mem{j}']=result
        return onset,operator,finish
    for j,l in enumerate(enc.layers):
        a,b,c=observer(j)
        handles.extend([l.self_attn.register_forward_pre_hook(a),
            l.self_attn.output_proj.register_forward_pre_hook(b),l.register_forward_hook(c)])
    try:
        retain(z)
        sys.setprofile(profile)
        memory=call_encoder(enc,z)
        sys.setprofile(None)
        assert len(watch)==42 and memory.shape==z['src'].shape and memory.dtype==torch.float32
        retain(watch)
        u=upstream(memory).masked_fill(z['mask'].unsqueeze(-1),0.)
        (memory*u).sum().backward()
        sync()
    finally:
        sys.setprofile(None)
        for h in handles:h.remove()
        logs[label]=dict(events=trace,layers=meta)
        print(label,'native',trace)
    ps=params() if full else dict(enc.named_parameters())
    grad=grads(label,{**z,**watch},ps)
    raw=dict(**frozen(watch),up=host(u),**frozen(z))
    for j in range(6):
        m=raw['mask']
        loc=raw[f'loc{j}']
        w=raw[f'weight{j}']
        mem=raw[f'mem{j}']
        meta[j]=dict(memory=stat(mem),valid=stat(mem[~m]),pad=stat(mem[m]),
                     value_pad_nonzero=int(raw[f'value{j}'][m].count_nonzero()),
                     weight=stat(w),locations=stat(loc),outside=int(((loc<0)|(loc>1)).any(-1).sum()),
                     points=loc.numel()//2,weight_sum_max=float((w.sum((-2,-1))-1).abs().max()))
    if save_raw:save(label,dict(raw=raw,grad=grad))
    logs[label]['hits']=[v[0] for v in trace]==[fn.__name__ for fn in symbols for _ in range(6)]
    assert logs[label]['hits'],trace
    assert all(x.grad is not None for x in ps.values() if x.requires_grad and x is not E)
    if full:
        assert grad['@image'].count_nonzero() and grad['@src'].count_nonzero()
        assert all(grad[k].count_nonzero() for k,x in ps.items() if x.requires_grad and
                   k.startswith(('back.','proj.')) and x is not E)
    checkstate()
    return raw,grad

def operator_test(label,raw):
    sizes=raw['shape']
    keys=['value0','loc0','weight0']
    ref=[raw[k].clone().requires_grad_() for k in keys]
    actual=[raw[k].to(dev).detach().requires_grad_() for k in keys]
    a=MSDeformAttnFunction.apply(actual[0],sizes.to(dev),raw['start'].to(dev),actual[1],actual[2],64)
    sync()
    b=ms_deform_attn_core_pytorch(ref[0],sizes,ref[1],ref[2])
    u=upstream(b,29)
    a.backward(u.to(dev))
    sync()
    b.backward(u)
    assert compare(label+'/capture',host(a),raw['native0'])
    compare(label+'/out',host(a),b)
    saved=dict(native=host(a),reference=host(b),up=u)
    for k,x,y in zip(keys,actual,ref):
        compare(label+'/'+k,host(x.grad),y.grad)
        saved[k]=host(x.grad),host(y.grad)
    grid=raw['loc0']*sizes.flip(-1).view(1,1,1,4,1,2)-.5
    edge=((grid<=0)|(grid>=sizes.flip(-1).view(1,1,1,4,1,2)-1)).any(-1)
    integer=(grid==grid.round()).any(-1)
    for key,sel in [('boundary',edge),('inner',~edge),('integer',integer),('fractional',~integer)]:
        compare(label+'/'+key,saved['loc0'][0][sel],saved['loc0'][1][sel])
    save(label,dict(**saved,edge=edge,integer=integer))
