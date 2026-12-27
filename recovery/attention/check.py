from guard import torch
import hashlib,sys,os,importlib,json,inspect
from pathlib import Path
import yaml
from contextlib import contextmanager
R=Path(os.environ['R'])
root=Path(__file__).resolve().parents[2]/'FusionTrack_code'
lib=Path(os.environ['LIB']).resolve()
so,=lib.glob('MultiScaleDeformableAttention*.so')
sys.path[:0]=[str(lib),str(root)]
import MultiScaleDeformableAttention as ext
assert Path(ext.__file__).resolve()==so.resolve()
digest=hashlib.sha256(so.read_bytes()).hexdigest()
assert digest==os.environ['SHA']
print('loaded',ext.__file__,digest)
symbols=[ext.ms_deform_attn_forward,ext.ms_deform_attn_backward]
for fn in symbols:
    print('binding',fn)
    assert inspect.isbuiltin(fn)
torch.manual_seed(733)
torch.set_autocast_enabled('cuda',False)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
device=torch.device('cuda:0')
print('FP32 seed=733 autocast',torch.is_autocast_enabled())
@contextmanager
def native(label):
    events=[]
    import threading
    def observe(fn):
        def invoke(*args,**kwargs):
            result=fn(*args,**kwargs)
            events.append(fn.__name__)
            print('native returned',fn.__name__,threading.get_ident(),args[0].device)
            return result
        return invoke
    for fn in symbols:
        setattr(ext,fn.__name__,observe(fn))
    try:
        yield
    finally:
        for fn in symbols:
            setattr(ext,fn.__name__,fn)
        print(label,'completed native calls',events)
    assert events==[fn.__name__ for fn in symbols]

def stats(ref,x):
    assert ref.shape==x.shape and ref.dtype==x.dtype==torch.float32
    diff=(ref.double()-x.double()).abs()
    idx=int(diff.flatten().argmax())
    pos=[int(i) for i in torch.unravel_index(torch.tensor(idx),diff.shape)]
    bad=~(diff<=1.e-5+1.e-4*ref.double().abs())
    return dict(shape=list(x.shape),dtype=str(x.dtype),max_abs=diff.max().item(),mean_abs=diff.mean().item(),
        max_rel=(diff/ref.double().abs().clamp_min(1e-12)).max().item(),max_abs_index=pos,
        ref=ref.flatten()[idx].item(),actual=x.flatten()[idx].item(),outside=int(bad.sum()),
        ref_nan=int(ref.isnan().sum()),ref_inf=int(ref.isinf().sum()),actual_nan=int(x.isnan().sum()),actual_inf=int(x.isinf().sum()),
        nonzero=int(x.count_nonzero()),status='PASS' if not bad.any() and x.count_nonzero() and ref.count_nonzero() else 'FAIL')

def operator():
    from models.ops.functions.ms_deform_attn_func import MSDeformAttnFunction,ms_deform_attn_core_pytorch,MSDA
    assert MSDA is ext
    results={}
    for case in ['main','edge']:
        sh=torch.tensor([[3,5],[2,3]],dtype=torch.long)
        start=torch.tensor([0,15])
        v=torch.randn(1,21,2,8)
        sizes=sh.flip(1).view(1,1,1,2,1,2)
        xy=torch.rand(1,4,2,2,2,2)
        loc=((xy*(sizes-1)).floor()+.5+.18+.64*torch.rand_like(xy))/sizes
        if case=='edge':
            loc[0,0,0]=torch.tensor([[[-.02,.34],[.995,1.02]],[[.001,.96],[1.03,-.01]]])
        pix=loc*sizes-.5
        assert (pix-pix.round()).abs().min()>.001
        w=torch.randn(1,4,2,4).softmax(-1).view(1,4,2,2,2).detach()
        grad=torch.randn(1,4,16)
        packet=dict(im2col_step=64,value=v,spatial_shapes=sh,level_start_index=start,sampling_locations=loc,attention_weights=w,grad_output=grad)
        torch.save(packet,R/'evidence'/(case+'_inputs.pt'))
        def run(dev):
            vs,ls,ws=[x.clone().to(dev).contiguous().requires_grad_() for x in (v,loc,w)]
            assert ws.is_leaf
            if dev=='cpu':
                y=ms_deform_attn_core_pytorch(vs,sh,ls,ws)
            else:
                y=MSDeformAttnFunction.apply(vs,sh.to(dev),start.to(dev),ls,ws,64)
                torch.cuda.synchronize()
            assert tuple(y.shape)==(1,4,16)
            print(case,dev,'forward',tuple(y.shape),y.device,y.dtype,'finite',y.isfinite().all().item())
            y.backward(grad.to(dev))
            if dev!='cpu':torch.cuda.synchronize()
            data={}
            for k,x in zip(('output','value_grad','sampling_locations_grad','attention_weights_grad'),(y,vs.grad,ls.grad,ws.grad)):
                assert x is not None and x.device==torch.device(dev) and x.dtype==torch.float32
                data[k]=x.detach().cpu()
                print(case,dev,'backward' if k!='output' else 'forward',k,list(x.shape),'finite',x.isfinite().all().item(),'nonzero',x.count_nonzero().item())
            torch.save(data,R/'evidence'/(case+('_reference.pt' if dev=='cpu' else '_actual.pt')))
            return data
        cpu=run('cpu')
        with native(case):ppu=run(device)
        results[case]={k:stats(cpu[k],ppu[k]) for k in cpu}
        print(json.dumps(results[case]))
        (R/'numerical_comparison.json').write_text(json.dumps(results,indent=2))
    assert all(r['status']=='PASS' for case in results.values() for r in case.values())

def layer():
    from models.ops.modules import MSDeformAttn
    cfg=yaml.safe_load((root/'configs/train_uav_multiview_reid.yaml').read_text())
    c,h,l=[cfg[k] for k in ('HIDDEN_DIM','NUM_HEADS','NUM_FEATURE_LEVELS')]
    sh=torch.tensor([[6,8],[3,4],[2,2],[1,1]],device=device)
    start=torch.cat((sh.new_zeros(1),sh.prod(1).cumsum(0)[:-1]))
    s=int(sh.prod(1).sum())
    mask=torch.zeros(1,s,device=device,dtype=torch.bool)
    mask[:,7:48:8]=True
    for enc in (True,False):
        p=cfg['NUM_ENC_POINTS' if enc else 'NUM_DEC_POINTS']
        name='encoder' if enc else 'decoder'
        model=MSDeformAttn(d_model=c,n_heads=h,n_levels=l,n_points=p,sigmoid_attn=False,visualize=False).to(device)
        q=s if enc else 4
        src=torch.randn(1,s,c,device=device,requires_grad=True)
        query=src+torch.randn_like(src) if enc else torch.randn(1,q,c,device=device,requires_grad=True)
        ratios=torch.tensor([[[.875,1.],[1.,1.],[1.,1.],[1.,1.]]],device=device)
        if enc:
            parts=[]
            for j,(height,width) in enumerate(sh.tolist()):
                y,x=torch.meshgrid(torch.arange(height,device=device)+.5,torch.arange(width,device=device)+.5,indexing='ij')
                parts.append(torch.stack([x.flatten()/width,y.flatten()/height],-1)/ratios[0,j])
            ref=torch.cat(parts)[None,:,None]*ratios[:,None]
        else:
            assert cfg['USE_DAB']
            ref=(.2+.5*torch.rand(1,q,1,4,device=device))*ratios.repeat(1,1,2)[:,None]
        print(name,c,h,l,p,sh.tolist(),start.tolist(),ref.shape,mask.dtype,mask.sum().item())
        with native(name):
            y=model(query,ref,src,sh,start,mask)
            torch.cuda.synchronize()
            print('forward',y.shape,y.dtype,y.device)
            assert y.shape==(1,q,c) and y.isfinite().all() and y.device==device and y.dtype==torch.float32
            y.backward(torch.randn_like(y))
            torch.cuda.synchronize()
        assert src.grad.isfinite().all() and src.grad[mask].count_nonzero()==0
        for k,a in model.named_parameters():
            assert a.grad is not None and a.grad.isfinite().all()
            print(name,k,a.grad.norm().item())
        print(name,'PASS')
mode=sys.argv[1]
if mode=='op':operator()
elif mode=='layer':layer()
elif mode=='chain':
    for k in ['models.deformable_encoder','models.deformable_decoder','models.deformable_transformer','models.fusiontrack']:
        print('importing',k)
        print(importlib.import_module(k).__file__)
else:assert mode=='import'
