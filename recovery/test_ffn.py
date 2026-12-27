import sys
from pathlib import Path
import torch, torchvision, yaml
code=Path(__file__).resolve().parents[1]/'FusionTrack_code'
sys.path.insert(0,str(code))
from models.ffn import FFN
from models.query_updater import build
from structures.track_instances import TrackInstances

def check(x):
    assert x is not None and torch.isfinite(x).all().item()
    assert x.abs().max().item()>0
    return x.norm().item()

def backward(y,x,params):
    assert y.shape==x.shape and y.device==x.device
    check(y)
    (y*torch.randn_like(y)).mean().backward()
    norms={k:check(p.grad) for k,p in params}
    print('output',tuple(y.shape),'input_grad_norm',check(x.grad),'parameter_grad_norms',norms)

def run(device):
    print('torch',torch.__version__,'torchvision',torchvision.__version__,device)
    if device.type=='cuda':
        print('visible',torch.cuda.device_count(),'device',torch.cuda.get_device_name(0))
        assert torch.cuda.device_count()==1
    torch.manual_seed(733)
    cfg=yaml.safe_load((code/'configs/train_uav_multiview_reid.yaml').read_text())
    d,h,p=[cfg[k] for k in ('HIDDEN_DIM','FFN_DIM','DROPOUT')]
    print('config',d,h,p,cfg['USE_DAB'])
    f=FFN(d_model=d,d_ffn=h,dropout=p).to(device)
    print('keys',{k:tuple(v.shape) for k,v in f.state_dict().items()})
    for shape in [(14,d),(1,14,d)]:
        x=torch.randn(shape,device=device,requires_grad=True)
        f.zero_grad(set_to_none=True)
        backward(f(x),x,f.named_parameters())
    print('FFN PASS')
    q=build(cfg).to(device).eval()
    calls=[]
    def observe(name):
        def record(module,args,out):
            assert args[0].shape==out.shape==(14,d)
            check(args[0]);check(out)
            calls.append(name)
        return record
    for name in ('memory_ffn','query_feat_ffn'):
        obj=getattr(q,name)
        assert isinstance(obj,FFN)
        obj.register_forward_hook(observe(name))
    def tracks(n,start):
        t=TrackInstances(hidden_dim=d,use_dab=cfg['USE_DAB'])
        for key,val in vars(t).items():
            if isinstance(val,torch.Tensor):
                setattr(t,key,torch.zeros((n,*val.shape[1:]),dtype=val.dtype))
        t.ids=torch.arange(start,start+n)
        t.boxes.uniform_(.2,.6)
        t.logits.fill_(2.)
        for key in ('output_embed','query_embed','long_memory','last_output'):
            getattr(t,key).normal_()
        return t.to(device)
    old,new=tracks(10,0),tracks(4,10)
    x=old.output_embed.requires_grad_()
    y=q([old],[new],None)[0].query_embed
    print('hooks',calls)
    assert calls==['memory_ffn','query_feat_ffn'] and y.shape==(14,d)
    check(y)
    pars=[(k,v) for k,v in q.named_parameters() if k.startswith(('memory_ffn.','query_feat_ffn.'))]
    assert len(pars)==12
    backward(y[:10],x,pars)
    print('QueryUpdater PASS')
if __name__=='__main__':
    run(torch.device(sys.argv[1]))
