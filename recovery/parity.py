"""Compare upstream FFN on CPU with restored FFN on one PPU using identical data."""
import importlib.util
from test_ffn import FFN, torch, sys, Path, check
path=Path(sys.argv[1])/'models/ffn.py'
spec=importlib.util.spec_from_file_location('memotr_ffn',path)
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
torch.manual_seed(733)
assert torch.cuda.device_count()==1
cpu=source.FFN(256,2048,0.)
ppu=FFN(256,2048,0.).to('cuda:0')
print(ppu.load_state_dict(cpu.state_dict(),strict=True))
x=torch.randn(14,256,requires_grad=True)
weight=torch.randn_like(x)
def run(model,x):
    y=model(x)
    (y*weight.to(y.device)).mean().backward()
    return {'output':y.detach().cpu(),'input_grad':x.grad.cpu(),
            **{k:v.grad.cpu() for k,v in model.named_parameters()}}
a=run(cpu,x)
b=run(ppu,x.detach().to('cuda:0').requires_grad_())
assert a.keys()==b.keys()
for k in a:
    check(a[k]);check(b[k])
    print(k,'max_abs',float((a[k]-b[k]).abs().max()),'rel_L2',float((a[k]-b[k]).norm()/a[k].norm()))
