"""只读本轮自己生成的 CPU 张量记录，对比两端 eval 与输入。"""
import os,sys,csv
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import torch
assert torch.cuda.device_count()==0
root=Path(sys.argv[1])
with (root/'cross.csv').open('x') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['case','item','total','different','bad','maximum','l2'])
    for r in csv.DictReader((root/'cpu/shapes.csv').open()):
        a,b=[torch.load(root/d/'raw'/(r['case']+'.pt'),map_location='cpu',weights_only=True) for d in ('ppu','cpu')]
        for key in ['forward.queries','forward.query_mask']+(['output','grad'] if r['train']=='False' else []):
            if key not in b:continue
            x,y=a[key].double(),b[key].double()
            assert x.shape==y.shape and torch.isfinite(x+y).all()
            e=(x-y).abs()
            w.writerow([r['case'],key,y.numel(),int(e.count_nonzero()),int((e>1e-5+1e-4*y.abs()).sum()),float(e.max()),float(e.norm())])
