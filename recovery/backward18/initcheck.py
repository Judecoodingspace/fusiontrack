"""Post-failure initialization-only diagnostic, no forward or state restoration."""
import sys
sys.path[:0]=['recovery/supervision16','recovery/forward13']
import run as b
from env13 import *
torch.set_grad_enabled(True)
assert b.dataset.copy8(out)==json.loads(Path('experiments/17/D3/manifest.json').read_text())
batch,_=b.dataset.load(out,train,'A0')
rows=[]
for i in range(8):
    m=model().train()
    hashes={k:fp(x) for k,x in m.named_parameters()}
    if i==0:first=hashes
    rows.append(dict(i=i,aggregate=sha(''.join(k+v for k,v in hashes.items()).encode()),
                     changes={k:v for k,v in hashes.items() if v!=first[k]}))
    del m
save('init',dict(first=first,repeats=rows))
