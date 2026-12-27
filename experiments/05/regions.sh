CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B - "$R/final" <<'PY'
import json,sys,torch,hashlib
from pathlib import Path
r=Path(sys.argv[1])
def load(d):
    p=r/d
    pool=torch.load(p/'pool.pt',weights_only=True,map_location='cpu')
    idx=json.loads((p/'refs.json').read_text())
    for h,v in pool.items():
        assert h==str(v.dtype)+str(list(v.shape))+hashlib.sha256(v.numpy().tobytes()).hexdigest()
    assert all(h is None or h in pool for row in idx.values() for h in row.values())
    state,x,m,*_=torch.load(p/'inputs.pt',weights_only=True,map_location='cpu')
    assert len(state)==266 and x.shape==(2,3,96,128)
    print(d,len(pool),len(idx),'all tensor references and hashes verified')
    return {g:{k:pool[h] for k,h in idx[f'T4/{g}/2/main/plain'].items() if k[0] in 'fpm'} for g in 'AB'}
cpu,ppu=load('cpu'),load('ppu')
print('group level tensor padded outside total max_abs')
for g in 'AB':
    for j in '012':
        for k in ['p'+j,'f'+j]:
            a,b=ppu[g][k].double(),cpu[g][k].double()
            for padded in [False,True]:
                mask=(cpu[g]['m'+j]==padded)[:,None].expand_as(a)
                d=(a-b).abs()[mask]
                print(g,j,k,padded,int((d>1e-5+1e-4*b[mask].abs()).sum()),d.numel(),float(d.max()))
PY
