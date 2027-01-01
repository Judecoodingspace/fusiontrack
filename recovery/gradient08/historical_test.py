"""Compare the new interventions directly with both 06 gradient records."""
from common import *
out=[]
orig={h:get(h)['grad'] for h in 'PFV'}
for h in 'FV':
    p=layers(orig['P']); f=layers(orig[h])
    for r,d in [(h,'P'),('P',h)]:
        for run in ['I6all','I1' if d=='P' else 'I2']:
            lab=run+'_'+r+d
            g=load(root/(lab+'.pt'))
            for i,(a,b,x) in enumerate(zip(p,f,layers(g))):
                ref=a if d=='P' else b
                mis=flag(b,a)
                e=(x.double()-ref.double()).abs()
                residual=e>1e-5+1e-4*a.double().abs()
                out.append(dict(run=lab,layer=i+1,historical=int(mis.sum()),residual_fixed_P=int(residual.sum()),
                    remaining=int((residual&mis).sum()),new=int((residual&~mis).sum()),
                    outside_donor=int(flag(x,ref).sum()),linf=float(e.max()),l2=float(e.norm()),
                    sign_errors=int(((b>a)!=(x>a))[mis].sum()) if r=='P' else None))
            print(lab,sum(v['residual_fixed_P'] for v in out[-6:]),sum(v['remaining'] for v in out[-6:]))
table('historical_test.csv',out)
# Only the necessary states and two entrance tensors; no whole-network dump.
tr=load(old/'cpu/shared.pt')['tr']
enc={k[8:]:v.numpy() for k,v in tr.items() if k.startswith('encoder.')}
d=entry('P');c=entry('F')
np.savez(root/'minimal.npz',**enc,**{k:v.numpy() for k,v in d.items()},cpu_src=c['src'].numpy(),cpu_pos=c['pos'].numpy())
pack=root/'minimal.npz'
with np.load(pack) as x:
    assert all(np.array_equal(v,x[k]) for k,v in enc.items())
    assert all(np.array_equal(v.numpy(),x[k]) for k,v in d.items())
    assert np.array_equal(c['src'].numpy(),x['cpu_src']) and np.array_equal(c['pos'].numpy(),x['cpu_pos'])
dump('minimal.json',dict(name=pack.name,bytes=pack.stat().st_size,sha256=filehash(pack),state_tensors=len(enc),
      entries=list(d)+['cpu_src','cpu_pos']))
