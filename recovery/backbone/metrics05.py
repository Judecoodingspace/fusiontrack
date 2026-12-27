"""FP32 acceptance metrics and optional CPU/PPU comparison on archived CPU tensors."""
import torch

metrics = []
def compare(name, a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    discrete = not a.is_floating_point()
    x,y = a.double(), b.double()
    diff = (x-y).abs()
    tol = torch.zeros_like(y) if discrete else 1e-5+1e-4*y.abs()
    bad = ~((diff <= tol) & x.isfinite() & y.isfinite())
    n = int(bad.sum())
    def loc(i):
        return dict(index=[int(z) for z in torch.unravel_index(torch.tensor(i),x.shape)] if x.ndim else [],
                    actual=float(x.flatten()[i]),ref=float(y.flatten()[i]),limit=float(tol.flatten()[i]))
    metrics.append(dict(name=name,shape=list(a.shape),dtype=str(a.dtype),outside=n,total=x.numel(),
        ratio=n/x.numel(),nan=int(x.isnan().sum()+y.isnan().sum()),inf=int(x.isinf().sum()+y.isinf().sum()),
        max_abs=float(diff.max()),mean_abs=float(diff.mean()),max_rel=float((diff/y.abs().clamp_min(1e-12)).max()),
        worst=loc(int(diff.argmax())),first=loc(int(bad.flatten().nonzero()[0])) if n else None,
        result='FAIL' if n else 'PASS'))


if __name__=='__main__':
    import json,sys
    from pathlib import Path
    run = Path(sys.argv[1])
    def read(d):
        return json.loads((d/'refs.json').read_text()),torch.load(d/'pool.pt',map_location='cpu',weights_only=True)
    cpu,a = read(run/'cpu')
    ppu,b = read(run/'ppu')
    assert (run/'cpu/state.json').read_bytes()==(run/'ppu/state.json').read_bytes()
    for group in ['A','B']:
        case = f'T4/{group}/2/main/plain'
        assert cpu[case+'/inputs']==ppu[case+'/inputs']
        assert cpu[case].keys()==ppu[case].keys()
        for k,h in cpu[case].items():
            other = ppu[case][k]
            assert (h is None)==(other is None)
            if h is not None:
                compare(case+'/'+k,b[other],a[h])
    (run/'cross.json').write_text(json.dumps(metrics))
    print('PPU vs CPU',len(metrics),sum(m['outside'] for m in metrics))
    sys.exit(int(any(m['outside'] for m in metrics)))
