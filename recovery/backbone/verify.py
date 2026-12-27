"""Read back local audit evidence, including mismatched batches."""
import os,sys,json
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
import torch
assert torch.cuda.device_count()==1 and 'PPU-ZW810E' in torch.cuda.get_device_name(0)
print('visible',torch.cuda.device_count(),torch.cuda.get_device_name(0))
p=Path(sys.argv[1])
def load(key):
    return torch.load(p/'raw'/(key+'.pt'),weights_only=True,map_location='cpu')
def info(tag):
    return json.loads((p/(tag+'.json')).read_text())
cpu,ppu=load('cpu'),load('ppu')
for k in ['images','masks','table']:
    assert torch.equal(cpu[k],ppu[k])
for dev,data in [('cpu',cpu),('ppu',ppu)]:
    hooks=info(dev+'_hooks')
    rows=info(dev+'_metrics')
    assert len(hooks)==33
    for h in hooks:
        assert h['size']==[len(h['ids'])] and h['out']==[len(h['ids']),256,*h['spatial']]
    for key in ['g01','g00']:
        a,b=data[key+'/all']
        assert torch.equal(a,b) and torch.equal(a,sum(data[f'{key}/{j}'][0] for j in range(3)))
    assert torch.equal(data['g01/all'][0][:2].sum(0),data['g00/all'][0][0])
    for j in range(3):
        assert torch.equal(data['batch0'][j][2],data['batch00'][j][2])
        assert not torch.equal(data['batch0'][j][2][1],data['batch01'][j][2][1])
        assert not torch.equal(data['batch01'][j][1][0],data['batch01'][j][1][1])
        assert not torch.equal(data['batch01'][j][0][0],data['batch01'][j][0][1])
        for n in ['base1','base2']:
            for t in data[n][j]:assert torch.isfinite(t).all()
    for case in ['batch01','batch10','batch00','batch0']:
        for i,v in enumerate([1,0] if case=='batch10' else [0,1] if case=='batch01' else [0,0]):
            for j in range(3):
                x=data[case][j][0][i].double()
                y=data[f's{i}v{v}'][j][0][0].double()
                n=int(((x-y).abs()>1e-5+1e-4*y.abs()).sum())
                assert n==next(z['outside'] for z in rows if z['test']==f'{case}/{i}/{j}/F')
    print(dev,'hooks, per-scale sums, repeated IDs, independent masks, batch errors verified')
print('B1 extra IDs:',[(a.shape,b.shape,c.shape) for a,b,c in load('extra')[-1]])
