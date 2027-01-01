from common import *
print(env())
manifest={k:h for h,k in (l.split('  ',1) for l in (old.parent/'SHA256SUMS').read_text().splitlines())}
files=['cpu/shared.pt','cpu/entry_pair_B.pt','ppu/entry_pair_B.pt','ppu/inputs.pt','ppu/hashes.json','ppu.stdout','cpu.stdout']
files+=['ppu/base_B_'+t+'.pt' for t in cases.values()]
records={}
for rel in files:
    prev=manifest['./full3/'+rel]
    for label,folder in [('original',old)]+[(x,volume/x) for x in ['full1','full2','full3']]:
        p=folder/rel
        r=records[label+'/'+rel]={'exists':p.is_file()}
        if p.is_file():
            r.update(size=p.stat().st_size,sha256=filehash(p),match_original=filehash(old/rel)==filehash(p) if label!='original' else True)
            if label=='original':
                r['historical']=prev
                assert r['sha256']==prev
dump('evidence_inventory.json',records)
def rows(name):
    with (arch/(name+'.csv')).open() as f:return list(csv.DictReader(f))
oldrep=rows('replay')
enc=rows('encoder_grads')
metrics=rows('ppu_metrics')
grads=rows('ppu_grads')
initial=js(arch/'initial.json')
net=load(old/'cpu/shared.pt')['tr']
for k,item in initial.items():assert digest(net['encoder.'+k])==item['sha256']
layout=js(arch/'ppu_layout.json')['pair/B']
native=js(arch/'native.json')
base=get('P')
m=base['raw']['mask']
assert layout['shapes']==base['raw']['shape'].tolist() and layout['starts']==base['raw']['start'].tolist()
out={}
for h,t in cases.items():
    tag='base_B_'+t
    a=get(h);g=a['grad'];r=a['raw']
    assert native[tag]['hits'] and len(native[tag]['events'])==12
    for k,v in entry(h).items():assert torch.equal(v,r[k]),(k,h)
    assert torch.equal(r['up'],u31(r['src'],m))
    assert all(torch.isfinite(g[k]).all() for k in g)
    gradrows=[s for s in grads if s['case']==tag and s['name'].startswith('layers.')]
    assert len(gradrows)==96 and all(abs(g[s['name']].double().norm().item()-float(s['norm']))<1e-7 for s in gradrows)
    summary=[int(flag(x,y).sum()) for x,y in zip(layers(g),layers(base['grad']))]
    if h!='P':
        assert summary==[int(s['outside']) for s in enc if s['case']==tag]
        for row in oldrep:
            if row['case']!=tag:continue
            j=int(row['layer'])-1
            signal=row['signal']; grad=signal.startswith('grad')
            key=signal.removeprefix('grad')+str(j)
            field='grad' if grad else 'raw'
            if key not in a[field]:continue
            sel=~m if row['region']=='valid' else m
            x,y=a[field][key][sel],base[field][key][sel]
            assert int(flag(x,y).sum())==int(row['outside']) and int((x!=y).sum())==int(row['changed'])
    print(tag,summary,sum(summary))
    out[h]=dict(layers=summary,total=sum(summary))
    if h=='F':
        for s in metrics:
            if s['name'].startswith('replay/base_B_all/param/'):
                k=s['name'].split('/')[-1]
                assert int(flag(g[k],base['grad'][k]).sum())==int(s['outside'])
        for name in ['weight','bias']:
            k='layers.4.linear1.'+name
            f=flag(g[k],base['grad'][k]);indices=f.nonzero()
            out[h][name]=dict(rows=indices[:,0].unique().tolist(),outside=len(indices),**{'metrics':stats(g[k],base['grad'][k])})
        for j in [0,4]:
            dif=flag(g[f'@input{j}'],base['grad'][f'@input{j}'])
            out[h][f'input{j+1}']=[dict(valid=int(d[~mask].sum()),queries=d[~mask].any(-1).nonzero().flatten().tolist(),flat=(d.any(-1)&~mask).nonzero().flatten().tolist()) for d,mask in zip(dif,m)]
        print(out[h]['weight'],out[h]['input5'])
dump('history.json',out)
