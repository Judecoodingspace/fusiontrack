"""Run at repository root. Recompute public results without torch."""
import csv, hashlib, json, math, sys, tempfile
from pathlib import Path
import audit as a
e=Path(sys.argv[1] if len(sys.argv)>1 else 'experiments/14')
r=a.read(e/'registry.json')
s=a.read(a.old/'state.json')
assert len(s)==len(r)==637
assert sum(n for k,(kind,first,n) in r.items() if kind=='parameter' and k==first)==50357902
assert sum(v[0]=='buffer' for v in r.values())==212
assert all('query_reid' not in k for k in s)
assert {k for k,v in r.items() if k!=v[1]}=={k for k in s if k.startswith('bbox_embed.')}
assert all(s[k]==s[first] for k,(_,first,n) in r.items())
with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
    d=Path(tmp)
    (d/'registry.json').write_bytes((e/'registry.json').read_bytes())
    a.run(d)
    for f in d.iterdir():assert f.read_bytes()==(e/f.name).read_bytes(),f
t=a.read(e/'controls.json')
assert [k for k,v in t.items() if v['compatible']]==['self']
assert t['prefix']['prefixed']==t['prefix']['missing']==637 and t['extra']['extra']==1
for name in ['head','updater','view']:assert t[name]['missing']==1 and t[name]['incomplete']
for name in ['queries','class','rows']:assert len(t[name]['shape'])==1
assert len(t['alias']['conflicts'])==len(t['dtype']['dtype'])==1
rows=list(csv.DictReader((e/'decoder.csv').open()))
assert len(rows)==30
for row in rows:
    assert (row['accepted']=='True')==(row['case']=='correct' or row['N']=='0' and row['case']!='mask')
life=list(csv.reader((e/'thresholds.csv').open()))[1:]
assert len(life)==36
for s0,m,i,b,*observed in life:
    x=float(s0)
    live=int(m)!=30
    born=x>=.5 and float(i)<=.5
    show=x>.5 and int(b)>100
    assert observed==list(map(str,[live,born,live and x>.5,born and x>.5,live and show,born and show]))
heads=a.read(e/'heads.json')
assert all(v['weight']['zero'] and not v['weight']['in_zero'] and len(v['events'])==2 for v in heads.values())
assert heads['0']['events'][0]['sha']!=heads['0']['events'][1]['sha']
print('OK',len(r),len(t),len(rows),len(life),len(heads))
