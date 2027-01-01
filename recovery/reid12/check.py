"""Public evidence checks. No torch."""
import csv,sys,collections,math
from pathlib import Path
base=Path(sys.argv[1])
def read(name):
    with (folder/(name+'.csv')).open() as f:return list(csv.DictReader(f))
for dev in ['cpu','ppu']:
    folder=base/dev/'a'
    rows=read('errata')
    old={r['case']:r['current_grad'] for r in csv.DictReader(open('experiments/11/'+dev+'/timeline.csv'))}
    assert old=={r['case']:r['old'] for r in rows}
    assert all(not int(r['bad']) and r['finite']=='True' for r in read('math'))
    raw={(r['case'],r['group']):r for r in read('readings')}
    bad=collections.Counter()
    for r in rows:
        k=r['case']
        o,c,t,rev=[raw[k,g] for g in ['G0','G1','G2','G3']]
        assert c['after_sha']==t['after_sha'] and t['after_kind']=='signal'
        affected=int(r['bad'])>0
        assert affected==(o['kind']=='signal')==(o['after_sha']!=t['after_sha'])
        if affected:
            bad[k.split('_')[-1]]+=1
            assert math.isclose(float(o['before']),float(r['l2']),abs_tol=1e-5,rel_tol=1e-4)
        assert r['raw_match']!='False'
    assert bad
    for r in read('recheck'):
        assert math.isclose(float(r['g']),float(r['single'])/int(r['n']),abs_tol=1e-5,rel_tol=1e-4)
    print(dev,len(rows),bad)
