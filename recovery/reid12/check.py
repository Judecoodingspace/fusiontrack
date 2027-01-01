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
if (base/'cpu/b').exists():
    for dev in ['cpu','ppu']:
        folder=base/dev/'b'
        states=read('states')
        effects=read('effects')
        attention=read('attention')
        assert sum(int(r['size']) for r in read('registry'))==789760
        folder=base/dev/'repeat'
        states+=read('states')
        effects+=read('effects')
        attention+=read('attention')
        def ref(key):return key.rsplit('_',1)[0]+'_M0'
        st={x['case']:x for x in states}
        assert len(st)==len(states)
        for name,r in st.items():
            o=st[ref(name)]
            assert o['reid']==r['reid'] and o['q']==r['q']
            cond=name.split('_')[-1]
            assert (r['state']==o['state'])==(cond in ['M0','M1','M4','M5','empty','short','prefix','decay','one'])
        assert len([r for r in states if r['case'].endswith('_M1')])==7
        import ast
        for r in attention:
            dt=ast.literal_eval(r['dt'])
            assert dt[0]==0 and len(dt)==len(ast.literal_eval(r['head0']))
            if len(dt)==1:assert ast.literal_eval(r['head0'])==[1.]
        n=collections.Counter()
        ix={(r['case'],r['mode'],r['train'],r['t']):r for r in effects}
        for r in effects:
            k=r['case']
            t=int(r['t'])
            c=k.split('_')[-1]
            o=ix[ref(k),r['mode'],r['train'],r['t']]
            eq=all(o[item]==r[item] for item in ['mask','input','output','normalized','params','current','losses'])
            if c in ['M1','M4','M5','prefix'] or r['mode']=='Rc' or (c in ['q','k','decay','one'] and t==1) or (c=='fixed' and t==3):
                assert eq,(k,t,r['mode'])
            if c in ['M2','M3','v','out','ffn','q','k','decay','one','fixed'] and r['mode']!='Rc':
                if (c in ['q','k','decay','one'] and t==1) or (c=='fixed' and t==3):continue
                assert int(r['y_bad'])>0,(k,t)
            n[c]+=1
        print(dev,len(effects),len(attention),n)
