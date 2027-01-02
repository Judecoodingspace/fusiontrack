"""Run from repo root with python -B. No accelerator or third-party dependencies."""
import json, math, collections, csv, io, sys
from pathlib import Path
if not __debug__:raise SystemExit('Do not use -O')
E=Path('experiments/18')
def load(p):return json.loads(p.read_text())
def close(x,y):
    assert math.isfinite(x) and math.isfinite(y) and abs(x-y)<=1e-5+1e-4*abs(y),(x,y)
def walk(x):
    if isinstance(x,dict):
        for v in x.values():walk(v)
    if isinstance(x,list):
        for v in x:walk(v)
    if isinstance(x,float):assert math.isfinite(x)
    assert x!='bad'
def table(name,rows):
    buf=io.StringIO()
    csv.writer(buf,lineterminator='\n').writerows(rows)
    p=E/(name+'.csv')
    if '--emit' in sys.argv:p.write_text(buf.getvalue())
    else:assert p.read_text()==buf.getvalue()
runs=[['group','seconds','peak_bytes','T','L','native_forward','native_backward','exit']]
modules=[['group','module','tensors','frozen','None','zero','nonzero','nonfinite','L2','max']]
cells=[['group','cell','n','S64','dT_dS','dL_dS','class','bbox','decoder','encoder','backbone']]
cross=[['group','objective','value','target','status','norm','max','scope']]
keys=['c0010','c0011','c0020','c0021']
data={}
for f in sorted((E/'records').glob('*.json')):
    d=load(f);walk(d)
    data[f.stem]=d
    assert d['done'] and d['grad_enabled'] and d['training']==[True,True]
    assert d['before']==d['after']==next(iter(data.values()))['before']
    assert d['calls']==[[d['T'],0]] and d['log']==dict(track=d['T'],total=d['L'])
    assert all(x[3]=='cuda:0' for x in d['native'])
    n=sum(x[0]=='ms_deform_attn_backward' for x in d['native'])
    assert len(d['native'])-n==48
    runs.append([f.stem,d['seconds'],d['peak'],d['T'],d['L'],48,n,load(E/'exit.json')[f.stem]])
    assert runs[-1][-1]==0
    for v in ('c001','c002'):
        a,b=[d['cells'][v+i] for i in '01']
        for field in ('ids','query','ref'):assert a['updated'][field]==b['input'][field]
        assert bool(b['input']['live'])!=f.stem.endswith('cut')
def verify(s,dt,t,c):
    assert set(s)==set(dt)==set(c)
    close(sum(s[k]*c[k] for k in c),t)
    for k in c:close(dt[k],c[k])
for tag in ('A0G','A0V','A1G','A1V'):
    a,p,b=[data[tag+'-'+k] for k in ('natural','probe','cell')]
    assert a['cells']==p['cells']==b['cells']
    assert a['T']==p['T']==b['T'] and a['L']==p['L']==b['L']
    assert len(a['native'])==96
    ref=Path('experiments/17/D3')
    live=load(ref/(tag[:2]+'live.json'))
    total=load(ref/(tag[:2]+'totals.json'))['live'][tag[2]]['F']
    close(a['T'],total['track']);close(a['L'],total['objective'])
    w=a['omega'];e=math.exp(-w['omega1'])
    close(a['L'],(a['T']*e+w['omega1']+w['omega2'])/2)
    close(a['signed']['omega1'],(1-a['T']*e)/2);close(a['signed']['omega2'],.5)
    groups=collections.defaultdict(list)
    for name,x in a['grads'].items():groups[x[0]].append(x)
    for name,x in groups.items():
        h=collections.Counter(t[3] for t in x)
        modules.append([tag,name,len(x),sum(not t[2] for t in x),h['None'],h['zero'],h['nonzero'],h['bad'],math.hypot(*(t[4] for t in x)),max(t[5] for t in x)])
    for name in ['backbone','encoder','decoder','bbox','class_embed','task']+['feature_projs.'+str(i) for i in range(4)]:
        assert any(x[3]=='nonzero' for x in groups[name])
    S={};C={};dt={}
    for k,n in zip(keys,[14,14,19,19]):
        x=a['cells'][k];y=live[k]
        assert x['n']==y['n'] and x['n'][-1]==n
        assert x['prediction']==y['prediction']['prediction'] and x['ve'] is None
        assert all(y['gt'][i]==v for i,v in x['gt'].items())
        for t in ['input','updated']:
            for j in ['query','ref','ids']:assert x[t][j]==y[t][j]
        assert x['old']==y['old'] and x['new']==y['new']
        assert len(x['layers'])==6
        C[k]=1/(66 if tag[-1]=='G' else 4*n)
        S[k]=math.fsum(w*u for l in x['layers'] for w,u in zip((5,2,2),l['loss']))
        for i,(l,m) in enumerate(zip(x['layers'],y['layers'])):
            assert l['q']==m['q'] and l['final']==m['final'] and l['raw'][1]==m['subset']
            assert sorted(j for j in l['final'] if j>=0)==list(range(n))
            assert all(u and v!='NoneType' for u,v in l['links'])
            assert len(l['targets'])==m['valid']
            for q,tid,z,target,focal in m['hist']:
                assert target==l['targets'][q]
                close(l['history'][q-300],focal)
            for j,w in enumerate((5,2,2)):
                close(l['loss'][j],m['measured'][j])
                close(b['direct'][f'{k}/{i}/{j}']['signed'],w*C[k])
        dt[k]=p['probe']['T'][k]['signed']/2
        dl=p['probe']['L'][k]['signed']/2
        close(dl,e*C[k]/2)
        g=b['cell_grad'][k]['grad']
        close(S[k],b['cell_grad'][k]['S'])
        for name,r in g.items():
            if 'query_updater' not in name:assert r['all'][0]=='nonzero',(tag,k,name)
        cells.append([tag,k,n,S[k],dt[k],dl,*[x['all'][1] for name,x in g.items() if 'weight' in name and not ('updater' in name or 'projs' in name)]])
    verify(S,dt,a['T'],C)
    for fault in ('missing','repeat','stop'):
        s=S.copy();u=dt.copy();k=keys[0]
        if fault=='missing':s.pop(k)
        elif fault=='repeat':s[k]*=2;u[k]*=2
        else:u[k]=0
        try:verify(s,u,a['T'],C)
        except AssertionError:pass
        else:raise ValueError(fault)
    print(tag,'T64',sum(S[k]*C[k] for k in keys),'actual',a['T'],'L',a['L'],'omega',a['signed'])
for tag in ('cross','high'):
    a,b=[data['A0G-'+tag+i] for i in ('','cut')]
    assert a['T']==b['T'] and a['L']==b['L']
    if tag=='cross':assert a['cells']==data['A0G-natural']['cells']
    else:
        low=data['A0G-cross']
        assert low['selection']==a['selection']
        for k in keys:
            if k!='c0021':assert a['cells'][k]['layers']==low['cells'][k]['layers']
    for k,x in a['cells'].items():
        for field in ('layers','prediction','old','new','pos','scores'):assert x[field]==b['cells'][k][field]
    sel=a['chosen'];r=sel['r']
    assert not a['selection'][sel['j']][-1] and sel['pos']==(tag=='high')
    assert a['cells']['c0021']['old']['matched_idx'][r]==sel['next']
    if tag=='high':
        close(sel['score'],1/(1+math.exp(-8)))
        assert sel['after']==sel['feat']!=sel['before']
    else:assert sel['after']==sel['before']
    for name,y in a['cross'].items():
        assert y['loss']==b['cross'][name]['loss']
        for d in [a,b]:
            for target,z in d['cross'][name]['grad'].items():
                scope='row' if 'row' in z else 'all'
                cross.append([d['kind'],name,y['loss'],target,*z[scope],scope])
                if scope=='row' or 'updater' in target:
                    if d is b:assert z['all'][0]=='None'
        g=y['grad']
        assert g['query']['row'][0]=='nonzero'
        if name=='main':
            for t in ('feat','output'):assert g[t]['row'][0]==('nonzero' if tag=='high' else 'zero')
assert len(data)==16
for name,t in [('runs',runs),('modules',modules),('cells',cells),('cross',cross)]:table(name,t)
print('16 runs, 4 x 72 raw derivatives, 12 negative checks')
# Extra invariants of the selected causal pair and initialization recheck.
for d in data.values():
    assert d['before'][:2]==load(ref/(d['mode']+'state.json'))['before'][:2]
    assert d['threshold']==.5
    assert d['graph'][0][0] and d['graph'][1][0]
    assert all(len(c['pos'])==len(c['scores']) and c['pos']==[x>.5 for x in c['scores']] for c in d['cells'].values())
    if not d['kind'].startswith('high'):assert not any(any(x['pos']) for x in d['cells'].values())
a=data['A0G-cross'];b=data['A0G-high']
s=b['chosen'];r=s['r'];j=s['j'];u=b['cells']['c0020'];v=b['cells']['c0021']
assert u['keep'][j] and sum(u['keep'][:j])==r and v['input']['ids'][r]==s['tid']
for x,i in [(u,u['new']['matched_idx'][j]),(v,s['next'])]:
    assert x['gt']['obj_ids'][i]==s['tid']>=0 and x['gt']['id_valid'][i] and x['gt']['obj_ids'].count(s['tid'])==1
assert u['new']['iou'][j]>=.5 and u['layers'][0]['q'][j]==s['q']
assert u['new']==a['cells']['c0020']['new'] and u['pre']==a['cells']['c0020']['pre']
assert [i for i,(x,y) in enumerate(zip(u['scores'],a['cells']['c0020']['scores'])) if x!=y]==[r]
for x,z in zip(s['ref1'],s['box']):close(x,math.log(z/(1-z)))
for d in [a,b]:
    assert [l['targets'][300+r] for l in d['cells']['c0021']['layers']]==[0,1,0,0,0,0]
    assert d['cross']['main']['grad']['query_updater.query_feat_ffn.linear2.weight']['all'][0]==('zero' if d is a else 'nonzero')
    close(d['cross']['aux0']['loss'],sum(d['cells']['c0021']['layers'][1]['history']))
    close(d['cross']['main']['loss'],sum(x*y for x,y in zip(d['cells']['c0021']['layers'][0]['loss'],[5,2,2])))
f=load(E/'failures/A0V-probe.json');d=data['A0V-probe']
assert f['before']==f['after']!=d['before'] and f['done']
diff=max(abs(i-j) for k in keys for x,y in zip(f['cells'][k]['layers'],d['cells'][k]['layers']) for i,j in zip(x['loss'],y['loss']))
print('A0V first probe vs repeat max component delta',diff,'initial hashes',collections.Counter(x['aggregate'] for x in load(E/'init.json')['repeats']))
