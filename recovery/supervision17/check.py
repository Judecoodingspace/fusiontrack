"""Standard library evidence replay. Fail closed on incomplete or inconsistent artifacts."""
import csv,io,sys,math,json
from pathlib import Path
from collections import Counter
from copy import deepcopy
base=Path(sys.argv[1] if len(sys.argv)>1 else 'experiments/17')
def get(v,name):
    return json.loads((base/v/(name+'.json')).read_text())
def eq(x,y):
    assert math.isfinite(x) and math.isfinite(y) and abs(x-y)<=1e-5+1e-4*abs(y),(x,y)
def cost(d):
    return sum(x*(5 if 'l1' in k else 2) for k,x in d.items())
def box(a,b):
    def corners(x):
        p,q,w,h=x
        return p-w/2,q-h/2,p+w/2,q+h/2
    s,t=corners(a),corners(b)
    inter=outer=1
    for i in range(2):
        inter*=max(0,min(s[i+2],t[i+2])-max(s[i],t[i]))
        outer*=max(s[i+2],t[i+2])-min(s[i],t[i])
    union=a[2]*a[3]+b[2]*b[3]-inter
    return sum(abs(x-y) for x,y in zip(a,b)),1-inter/union+(outer-union)/outer,inter/union

def verify_row(d,fix):
    g=d['gt'];ids=g['obj_ids'];n=len(ids)
    assert len(set(g['physical']))==n and all(g['det_valid']) and len(d['layers'])==6
    hc=d['input']['ids']
    if fix:
        want=[next((i for i,x in enumerate(ids) if x==h and x>=0 and g['id_valid'][i]
                     and ids.count(h)==hc.count(h)==1),-1) for h in hc]
        assert d['old']['matched_idx']==want
        assert d['new']['ids']==[ids[h] if g['id_valid'][h] else -1 for h in d['new']['matched_idx']]
    for i,w in enumerate(d['layers']):
        q,j=w['q'],w['final']
        assert i==w['layer']+1 and len(q)==len(set(q))==len(j)
        rows=[w['rows'][h] for h in w['subset']]
        assert sorted(rows)==w['rows']
        assert w['raw']==rows+([] if i==1 else d['old']['matched_idx'])
        if fix:
            assert w['raw']==j and sorted(h for h in j if h>=0)==list(range(n))
        if not i:assert j[:len(rows)]==d['new']['matched_idx']
        for a,b in zip(w['measured'],w['reference']):eq(a,b)
        assert len(w['hist'])==len(hc)
        for h,old,x,y,val in w['hist']:
            assert old==d['old']['ids'][h-300] and y==int(h not in q or j[q.index(h)]<0)
            p=1/(1+math.exp(-x))
            eq(val,-.75*p*p*math.log(1-p) if y else -.25*(1-p)**2*math.log(p))
        for f in w['focus']:
            h=q.index(f['q'])
            assert g['physical'][j[h]]==f['physical'] and j[h]==f['end'] and w['raw'][h]==f['raw']
            for target,terms in [('gt','used'),('expected','direct')]:
                for a,b in zip(box(f['pred'],f[target]),f[terms]):eq(a,b)
            if not i:
                track,idx=(d['new'],h) if f['q']<300 else (d['old'],f['q']-300)
                eq(track['iou'][idx],f['used'][2])
def verify_series(records,fix):
    for k,d in records.items():
        verify_row(d,fix)
        prev=records[k[:4]+'0'] if k.endswith('1') else None
        if prev and 'updated' in prev:assert d['input']==prev['updated']
        assert d['n']==([14] if k.startswith('c001') else [19])*(1+int(k[-1]))
        for j,name in enumerate(['box_l1_loss','box_giou_loss','label_focal_loss']):
            for pre,ls in [('',d['layers'][:1]),('aux_',d['layers'][1:])]:
                eq(d['loss'][pre+name],sum(l['reference'][j] for l in ls)+(prev['loss'][pre+name] if prev else 0))

cams=('c001','c002')
keys=[v+str(t) for v in cams for t in (0,1)]
def cells(records):
    res={}
    for k in keys:
        r=records[k]
        nums,loss=(r['n'],r['loss']) if isinstance(r,dict) else r[:2]
        res[k]=[nums[-1],cost(loss)]
    for v in cams:res[v+'1'][1]-=res[v+'0'][1]
    return res
def denominators(z):
    return [sum(z[k][0] for k in keys if k.startswith(v)) for v in cams]
def weights(z,op,o):
    a,b=denominators(z)
    if op=='G':return [1/max(1,a+b)]*4
    if op=='V':return [1/(2*max(1,d)) for d in (a,a,b,b)]
    v=cams[1 if o=='F' else 0]
    d=max(1,a if v==cams[0] else b)
    return [(1/d+(1/max(1,z[k][0]) if k[-1]=='0' else 0)) if k.startswith(v) else 0 for k in keys]
def verify(z,op,results,omega):
    w=.5*math.exp(-omega['omega1']);reg=.5*(omega['omega1']+omega['omega2'])
    count=2 if op=='P' else 1
    matrix=[]
    for o in 'FR':
        coeff=weights(z,op,o)
        track=sum(z[k][1]*a for k,a in zip(keys,coeff))
        def one(r,t):
            eq(r['track'],t)
            eq(r['objective'],w*t+count*reg)
            eq(r['log'],2*t if count==2 else r['objective'])
            assert len(r['calls'])==count
            eq(sum(x for x,y,s in r['calls']),t)
            for x,y,s in r['calls']:
                assert y==0
                eq(s,x*w+reg)
        r=results[o]
        one(r,track)
        for k,a in zip(keys,coeff):
            x=results[o+'+'+k]
            one(x,track+256*a)
            c=(x['track']-r['track'])/256
            b=(x['objective']-r['objective'])/256
            eq(c,a);eq(b,w*a)
            matrix.append([o,k,*z[k],a,c,b])
    if count==1:
        for k in ('track','objective','log'):eq(results['F'][k],results['R'][k])
    return matrix

def main(variants):
    f=io.StringIO()
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('variant mode path option order cell n S expected measured objective'.split())
    faults=[]
    for v in variants:
        load=lambda k:get(v,k)
        fix=v in ['D1','D3']
        opts=['G','V'] if v in ['D2','D3'] else ['P']
        guard=load('guard')
        assert guard['emptyGT']==0 and guard['missingGT']==guard['missingImage']=='rejected' and guard['mixed'][0][0]==3
        assert load('manifest')==json.loads(Path('experiments/16/manifest.json').read_text())
        cases=load('cases')
        for key,r in cases.items():verify_row(r,fix)
        if fix:
            assert 0 in cases['unique']['identity'] and 0 not in cases['cross']['identity']
            assert cases['cropped']['gt']['obj_ids'].count(0)==1 and 0 not in cases['cropped']['identity']
            for name in ['duplicate_history','sentinel','unique_to_duplicate','invalid_to_unique','gone']:
                assert set(cases[name]['old']['matched_idx'])=={-1}
            assert cases['unique_to_unique']['old']['matched_idx'][0]==0
            assert 0 not in cases['duplicate_to_unique']['old']['matched_idx']
        for m in ('A0','A1'):
            assert load(m)==json.loads(Path('experiments/16',m+'.json').read_text())
            state=load(m+'state')
            if len(opts)==2:
                for run in load(m+'independent').values():assert run['first']==run['second']
            om=state['omega']
            assert state['before']==state['after'] and not state['after'][2] and state['model'] and state['updater'] and not state['grad']
            for path in ('fixed','live','positive'):
                rows=load(m+path)
                verify_series(rows,fix)
                if v=='D0':
                    prev=json.loads(Path('experiments/16',m+'_match.json').read_text())
                    for k,r in rows.items():
                        a=prev['positive'+k[-1] if path=='positive' and k[:4]=='c002' else k]
                        assert r['loss']==a['prefix'] and r['old']==a['old'] and r['new']==a['new']
                        for w,old in zip(r['layers'],a['layers']):
                            assert w['q']==old['queries'] and w['final']==old['final']
                        if path=='live':assert r['prediction']['prediction']==a['meta']['prediction']
                for k,r in rows.items():
                    info=load(m)['records'][k]
                    assert r['gt']['physical']==info['lines'] and r['gt']['obj_ids']==info['ids']
                    assert r['gt']['id_valid']==[x>=0 and info['ids'].count(x)==1 for x in info['ids']]
                    assert r['gt']['parsed']==[i-1 for i in info['lines']]
                if 'D0' in variants:
                    assert state==get('D0',m+'state')
                    if path=='fixed':
                        for k,r in rows.items():
                            orig=get('D0',m+path)[k]
                            assert r['input']==orig['input']
                            for i,w in enumerate(r['layers']):
                                for field in ('loss_inputs','subset','q','rows'):assert w[field]==orig['layers'][i][field]
                            if k.startswith('c001'):assert r==orig
                if v in ('D2','D3') and ('D1' if fix else 'D0') in variants:
                    assert rows==get('D1' if fix else 'D0',m+path)
                if path=='positive':
                    z=rows['c0020']
                    assert z['new']['iou'][:2]==([1,1] if fix else [0,1])
                    assert (0 in z['updated']['ids'])!=fix
                errors=sum(a!=b for d in rows.values() for w in d['layers'] for a,b in zip(w['raw'],w['final']))
                if not fix and path!='positive':assert errors==10
                z=cells(rows)
                for op in opts:
                    results=load(m+'totals')[path][op]
                    for line in verify(z,op,results,om):writer.writerow([v,m,path,op,*line])
                    a=results['F']
                    print(v,m,path,op,errors,*[round(a[k],8) for k in ['track','objective','log']])
                    if op=='G' and v=='D3' and path=='fixed':
                        for name,wrong in [('omit',z['c0010'][1]*-1/66),('double',z['c0020'][1]/66),('divide',a['track']*(1/66-1))]:
                            fake=deepcopy(results)
                            fake['F']['track']+=wrong
                            try:verify(z,op,fake,om)
                            except AssertionError:faults.append([m,name])
                            else:raise AssertionError(name)
            if m=='A0':
                for i,l in enumerate(load('A0fixed')['c0020']['layers']):
                    sw=cases['swap']['layers'][i]
                    assert [(q['q'],q['expected']) for q in l['focus']]==[(q['q'],q['expected']) for q in sw['focus']]
        for name,r in load('edge').items():
            z=cells(r['cells'])
            for op in opts:
                for line in verify(z,op,r['totals'][op],om):writer.writerow([v,'A0',name,op,*line])
            if name=='both':
                for n,loss,main_loss in r['cells'].values():assert not sum(n) and main_loss[:2]==[0,0] and main_loss[2]>0
            if name in cams:
                assert abs(z[name+'0'][1]-cells(load('A0fixed'))[name+'0'][1])>.001
    if 'D3' in variants:assert len(faults)==6
    print('rejected',faults)
    if len(variants)==4:
        csvfile=base/'matrix.csv'
        if '--write' in sys.argv:csvfile.write_text(f.getvalue())
        else:assert csvfile.read_text()==f.getvalue()
if __name__=='__main__':
    main(['D0','D1','D2','D3'])
