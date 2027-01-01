from common import *
m=entry('P')['mask']
runs=js(pub/'run_records.json')['runs']
def split(g):
    a={str(i+1):x for i,x in enumerate(layers(g))}
    for k in ['weight','bias']:a['L5.'+k]=g['layers.4.linear1.'+k]
    for k in ['src','pos','in4']:
        a[k]=g[k]
        for reg,mask in [('valid',~m),('pad',m)]:a[k+'.'+reg]=g[k][mask]
    return a
refs={h:split(load(root/(h+'.pt'))['g']) for h in 'PFV'}
def add(u,v):
    # Combine sufficient statistics of disjoint parameter blocks.
    return {k:(max(u[k],v[k]) if k in ['max','maxrel'] else u[k]+v[k]) for k in u}
def raw(x,y):
    e=(x-y).abs()
    out=e>1e-5+1e-4*y.abs()
    return dict(n=x.numel(),changed=int((x!=y).sum()),outside=int(out.sum()),max=float(e.max()),
                maxrel=float((e/y.abs().clamp_min(1e-12)).max()),sse=float(e.flatten()@e.flatten()),
                ref2=float(y.flatten()@y.flatten())),out
def finish(a):
    err=a['sse']**.5
    return dict(n=a['n'],changed=a['changed'],outside=a['outside'],fraction=a['outside']/a['n'],
       linf=a['max'],maxrel=a['maxrel'],l2=err,relnorm=err/a['ref2']**.5 if a['ref2'] else None)
def emit(lab,r,d,k,u,v,w,t):
    for what,o in [('original',u),('receiver',v),('donor',w)]:
        results.append(dict(run=lab,receiver=r,donor=d,part=k,relation=what,**finish(o)))
    norm=(u['sse']*v['sse'])**.5
    remaining.append(dict(run=lab,part=k,original=u['outside'],residual=w['outside'],
        overlap=t['kept'],removed=u['outside']-t['kept'],new=w['outside']-t['kept'],
        recovery=1-(w['sse']/u['sse'])**.5 if u['sse'] else None,
        direction=t['dot']/norm if norm else None,
        fixed_P_old=t['origP'],fixed_P_residual=t['afterP'],fixed_P_remaining=t['bothP'],
        fixed_P_new=t['afterP']-t['bothP'],historical_remaining=t['history'],historical_new=t['afterP']-t['history']))
results=[];remaining=[]
oldsets={}
for d in 'PFV':
    oldsets[d]=layers(get(d)['grad'])
for label,record in runs.items():
    if not label.startswith('I'):continue
    r=record['group'];d=label[-1]
    assert record['same_receiver_forward'] and all(record[k]==runs[r][k] for k in ['loss','up','state','input_hashes'])
    assert all(t['u']*t['after']==t['d'] for t in record['gate_records'])
    obj=split(load(root/(label+'.pt')))
    sums=None
    for key,item in obj.items():
        a,b,x=[t.double() for t in (refs[r][key],refs[d][key],item)]
        y=refs['P'][key].double()
        u,orig=raw(a,b);v,_=raw(x,a);w,after=raw(x,b)
        old=(a-b).abs()>1e-5+1e-4*y.abs()
        now=(x-b).abs()>1e-5+1e-4*y.abs()
        t=dict(kept=int((orig&after).sum()),dot=float((x-a).flatten()@(b-a).flatten()),
            origP=int(old.sum()),afterP=int(now.sum()),bothP=int((old&now).sum()),history=0)
        if key.isdigit():
            j=int(key)-1
            prev=flag(oldsets[d if r=='P' else r][j],oldsets['P'][j])
            t['history']=int((prev&now).sum())
            sums=[u,v,w,t] if sums is None else [add(e,f) for e,f in zip(sums,[u,v,w,t])]
        emit(label,r,d,key,u,v,w,t)
        if not key.isdigit():
            remaining[-1]['historical_remaining']=remaining[-1]['historical_new']=None
    emit(label,r,d,'all',*sums)
    print(label,remaining[-1])
table('intervention_results.csv',results)
table('residual_analysis.csv',remaining)
