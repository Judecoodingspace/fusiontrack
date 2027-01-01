"""CPU validation of historical drift, activation states, independent math and gate tests."""
from common import *
print(env())
runs=js(pub/'run_records.json')['runs']
def current(k):return load(root/(k+'.pt'))
data={k:current(k) for k in cases}
z=entry('P');mask=z['mask']
def place(b,q):
    lvl=int((z['start']<=q).sum())-1
    row,col=divmod(q-int(z['start'][lvl]),int(z['shape'][lvl,1]))
    return dict(batch=b,query=q,scale=lvl+1,row=row,col=col,padded=int(mask[b,q]),
        compressed=int((~mask[b,:q]).sum()) if not mask[b,q] else None)
def intersect(x,y):
    return dict(overlap=int((x&y).sum()),removed=int((x&~y).sum()),new=int((y&~x).sum()))
def cosine(x,y):
    a=x.flatten().double();b=y.flatten().double()
    t=float(a.norm()*b.norm())
    return float(a@b)/t if t else None
def param(g):
    return {k:v for k,v in g.items() if k.startswith('layers.')}
P=data['P'];p=P['t']
base=get('P')
repro={};activation=[];flips=[];detail=[];drift=[]
for name in ['plain','plain2']:
    plain=current(name)
    for k in ['y','loss','up']:
        assert torch.equal(plain['t'][k],p[k])
    for k,x in plain['g'].items():
        detail.append(dict(group=name,component=k,region='full',**stats(x,P['g'][k])))
for h,a in data.items():
    t,g=a['t'],a['g']
    oldrun=get(h);values=oldrun['raw']
    repro[h]=dict(loss=runs[h]['loss'],layers=[],history=[],same_forward=True)
    assert torch.equal(t['up'],values['up'])
    for k in ['input','mem','loc','weight']:
        for i in range(6):
            key=k+str(i)
            if not torch.equal(t[key],values[key]):repro[h]['same_forward']=False
            for region,m in [('valid',~mask),('pad',mask)]:
                for var in ([key,'g'+key] if k in ('mem','input') else [key]):
                    detail.append(dict(group=h,component=var,region=region,**stats(t[var][m],p[var][m])))
    for k,x in g.items():
        if k in ['src','pos']:
            for region,m in [('valid',~mask),('pad',mask)]:
                detail.append(dict(group=h,component=k,region=region,**stats(x[m],P['g'][k][m])))
        elif k.startswith('layers.'):
            detail.append(dict(group=h,component=k,region='full',**stats(x,P['g'][k])))
    for j,(x,y,x0,y0) in enumerate(zip(layers(g),layers(P['g']),layers(oldrun['grad']),layers(base['grad']))):
        s=stats(x,y);e=flag(x0,y0);a1=flag(x,y)
        repro[h]['layers'].append(s['outside']);repro[h]['history'].append(int(e.sum()))
        drift.append(dict(group=h,layer=j+1,previous=int(e.sum()),**intersect(e,a1),**s,
            against_old=int(flag(x,x0).sum()),max_old=float((x.double()-x0.double()).abs().max())))
        i=str(j)
        for region,sel in [('valid',~mask),('pad',mask)]:
            v=t['Z'+i][sel];w=p['Z'+i][sel];u=t['U'+i][sel]
            disagreement=(v>0)!=(w>0)
            d_bad=flag(t['D'+i][sel],p['D'+i][sel])
            activation.append(dict(group=h,layer=j+1,region=region,n=v.numel(),positive=int((v>0).sum()),
                negative=int((v<0).sum()),zero=int((v==0).sum()),up=int(((v>0)&(w<=0)).sum()),
                down=int(((v<=0)&(w>0)).sum()),flips=int(disagreement.sum()),near1e7=int((v.abs()<=1e-7).sum()),
                near1e6=int((v.abs()<=1e-6).sum()),near1e5=int((v.abs()<=1e-5).sum()),
                zero_upstream=int((u==0).sum()),unflipped_D_bad=int((d_bad&~disagreement).sum()),
                flipped_D_bad=int((d_bad&disagreement).sum()),U_bad=int(flag(u,p['U'+i][sel]).sum())))
            for k in ['X','Z','A','U','D','linear2','res1','res2','norm1','glinear2','gres1','gres2','gnorm1']:
                detail.append(dict(group=h,component=k+i,region=region,**stats(t[k+i][sel],p[k+i][sel])))
        for b,q,k in ((t['Z'+i]>0)!=(p['Z'+i]>0)).nonzero().tolist():
            r=dict(group=h,layer=j+1,**place(b,q),unit=k)
            for tag,o in [('P',p),('other',t)]:
                for sig in ['Z','A','U','D']:r[tag+'_'+sig]=float(o[sig+i][b,q,k])
            flips.append(r)
    print(h,repro[h])
dump('reproduction.json',repro)
table('layerwise_gradients.csv',drift)
table('detailed_metrics.csv',detail)
table('activation_summary.csv',activation)
table('activation_flips.csv',flips)

# CPU FP64 independent of autograd, all 6 layers for each relevant group.
verification=[];decomp=[];vectors=[];predict={}
def unpack(t,j):
    x,u,z,d=[t[k+str(j)].flatten(0,1).double() for k in ['X','U','Z','D']]
    m=(z>0).double()
    assert torch.equal(d,u*m)
    return x,u,m,u*m
def contributions(j,g):
    return [g[f'layers.{j}.linear1.'+k].double() for k in ['weight','bias']]
def record_parts(h,j,scope,parts,actual):
    approx=sum(parts)
    for name,a in zip(['mask','upstream','input','sum','residual'],parts+[approx,actual-approx]):
        decomp.append(dict(group=h,layer=j+1,scope=scope,term=name,l2=float(a.norm()),
             linf=float(a.abs().max()),cos=cosine(a,actual),actual_l2=float(actual.norm()),
             outside=int(flag(actual,a).sum()) if name=='sum' else None))
for j in range(6):
    x,u,m,d=unpack(p,j)
    for h in 'PFV':
        X,U,M,D=unpack(data[h]['t'],j)
        W,B=contributions(j,data[h]['g'])
        for key,actual,expected in [('weight',W,D.T@X),('bias',B,D.sum(0))]:
            verification.append(dict(group=h,layer=j+1,part=key,**stats(actual,expected)))
        if h=='P':continue
        w,b=contributions(j,P['g'])
        dw,db=W-w,B-b
        dm=(U+u)*.5*(M-m)
        du=(U-u)*.5*(M+m)
        assert torch.equal(dm+du,D-d)
        xbar=(X+x)*.5
        pw=[dm.T@xbar,du.T@xbar,((D+d)*.5).T@(X-x)]
        pb=[dm.sum(0),du.sum(0),torch.zeros_like(b)]
        record_parts(h,j,'weight',pw,dw)
        record_parts(h,j,'bias',pb,db)
        if j!=4:continue
        r=1150
        record_parts(h,j,'row1150',[a[r] for a in pw],dw[r])
        record_parts(h,j,'bias1150',[a[r] for a in pb],db[r])
        ix=(M[:,r]!=m[:,r]).nonzero().flatten()
        Wbad=flag(W,w)
        pred=predict[h]=dict(bias_change=float(db[r]),bias_indices=flag(B,b).nonzero().flatten().tolist(),
            weight_rows=Wbad.nonzero()[:,0].unique().tolist(),row_bad=int(Wbad[r].sum()),
            bias_components=[float(a[r]) for a in pb],mask_x_count=len(ix))
        if len(ix)!=1 or float(db[r])==0:continue
        ii=int(ix[0])
        pred.update(place(*divmod(ii,mask.shape[1])))
        for side,a in [('P',x),('other',X),('mean',xbar)]:
            fit=db[r]*a
            distances=(fit-dw[r]).norm(dim=1)
            top=distances.argsort()[:3]
            pred[side]=dict(metrics=stats(dw[r],fit[ii]),cos=cosine(dw[r],fit[ii]),
                X0=float(a[ii,0]),X123=float(a[ii,123]),sign_disagreement=int((dw[r].sign()!=fit[ii].sign()).sum()),
                nearest=[[int(i),float(distances[i])] for i in top])
        for k in range(256):
            vectors.append(dict(group=h,channel=k,xP=float(x[ii,k]),xOther=float(X[ii,k]),dB=float(db[r]),
                dW=float(dw[r,k]),changed=int(Wbad[r,k]),ratio=float(dw[r,k]/db[r]),
                predicted=float(db[r]*xbar[ii,k]),fit_residual=float(dw[r,k]-db[r]*xbar[ii,k]),
                mask=float(pw[0][r,k]),upstream=float(pw[1][r,k]),input=float(pw[2][r,k]),
                residual=float(dw[r,k]-sum(v[r,k] for v in pw))))
table('gradient_decomposition.csv',decomp)
table('candidate_1150.csv',vectors)
table('fp64.csv',verification)
dump('prediction_summary.json',predict)
