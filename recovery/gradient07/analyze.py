"""Postprocess local records; only scalar diagnostics leave the run directory."""
import json,csv,sys
from pathlib import Path
import numpy as np
from reference import Oracle
root=Path(sys.argv[1])
pub=root/'public'
def read(label):
    with np.load(root/(label+'.npz')) as f:return dict(f)
def save(file,obj):
    (pub/file).write_text(json.dumps(obj,indent=1,allow_nan=False,
        default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
def table(file,rows):
    with file.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def bad(x,y):return abs(x-y)>1e-5+1e-4*abs(y)
def metric(x,y):
    x,y=np.asarray(x,dtype='d'),np.asarray(y,dtype='d')
    assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    e=abs(x-y);f=bad(x,y)
    def row(i):
        return [list(np.unravel_index(i,x.shape)),x.flat[i],y.flat[i],1e-5+1e-4*abs(y.flat[i])]
    return dict(n=x.size,shape=x.shape,changed=(x!=y).sum(),outside=f.sum(),
        peak=e.max(),mean=e.mean(),relative=(e/np.maximum(abs(y),1e-12)).max(),
        first=row(f.argmax()) if f.any() else None,worst=row(e.argmax()))
def compare(x,y):return {k:metric(x[k],y[k]) for k in x}
def coords(o):
    b,c,s=o.b,o.c,o.size
    i=b==b.round()
    f=np.floor(b)!=np.floor(c)
    m=b==-1
    edge=((b<=0)|(b>=s-1)).any(-1,keepdims=True)
    ok=((b>-1)&(b<s)&(c>-1)&(c<s)&(o.a>-1)&(o.a<s))
    same=(~f)&(np.floor(o.a)==np.floor(b))
    dist=np.minimum.reduce([abs(t-t.round()) for t in [b,c,o.a]])
    return dict(x=np.broadcast_to(np.array([True,False]),b.shape),y=np.broadcast_to(np.array([False,True]),b.shape),
        outer=edge,inner=~edge,axis_integer=i,either_integer=i.any(-1,keepdims=True),
        near_same=(~i)&(abs(b-b.round())<=1e-4)&~f,
        first_last=(b==0)|(b==s-1),support_edge=m|(b==s),
        outside=(b< -1)|(b>s),floor_changed=f,on_minus_one=m,intersection=f&m,
        union=f|m,only_floor=f&~m,only_minus=m&~f,neither=~(f|m),
        strict_smooth=(same&ok&(dist>0)).all(-1,keepdims=True),
        far=(same&ok&(dist>1e-4)).all(-1,keepdims=True))
def cross(pred,real):
    return dict(TP=(pred&real).sum(),FP=(pred&~real).sum(),FN=(~pred&real).sum(),TN=(~pred&~real).sum())
def raw(o,z,grad_p,grad_c,mask):
    return dict(loc=o.loc,ideal=o.a,native_sim=o.b,cpu_sim=o.c,size=o.size,axis_integer_distance=abs(o.b-o.b.round()),
      floor_B=np.floor(o.b),floor_C=np.floor(o.c),floor_A=np.floor(o.a),
      low_B=np.floor(o.b),high_B=np.floor(o.b)+1,low_C=np.floor(o.c),high_C=np.floor(o.c)+1,
      B_in=(o.b>-1)&(o.b<o.size),C_in=(o.c>=-1)&(o.c<o.size),
      **mask,ideal_g=z[0],native_g=z[1],cpu_g=z[2],ppu=grad_p,cpu=grad_c,failed=bad(grad_p,grad_c))
def analyze(label):
    d=list(read(label).values())
    o=Oracle(d)
    xp,xc=[read(label+'_'+m) for m in ('ppu','cpu')]
    result={'pair':compare(xp,xc)}
    for m,arr in [('ppu',xp),('cpu',xc)]:
        result[m+'_repeat']=compare(read(label+'_repeat_'+m),arr)
    p,r=[a['loc0'].astype('d') for a in (xp,xc)]
    obs=bad(p,r)
    if label!='control':
        h=list(read(label+'_old').values())
        result['capture']=metric(xp['out'],h[0])
        for arr,m,j in [(xp,'ppu',1),(xc,'cpu',2)]:
            result['vs06_'+m]=compare(arr,dict(zip(arr,h[j::2])))
        result['index_xor']=(obs^bad(h[5].astype('d'),h[6].astype('d'))).sum()
    a,b,c=o.predictions()
    if label=='B':
        left=o.calc(o.a,left=True)[0]
        np.save(root/'ideal_left.npy',left)
    pred=bad(b,c)
    ma=coords(o)
    np.savez_compressed(root/(label+'_coordinates.npz'),**raw(o,(a,b,c),p,r,ma))
    info=dict(matrix=cross(pred,obs),native_B=metric(p,b),cpu_C=metric(r,c),B_C=metric(b,c),
        residual=metric(p-r,b-c),sign_wrong=((np.sign(p-r)!=np.sign(b-c))&obs).sum())
    for name,z,strict,arr in [('B',o.b,True,xp),('C',o.c,False,xc)]:
        _,_,y,gw=o.calc(z,strict= strict)
        info[name+'_value']=metric(arr['value0'],o.value_gradient(z,strict))
        info[name+'_out']=metric(arr['out'],y)
        info[name+'_weight']=metric(arr['weight0'],gw)
    minus=ma['on_minus_one']
    floor=ma['floor_changed']
    signs=(np.sign(p)==np.sign(b))&(np.sign(r)==np.sign(c))
    explained=pred&obs&~bad(p,b)&~bad(r,c)&~bad(p-r,b-c)&(np.sign(p-r)==np.sign(b-c))
    info.update(side_sign_wrong=(~signs&obs).sum(),explained=explained.sum(),
        unexplained=(obs&~explained).sum(),peak_bad_residual=abs((p-r)-(b-c))[obs].max(initial=0),
        peak_distance=abs(o.b-o.b.round())[obs].max(initial=0))
    if obs.any():
        info['max_unexplained']=float(abs(p-r)[obs&~explained].max()) if (obs&~explained).any() else None
    for name in ('strict_smooth','far'):
        sel=np.broadcast_to(ma[name],a.shape)
        if sel.any():
            info[name]={k:metric(x[sel],a[sel]) for k,x in [('ppu',p),('cpu',r)]}
    for axis,sel in [('xy',np.ones_like(obs)),('x',ma['x']),('y',ma['y'])]:
        for k,flag in dict(all=True,**ma).items():
            s=sel&flag
            counts.append(dict(sample=label,axis=axis,kind=k,n=s.sum(),failed=(obs&s).sum(),
                           predicted=(pred&s).sum(),**cross(pred[s],obs[s])))
    if label=='B':
        info['mechanisms']={}
        typ=np.select([~explained,floor&minus,floor,minus],
                      ['unexplained','multi','floor','minus_one'],default='other')
        for k in ['unexplained','multi','floor','minus_one','other']:
            info['mechanisms'][k]=int(((typ==k)&obs).sum())
        info['minus_detail']={'both':(obs&minus&(o.c==-1)).sum(),
            'only_direct':(obs&minus&(o.c!=-1)).sum(),'exact_FP64':(obs&minus&(o.a==-1)).sum()}
        info['floor_detail']={'B_integer':(obs&floor&(o.b==o.b.round())).sum(),
            'C_integer':(obs&floor&(o.c==o.c.round())).sum()}
        info['gate_attribution']={}
        for subset,sel in [('floor',obs&floor),('minus',obs&minus)]:
            info['gate_attribution'][subset]=dict(
              no_strict=bad(o.calc(o.b)[0],c)[sel].sum(),
              at_same_B=bad(b,o.calc(o.b)[0])[sel].sum(),
              at_same_C=bad(o.calc(o.c,strict=True)[0],c)[sel].sum())
        # Conditional controls: same coordinates but remove strict gate, or impose it on C.
        unguard=o.calc(o.b)[0]
        guard=o.calc(o.c,strict=True)[0]
        info['counterfactual']=dict(B_without_gate_vs_C=bad(unguard,c).sum(),
            B_vs_C_with_gate=bad(b,guard).sum(),B_vs_B_without_gate=bad(b,unguard).sum())
        rows=[]; examples=[]
        for index in np.flatnonzero(obs|pred):
            ix=np.unravel_index(index,p.shape);iv=ix[:-1]
            rows.append(dict(zip(['batch','query','head','level','point','axis'],ix))|
              dict(flat=index,H=o.size[iv][1],W=o.size[iv][0],loc=float(o.loc[ix]),ideal=o.a[ix],direct=o.b[ix],
                   grid=o.c[ix],distance=abs(o.b[ix]-round(o.b[ix])),floor_B=int(np.floor(o.b[ix])),
                   floor_C=int(np.floor(o.c[ix])),other_B=o.b[iv][1-ix[-1]],other_C=o.c[iv][1-ix[-1]],
                   outer=int(np.broadcast_to(ma['outer'],p.shape)[ix]),floor_changed=int(floor[ix]),minus_one=int(minus[ix]),
                   ideal_grad=a[ix],B=b[ix],C=c[ix],ppu=p[ix],cpu=r[ix],residual=(p[ix]-r[ix])-(b[ix]-c[ix]),
                   observed=int(obs[ix]),predicted=int(pred[ix]),category=typ[ix],explained=int(explained[ix])))
        table(pub/'gradient_classification.csv',rows)
        clean=~(obs|pred)
        info['remaining']=dict(n=clean.sum(),max_margin_actual=(abs(p-r)-1e-5-1e-4*abs(r))[clean].max(),
            max_margin_prediction=(abs(b-c)-1e-5-1e-4*abs(c))[clean].max())
        refs=[('最大绝对差',int(abs(p-r).argmax()))]
        for title,cond in [('内部换格',obs&ma['inner']&floor),('负一边界',obs&minus),
            ('负一伴随舍入',obs&minus&(o.c!=-1)),('换格但未超差',~obs&floor),('两条件重叠未超差',~obs&floor&minus),('光滑正常',~obs&ma['far']),
            ('最大未解释',obs&~explained)]:
            if cond.any():refs.append((title,int(np.where(cond,abs(p-r),-1).argmax())))
        cases(o,p,r,b,c,refs)
        move(o,p,r)
    if label=='control':test_controls(o,p,r,b,c)
    return result,info

def cases(o,p,r,b,c,refs):
    text=['# 逐例重算','索引顺序为批、查询、头、层、点、轴。角值为每个邻点的 32 通道值与上游向量内积，依次为左上、右上、左下、右下，越界作零。横轴按 W·w·[(右上−左上)(1−dy)+(右下−左下)dy]，纵轴按 H·w·[(左下−左上)(1−dx)+(右下−右上)dx]。dx、dy 为像素小数部。B 门关闭时直接取零。']
    corners=[o.calc(t)[1] for t in (o.b,o.c)]
    for title,i in refs:
        ix=np.unravel_index(i,p.shape); v=ix[:-1]
        text.extend(['## '+title, f'索引 {[int(k) for k in ix]}，展平 {i}，宽高 {o.size[v].tolist()}，loc {o.loc[v].tolist()}，理想坐标 {o.a[v].tolist()}，权重 {float(o.w[v])}。'])
        for tag,z,values,g,real in zip('BC',(o.b,o.c),corners,(b,c),(p,r)):
            lo=np.floor(z[v]).astype(int)
            gate=tag=='C' or bool(((z[v]>-1)&(z[v]<o.size[v])).all())
            text.append(f'{tag} 坐标 {z[v].tolist()}，邻域起点 {lo.tolist()}，角值 {values[v].tolist()}，门开放 {gate}，预测 {g[ix]:.12g}，实测 {real[ix]:.12g}。')
    (pub/'representative_cases.md').write_text('\n\n'.join(text)+'\n')

def move(o,p,r):
    rows=[]
    for j,i in enumerate(json.loads((pub/'choices.json').read_text())):
        assert bad(p,r).flat[i]
        for k,step in enumerate([-1/64,1/64,3/8]):
            data=list(read('B').values())
            data[1].flat[i]=(round(o.a.flat[i])+step+.5)/o.size.flat[i]
            v=Oracle(data)
            # Local predictions evaluated separately from either device result.
            _,b,c=v.predictions()
            x,y=[float(read(f'move{j}_{k}_'+m)['loc0'].flat[i]) for m in ('ppu','cpu')]
            rows.append(dict(flat=i,offset=step,before=p.flat[i]-r.flat[i],loc=v.loc.flat[i],
             direct=v.b.flat[i],grid=v.c.flat[i],B=b.flat[i],C=c.flat[i],ppu=x,cpu=y,
             outside=int(bad(x,y)),model_error=int(bad(x,b.flat[i]) or bad(y,c.flat[i]))))
    table(pub/'intervention.csv',rows)

def test_controls(o,p,r,b,c):
    # A separate scalar evaluation of the weighted output, no analytic slopes.
    def sample(z,j,lev):
        H,W=o.size[0,j,0,lev,0,::-1]
        x,y=z
        t=0.
        for m in [int(np.floor(y)),int(np.floor(y))+1]:
            for n in [int(np.floor(x)),int(np.floor(x))+1]:
                if 0<=m<H and 0<=n<W:
                    idx=int(o.start[0,0,0,lev,0]+m*W+n)
                    t+=(1-abs(x-n))*(1-abs(y-m))*np.dot(o.u[0,j,0],o.v[0,idx,0])
        return t*o.w[0,j,0,lev,0]
    left=o.calc(o.a,left=True)[0]; right=o.calc(o.a)[0]
    smooth=[];boundary=[]
    for j,(lev,axis,tag) in enumerate(json.loads((root/'tags.json').read_text())):
        ix=(0,j,0,lev,0,axis)
        z=o.a[ix[:-1]]
        size=o.size[ix]
        dist=abs(z[axis]-round(z[axis]))
        knot=dist==0
        row=dict(query=j,level=lev,axis=axis,size=size,kind=tag,
          loc=float(o.loc[ix]),ideal=z[axis],exact=int(knot),direct=o.b[ix],grid=o.c[ix],
          floor_changed=int(np.floor(o.b[ix])!=np.floor(o.c[ix])),left=left[ix],right=right[ix],
          B=b[ix],C=c[ix],ppu=p[ix],cpu=r[ix],outside=int(bad(p[ix],r[ix])),
          model_error=int(bad(p[ix],b[ix]) or bad(r[ix],c[ix])),
          fd1_left='',fd1_right='',fd2_left='',fd2_right='',fd_error='')
        if knot or dist>2**-10:
            errors=[]
            for t,h in enumerate([2.**-10,2.**-14],1):
                shift=np.eye(2)[axis]*h
                lo,mid,hi=[sample(z+d,j,lev) for d in (-shift,0,shift)]
                l,q=((mid-lo)*size/h,(hi-mid)*size/h) if knot else ((hi-lo)*size/(2*h),)*2
                row[f'fd{t}_left']=l
                row[f'fd{t}_right']=q
                errors.extend([abs(l-left[ix]),abs(q-right[ix])])
            row['fd_error']=max(errors)
        (smooth if tag=='smooth' else boundary).append(row)
    table(pub/'smooth_controls.csv',smooth)
    table(pub/'boundary_controls.csv',boundary)
    return

counts=[];repro={};summary={}
for name in (['control','A','B','sensitive'] if sys.argv[2]=='all' else ['control']):
    repro[name],summary[name]=analyze(name)
    print(name,summary[name]['matrix'],summary[name]['explained'])
if 'B' in summary:
    repro['equal_AB']={k:bool(np.array_equal(x,y)) for k,x,y in zip(
        ['value','loc','weight','shape','start','up'],read('A').values(),read('B').values())}
save('reproduction.json',repro)
save('prediction_summary.json',summary)
table(pub/'coordinate_analysis.csv',counts)
