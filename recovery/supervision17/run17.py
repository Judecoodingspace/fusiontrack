import sys,math,copy,json
from pathlib import Path
sys.path.insert(0,'recovery/supervision16')
import run as base
from env13 import *
from models import original17,criterion
from data import rows17
from aggregate import extract
from collections import Counter
from run import cams,dataset,fields,snap,dc,stats,forward,TrackInstances,build_uncertainty_loss
variant=json.loads((out/'variant.json').read_text())['name']
fixed=variant in ['D1','D3']
joint=variant in ['D2','D3']
if joint:from models.clip17 import finish
legacy=extract(root,out)
def dump(k,d):
    (out/(k+'.json')).write_text(json.dumps(d,allow_nan=False,separators=(',',':')))
def init(b,orig=False):
    c=(original17 if orig else criterion).build(train)
    c.init_a_clip(b,256,1,device)
    return c
def track(tr):
    return dict(**fields(tr),query=fp(tr[0].query_embed),ref=fp(tr[0].ref_pts))
def meta(info):
    return {k:info[k].to(device).tolist() for k in ['physical','parsed','local','obj_ids','det_valid','id_valid','pair_valid','labels']}
def measure(c,p,tr,t,b,identity=False):
    raw=[];labels=[];actual=[]
    def trace(f,e,x):
        if e!='return':return
        a=f.f_code
        if a==c.matcher.forward.__code__:
            sub=f.f_locals['targets'][0]
            raw.append(([u.detach().clone().tolist() for u in x[0]],sub.boxes.clone().tolist()))
        elif a==c.get_loss_label.__code__:
            labels.append((float(x[0] if isinstance(x,tuple) else x),f.f_locals['gt_labels'].clone().tolist()))
        elif a==c.get_loss_box.__code__:
            actual.append(([u.clone().tolist() for u in f.f_locals['idx_to_gts_idx'][0]],list(map(float,x))))
    try:
        sys.setprofile(trace)
        z=c.process_single_frame(dc(p),dc(tr),t,get_true_id=identity)
    finally:sys.setprofile(None)
    f=b['infos'][0][t]
    gt=f['boxes'].tolist()
    m=meta(f)
    ids=m['obj_ids']
    prev=fields(z[0]);new=fields(z[1])
    d=dict(input=track(tr),old=prev,new=new,gt=m,n=c.n_gts.copy(),loss=snap(c),layers=[])
    if identity:d['identity']=z[3].tolist()
    assert len(labels)==len(raw)==len(actual)==6
    for i,o in enumerate([p]+p['aux_outputs']):
        (q,k),sub=raw[i]
        (u,j),a=actual[i]
        rows=[h for h in range(len(gt)) if i==1 or h not in prev['matched_idx']]
        assert sub==[gt[h] for h in rows] and q==u[:len(q)]
        direct=[rows[h] for h in k]+j[len(q):]
        pred=o['pred_bboxes'][0].tolist()
        logits=o['pred_logits'][0,:,0].tolist()
        assert not o['query_mask'].any()
        fl,y=labels[i]
        pos={idx for idx,h in zip(u,j) if h>=0}
        assert y==[int(h not in pos) for h in range(len(logits))]
        terms=[];focus=[]
        for uq,r,h in zip(u,direct,j):
            if h<0:continue
            terms.append(stats(pred[uq],gt[h]))
            if ids[r]==0 or r!=h or uq>=300 or (r<3 and ids[r] in [1000000,1000001]):
                focus.append(dict(q=uq,raw=r,end=h,physical=m['physical'][h],pred=pred[uq],gt=gt[h],
                                  expected=gt[r],used=terms[-1],direct=stats(pred[uq],gt[r])))
        focal=[];hist=[]
        for h,x in enumerate(logits):
            s=x if y[h] else -x
            val=(.75 if y[h] else .25)*math.log1p(math.exp(s))/(1+math.exp(-s))**2
            focal.append(val)
            if h>=300:hist.append([h,prev['ids'][h-300],x,y[h],val])
        ref=[sum(x[l] for x in terms) for l in (0,1)]+[sum(focal)]
        d['layers'].append(dict(layer=i-1,rows=rows,subset=k,q=u,final=j,raw=direct,focus=focus,
            measured=a+[fl],reference=ref,valid=len(y),hist=hist,loss_inputs=sha((fp(o['pred_bboxes'])+fp(o['pred_logits'])).encode())))
    return z[:3],d

def pipeline(batch,original=False,positive=False):
    criteria={v:init(batch[v],original) for v in cams}
    tracks={v:TrackInstances.init_tracks(batch[v],256,1,device,True) for v in cams}
    records={};saved={}
    seed()
    for t in range(2):
        for v in cams:
            key=v+str(t)
            tr=tracks[v]
            if t:assert tr is retained[v]
            p,info=forward(batch[v],t,tr,v)
            if positive and v=='c002' and t==0:
                p=dc(p)
                p['pred_bboxes'][0,:2]=batch[v]['infos'][0][0]['boxes'][:2].to(device)
                p['pred_logits'][0,:2]=8
            saved[v,t]=(p,dc(tr))
            if original:
                z=criteria[v].process_single_frame(dc(p),dc(tr),t)
            else:
                z,r=measure(criteria[v],p,tr,t,batch[v])
                r['prediction']=info
                records[key]=r
            tracks[v]=base.net.postprocess_single_frame(*z)
            if not original:records[key]['updated']=track(tracks[v])
        if not t:retained=tracks.copy()
    return saved,records,criteria

def replay(batch,saved):
    records={};cs={v:init(batch[v]) for v in cams}
    for t in range(2):
        for v in cams:
            _,r=measure(cs[v],*saved[v,t],t,batch[v])
            records[v+str(t)]=r
    return records,cs

def reduce(batch,cs,records,option,order=cams,bump=None):
    parts={v:copy.copy(cs[v]) for v in order}
    fn=build_uncertainty_loss(train).to(device)
    calls=[]
    fn.register_forward_hook(lambda m,x,y:calls.append([float(x[0]),float(x[1]),float(y[0])]))
    def play(v,c,t):
        r=records[v+str(t)]
        c.loss={k:torch.tensor(x,device=device) for k,x in r['loss'].items()}
        c.n_gts=r['n'].copy()
        if bump and v==bump[0] and t>=bump[1]:c.loss['box_giou_loss']+=128.
    if option=='P':
        env=dict(criterion=parts,all_view_batches=batch,num_frames=2,device=device,play=play,record=lambda *a:None,
                config=train,enable_reid_training=False,loss_view_dict={},uncertainty_loss_fn=fn,torch=torch)
        exec(legacy,env)
        y=float(env['clip_total_loss'])
        log=float(env['loss'])
        x=sum(a[0] for a in calls)
    else:
        for v,c in parts.items():
            if bump or len(records[v+'1']['loss'])==1:play(v,c,1)
            else:assert snap(c)==records[v+'1']['loss']
        x,y,log=finish(parts,option,fn)
        x,y,log=float(x),float(y),log['total']
    return dict(track=x,objective=y,log=log,calls=calls)

def metrics(batch,cs,records):
    return {op:{name+('+'+b[0]+str(b[1]) if b else ''):reduce(batch,cs,records,op,order,b)
        for name,order in [('F',cams),('R',cams[::-1])] for b in [None]+[(v,t) for v in cams for t in range(2)]}
        for op in (['G','V'] if joint else ['P'])}

def edit(b,action,t=0):
    a=dict(b,infos=[[dc(x) for x in b['infos'][0]]])
    f=a['infos'][0][t]
    n=len(f['labels'])
    if action in ('empty','swap'):
        perm=torch.arange(n)
        if action=='empty':perm=perm[:0]
        else:perm[[0,1]]=perm[[1,0]]
        for k in ('labels','boxes','obj_ids','area','parsed','physical','local','id_valid','pair_valid','det_valid'):f[k]=f[k][perm]
    if action=='width':
        f['boxes'][2,2]*=.8
        f['area'][2]*=.8
    ids=f['obj_ids']
    if action in ('unique','same','gone'):
        ids[1]=1000000
        if action=='same':
            f['boxes'][1]=f['boxes'][0]
            f['area'][1]=f['area'][0]
        if action=='gone':ids[0]=1000001
    if action=='triple':ids[2]=0
    if action=='negative':ids[:2]=-1
    if action not in ('swap','width'):
        f['id_valid'],f['pair_valid']=[torch.tensor(x,dtype=torch.bool) for x in rows17.flags(ids.tolist(),[])]
    return a

def diagnostics(batch,saved,positive):
    v='c002';b=batch[v]
    cases={}
    for k in ['swap','unique','same','triple','negative','empty']:
        a=edit(b,k)
        _,cases[k]=measure(init(a),*saved[v,0],0,a,True)
    # 真实原始历史布局，仅在控制组改历史身份与当帧身份。
    for case,kind,old in [('unique_to_duplicate','orig',[0]),('unique_to_unique','unique',[0]),
            ('duplicate_history','unique',[0,0]),('sentinel','negative',[-1,-1]),('gone','gone',[0]),
            ('invalid_to_unique','unique',[-1])]:
        a=edit(b,kind,1)
        p,tr=dc(saved[v,1])
        tr[0].ids.fill_(-1)
        tr[0].ids[:len(old)]=torch.tensor(old,device=device)
        z,cases[case]=measure(init(a),p,tr,1,a)
        cases[case]['updated']=track(base.net.postprocess_single_frame(*z))
    a=edit(b,'unique',1)
    _,cases['duplicate_to_unique']=measure(init(a),*positive[v,1],1,a)
    cases.update(crop_test(b,saved[v,0]))
    return cases

def boundary(batch,saved):
    result={}
    for key in ['first','second','one','both','c001','c002']:
        data=batch.copy()
        for v in cams:
            if key==v:data[v]=edit(data[v],'width')
            if key in ('first','second','both') or (key=='one' and v=='c002'):
                for t in ([0] if key=='first' else [1] if key=='second' else [0,1]):
                    data[v]=edit(data[v],'empty',t)
        records,cs=replay(data,saved)
        result[key]=dict(cells={k:[r['n'],r['loss'],r['layers'][0]['measured']] for k,r in records.items()},
                         totals=metrics(data,cs,records))
    for n in [(2,2),(2,3),(0,2),(2,0),(0,0)]:
        fake={}
        for v in cams:
            for t in (0,1):
                val=([2.,9.] if v==cams[0] else [5.,18.])[t]
                fake[v+str(t)]=dict(n=list(n[:t+1]),loss={'box_giou_loss':val/2})
        result[str(n)]=dict(cells=fake,totals=metrics(batch,cs,fake))
    return result

def crop_test(b,inputs):
    from data import uav_lazy as L,uav_transforms as T
    cfg=dict(train,DATA_ROOT=str(out),VIEW_POINT=2,SAMPLE_INTERVALS=[1])
    ds=L.MUAVMotLazy(cfg,'train',L.build_dataset2transform('val',cfg))
    path=out/'UAV_V/images/train/S10P1/c002/00000001.jpg'
    img,info=ds.get_single_frame(str(path))
    img,info=T.crop_mot(img,info,(35,1150,80,95))
    img,info=T.hflip(img,info)
    img,info=T.resize(img,info,160)
    box=info['boxes']
    info['boxes']=torch.cat([(box[:,:2]+box[:,2:])/2,box[:,2:]-box[:,:2]],1)/torch.tensor(img.size*2)
    a=dict(b,infos=[[info,b['infos'][0][1]]])
    _,r=measure(init(a),*inputs,0,a,True)
    edge=out/'edgefiles'
    edge.mkdir()
    empty=edge/'empty.txt'
    empty.touch()
    invalid=edge/'mixed.txt'
    invalid.write_text('\ninvalid\n0 7 .2 .3 .1 .2\n')
    assert rows17.parse(invalid)[0][0]==3
    events={}
    for case,image,label in [('missingImage',edge/'00000001.jpg',empty),('missingGT',path,edge/'absent.txt'),('emptyGT',path,empty)]:
        try:
            v=rows17.annotate(image,{'c002':{1:label}},[],dict(area=torch.empty(0)))
            events[case]=len(v['physical'])
        except FileNotFoundError:events[case]='rejected'
    events['mixed']=rows17.parse(invalid)
    events['cross']=rows17.flags([0,11],[0,0,11])
    # 一路单独唯一，对路同号两条，只在身份出口拒绝配对。
    a=edit(b,'unique')
    f=a['infos'][0][0]
    f['pair_valid']=torch.tensor(rows17.flags(f['obj_ids'].tolist(),[0,0])[1])
    _,cross=measure(init(a),*inputs,0,a,True)
    dump('guard',events)
    return dict(cropped=r,cross=cross)

def execute():
    dataset.copy8(out)
    for mode in ['A0','A1']:
        batch,_=dataset.load(out,train,mode)
        base.net=model().train()
        before=base.state()
        original,_,_=pipeline(batch,True)
        fixed_records,cs=replay(batch,original)
        dump(mode+'fixed',fixed_records)
        totals={'fixed':metrics(batch,cs,fixed_records)}
        assert before==base.state()
        for label in ('live','positive'):
            base.net=model().train()
            assert before==base.state()
            saved,recs,cs=pipeline(batch,positive=label=='positive')
            assert before==base.state()
            dump(mode+label,recs)
            totals[label]=metrics(batch,cs,recs)
            torch.save(saved,out/(mode+label+'.pt'))
        if joint:
            # 独立重建 V，不依赖同一对象重复调用来证明 G/V 一致。
            u={}
            for label in ('live','positive'):
                base.net=model().train()
                _,again,c2=pipeline(batch,positive=label=='positive')
                ref=json.loads((out/(mode+label+'.json')).read_text())
                u[label]=dict(first=sha(json.dumps(ref).encode()),second=sha(json.dumps(again).encode()))
                assert again==ref and base.state()==before
                independent=metrics(batch,c2,again)['V']
                assert independent==totals[label]['V']
                totals[label]['V']=independent
            dump(mode+'independent',u)
        dump(mode+'totals',totals)
        dump(mode+'state',dict(before=before,after=base.state(),model=base.net.training,updater=base.net.query_updater.training,
            grad=torch.is_grad_enabled(),omega=build_uncertainty_loss(train).get_weights()))
        if mode=='A0':
            dump('cases',diagnostics(batch,original,saved))
            dump('edge',boundary(batch,original))
        print(mode,variant,totals['fixed'].keys(),flush=True)
if __name__=='__main__':
    with torch.no_grad():execute()
