"""Single clip per fresh process. No optimizer, no state loading."""
import sys,copy,math,time,traceback,collections
from pathlib import Path
sys.path[:0]=['recovery/supervision16','recovery/forward13']
import run as b
from env13 import *
from models import criterion as cc
from models.clip17 import finish
from models.loss.uncertainty_loss import build_uncertainty_loss
from models.ops.functions.ms_deform_attn_func import MSDA
torch.set_grad_enabled(True)
mode,opt,kind=sys.argv[3:6]
ref=Path('experiments/17/D3')
cut=kind.endswith('cut')
high=kind.startswith('high')
result=dict(mode=mode,opt=opt,kind=kind,cells={},native=[],selection=[],grad_enabled=torch.is_grad_enabled())
def flush():
    (out/'record.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':')))
def group(k):
    if 'bbox_embed' in k:return 'bbox'
    if k.startswith('feature_projs'):return '.'.join(k.split('.')[:2])
    if k.startswith('transformer.') and k.split('.')[1] in ('decoder','encoder'):return k.split('.')[1]
    return k.split('.')[0]
def summary(x):
    if x is None:return ['None',0,0]
    a=x.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(a).all():return ['bad',None,None]
    return ['nonzero' if a.any() else 'zero',float(np.sqrt((a*a).sum())),float(abs(a).max()) if a.size else 0]
def named(m):
    return list(m.named_parameters())
def state():
    return [sha(''.join(k+fp(x) for k,x in it).encode()) for m in [net,task] for it in (named(m),m.named_buffers())]
def module_stats():
    table={}
    for k,p in params.items():
        g=group(k)
        table[k]=[g,p.numel(),p.requires_grad,*summary(p.grad)]
    return table
def link(t):
    return [t.requires_grad,type(t.grad_fn).__name__]
def snap(tr):
    a=tr[0]
    return dict(ids=a.ids.tolist(),query=fp(a.query_embed),ref=fp(a.ref_pts),
        live=[k for k,x in vars(a).items() if torch.is_tensor(x) and x.requires_grad])
def observe(f,e,x):
    if e!='return':return
    code=f.f_code
    if code==cc.ClipCriterion.get_loss_box.__code__:
        capture['box'].append(x)
        capture['idx'].append([u.detach().clone().tolist() for u in f.f_locals['idx_to_gts_idx'][0]])
    elif code==cc.ClipCriterion.get_loss_label.__code__:
        capture['label'].append(x)
        capture['y'].append(f.f_locals['gt_labels'].detach().clone().tolist())
    elif code==cc.sigmoid_focal_loss.__code__:
        capture['terms'].append(f.f_locals['loss'])
    elif code==cc.HungarianMatcher.forward.__code__:
        capture['raw'].append([u.detach().clone().tolist() for u in x[0]])
    elif code==net.query_updater.update_tracks_embedding.__code__:
        capture['feat']=f.f_locals['query_feat']
        capture['pos']=f.f_locals['is_pos'].tolist()
        capture['scores']=f.f_locals['scores'].tolist()
    elif code==net.query_updater.select_active_tracks.__code__:
        capture['pre']=snap(x)
        capture['pre_t']=[a.detach().clone() for a in (x[0].query_embed,x[0].ref_pts)]
        capture['keep']=f.f_locals['keep_idxes'].tolist()
def select(z,info,key):
    a=z[1][0]; gt=info['gt']
    later=batch['c002']['infos'][0][1]
    pool=[]
    for j,(idx,tid,iou) in enumerate(zip(a.matched_idx.tolist(),a.ids.tolist(),a.iou.tolist())):
        row=gt['physical'][idx]
        score=float(a.logits[j,0].sigmoid().detach())
        reason=[]
        if tid<0 or not gt['id_valid'][idx] or gt['obj_ids'].count(tid)!=1:reason.append('current')
        js=[l for l,y in enumerate(later['obj_ids'].tolist()) if y==tid and later['id_valid'][l]]
        if len(js)!=1:reason.append('next')
        if iou<.5:reason.append('iou')
        if score>net.query_updater.update_threshold:reason.append('already')
        q=info['layers'][0]['q'][j]
        result['selection'].append([j,row,q,tid,score,iou,reason])
        if not reason:pool.append((tid!=95,row,q,j,tid,js[0]))
    if not pool:
        assert not high
        return z
    _,row,q,j,tid,sub=min(pool)
    result['chosen']=dict(j=j,line=row,q=q,tid=tid,next=sub)
    if high:
        alt=copy.copy(a)
        mask=torch.arange(len(a),device=a.logits.device)==j
        alt.logits=torch.where(mask[:,None],8.,a.logits)
        assert all(getattr(alt,k) is x for k,x in vars(a).items() if k!='logits')
        assert torch.equal(a.logits[~mask],alt.logits[~mask])
        return z[0],[alt],z[2]
    return z
def step(v,t):
    global capture
    key=v+str(t)
    c=cs[v]
    f=batch[v]['infos'][0][t]
    tr=tracks[v]
    if t:assert tr is sent[v]
    entry=snap(tr)
    p,meta=b.forward(batch[v],t,tr,v)
    capture=collections.defaultdict(list)
    sys.setprofile(observe)
    try:z=c.process_single_frame(p,tr,t)
    finally:sys.setprofile(None)
    gt={k:f[k].tolist() for k in ['physical','id_valid','obj_ids','det_valid','pair_valid']}
    info=dict(gt=gt,input=entry,shape=meta['shape'],ve=meta['view_ids'],prediction=meta['prediction'],
        old=b.fields(z[0]),new=b.fields(z[1]),layers=[],n=c.n_gts.copy())
    assert len(capture['box'])==len(capture['label'])==len(capture['raw'])==6
    pieces=[]
    for i,o in enumerate([p]+p['aux_outputs']):
        a,h=capture['box'][i];l=capture['label'][i]
        q,g=capture['idx'][i]
        assert not o['query_mask'].any()
        pairs=[q,g]
        assert all(u.requires_grad and u.grad_fn for u in (a,h,l,o['pred_logits'],o['pred_bboxes']))
        pieces.append((a,h,l))
        info['layers'].append(dict(q=q,final=g,raw=capture['raw'][i],loss=[float(x.detach()) for x in (a,h,l)],
            targets=capture['y'][i],links=list(map(link,[a,h,l,o['pred_logits'],o['pred_bboxes']])),
            history=capture['terms'][i].detach()[300:].flatten().tolist()))
    if key=='c0020':z=select(z,info,key)
    sys.setprofile(observe)
    try:updated=net.postprocess_single_frame(*z)
    finally:sys.setprofile(None)
    info.update(pre=capture['pre'],keep=capture['keep'],scores=capture['scores'],pos=capture['pos'],updated=snap(updated))
    cache[key]=dict(p=p,parts=pieces,terms=capture['terms'],feat=capture['feat'],hist=updated[0])
    if key=='c0020' and 'chosen' in result:
        sel=result['chosen']
        j=sel['j']
        assert info['keep'][j]
        r=sum(info['keep'][:j])
        sel['r']=r
        a=updated[0]
        assert int(a.ids[r])==sel['tid']
        sel.update(score=info['scores'][r],pos=info['pos'][r],before=fp(capture['pre_t'][0][r]),
            after=fp(a.query_embed[r]),feat=fp(capture['feat'][r]),ref0=capture['pre_t'][1][r].tolist(),
            ref1=a.ref_pts[r].detach().tolist(),box=a.boxes[r].detach().tolist())
    if t==0:
        if cut:
            a=copy.copy(updated[0])
            for k,x in vars(a).items():
                if torch.is_tensor(x) and x.requires_grad:setattr(a,k,x.detach())
            updated=[a]
        sent[v]=updated
        tracks[v]=updated
    result['cells'][key]=info
    print('cell',key,'GT',c.n_gts,'hist',len(entry['ids']),flush=True)

def main():
    global net,task,params,batch,tracks,cs,sent,cache
    assert (out/'variant.json').read_bytes()==(ref/'variant.json').read_bytes()
    assert b.dataset.copy8(out)==json.loads((ref/'manifest.json').read_text())
    batch,_=b.dataset.load(out,train,mode)
    assert json.loads((out/(mode+'.json')).read_text())==json.loads((ref/(mode+'.json')).read_text())
    b.net=net=model().train()
    task=build_uncertainty_loss(train).to(device)
    params=dict(named(net)+[('task.'+k,x) for k,x in named(task)])
    assert len(params)==len(set(map(id,params.values())))
    net.zero_grad(set_to_none=True);task.zero_grad(set_to_none=True)
    assert all(x.grad is None for x in params.values())
    result.update(before=state(),training=[net.training,net.query_updater.training],omega=task.get_weights(),
        threshold=net.query_updater.update_threshold,imports={m.__name__:str(Path(m.__file__).relative_to(root)) for m in list(sys.modules.values())
            if getattr(m,'__file__',None) and str(m.__file__).startswith(str(root)+'/')})
    assert MSDA is native and inspect.isbuiltin(native.ms_deform_attn_backward)
    for name in ['ms_deform_attn_forward','ms_deform_attn_backward']:
        def counter(*a,fn=getattr(native,name),name=name):
            y=fn(*a)
            result['native'].append([name,list(a[0].shape),list(a[3].shape),str(a[0].device)])
            return y
        setattr(native,name,counter)
    calls=[]
    task.register_forward_hook(lambda m,x,y:calls.append([float(i.detach()) for i in x]))
    seed()
    cs={v:b.fresh(batch[v]) for v in b.cams}
    tracks={v: b.TrackInstances.init_tracks(batch[v],256,1,device,True) for v in b.cams}
    sent={};cache={}
    if kind=='probe':
        from diag import insert
        insert(cs,result,device)
    for t in range(2):
        for v in b.cams:step(v,t)
    T,L,log=finish(cs,opt,task)
    result.update(T=float(T.detach()),L=float(L.detach()),log=log,calls=calls,graph=[link(T),link(L)])
    flush()
    if kind=='natural':
        L.backward()
        result['grads']=module_stats()
        result['signed']={k:float(p.grad) if p.grad is not None else None for k,p in named(task)}
    else:
        from diag import diagnose
        diagnose(globals(),T,L)
    result['done']=True
if __name__=='__main__':
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:main()
    except Exception:
        result['failure']=traceback.format_exc()
        raise
    finally:
        if 'before' in result:result.update(after=state())
        result.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
        flush()
        print('done',result.get('T'),result.get('L'),result.get('done'),result['peak'])
