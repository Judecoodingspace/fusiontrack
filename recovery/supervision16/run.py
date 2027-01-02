import sys,copy,math
sys.path.insert(0,'recovery/forward13')
from env13 import *
import dataset
from models.criterion import build
from structures.track_instances import TrackInstances
from utils.view_ids import train_view_ids
from utils.nested_tensor import tensor_list_to_nested_tensor
from models.loss.uncertainty_loss import build_uncertainty_loss

cams=dataset.cams
dc=copy.deepcopy
def fresh(b):
    c=build(train)
    c.init_a_clip(b,256,1,device)
    return c
def snap(c):
    return {k:x.detach().clone().item() for k,x in c.loss.items()}
def fields(tr):
    a=tr[0]
    return {k:getattr(a,k).tolist() for k in ('ids','matched_idx','iou')}
def stats(x,y):
    area=x[2]*x[3]+y[2]*y[3]
    span=[]
    for i in range(2):
        lo,hi=zip(*[(a[i]-a[i+2]/2,a[i]+a[i+2]/2) for a in [x,y]])
        span.append((max(0,min(hi)-max(lo)),max(hi)-min(lo)))
    inter=span[0][0]*span[1][0]
    union=area-inter
    iou=inter/union
    return [sum(abs(u-v) for u,v in zip(x,y)),2-iou-union/(span[0][1]*span[1][1]),iou]

def observe(c,res,tr,t):
    raw=[];ends=[];foc=[]
    def trace(f,e,x):
        if e!='return':return
        code=f.f_code
        if code==c.matcher.forward.__code__:
            targets=f.f_locals['targets'][0]
            raw.append(([u.detach().clone().tolist() for u in x[0]],targets.boxes.detach().clone().tolist(),
                         f.f_locals['C'][0].detach().clone().tolist()))
        elif code==c.get_loss_box.__code__:
            ends.append(([u.detach().clone().tolist() for u in f.f_locals['idx_to_gts_idx'][0]],[float(u) for u in x]))
        elif code==c.get_loss_label.__code__:foc.append(float(x))
    try:
        sys.setprofile(trace)
        z=c.process_single_frame(dc(res),dc(tr),t)
    finally:sys.setprofile(None)
    gt=c.gt_trackinstances_list[t][0]
    boxes=gt.boxes.tolist()
    ids=gt.ids.tolist()
    assert len(raw)==len(ends)==len(foc)==6 and not gt.labels.any()
    layers=[]
    for i,o in enumerate([res]+res['aux_outputs']):
        (p,k),sub,cost=raw[i]
        rows=[boxes.index(b) for b in sub]
        assert len(set(rows))==len(rows) and len(set(map(tuple,boxes)))==len(boxes)
        (q,g),actual=ends[i]
        assert q[:len(p)]==p
        direct=[rows[x] for x in k]+g[len(p):]
        pred=o['pred_bboxes'][0].tolist()
        logits=o['pred_logits'][0,:,0].tolist()
        valid=int((~o['query_mask'][0]).sum())
        def ref(indices):
            terms=[stats(pred[u],boxes[v]) for u,v in zip(q,indices) if v>=0]
            pos={u for u,v in zip(q,indices) if v>=0}
            fl=0
            for j,a in enumerate(logits[:valid]):
                sign=-a if j in pos else a
                fl+=(.25 if j in pos else .75)*math.log1p(math.exp(sign))/(1+math.exp(-sign))**2
            return [sum(s[d] for s in terms) for d in (0,1)]+[fl]
        focus=[]
        for u,a,b in zip(q,direct,g):
            if a>=0 and (ids[a]==0 or a!=b):
                focus.append(dict(query=u,row=a,final=b,pred=pred[u],direct=stats(pred[u],boxes[a]),used=stats(pred[u],boxes[b])))
        pairs=[(u,j) for u,j in zip(p,k) if ids[rows[j]]==0]
        margin=None
        if len(pairs)==2:
            (a,h),(b,l)=pairs
            margin=cost[a][l]+cost[b][h]-cost[a][h]-cost[b][l]
        layers.append(dict(swap_cost_delta=margin,layer=i-1,subset=rows,hungarian=k,queries=q,direct=direct,final=g,focus=focus,
            actual=actual+[foc[i]],by_row=ref(direct),by_final=ref(g),valid=valid,
            errors=sum(a!=b for a,b in zip(direct,g)),geometry=sha(str([(u,boxes[v]) for u,v in zip(q,direct) if v>=0]).encode())))
    return z,dict(layers=layers,gt_ids=ids,old=fields(z[0]),new=fields(z[1]),prefix=snap(c),n=c.n_gts.copy())

def change(b,kind):
    a=dict(b,infos=[[dict(x) for x in b['infos'][0]]])
    f=a['infos'][0][0]
    if kind=='width':
        f['boxes']=f['boxes'].clone()
        f['boxes'][2,2]*=.8
    else:
        j,k=(f['obj_ids']==0).nonzero().flatten().tolist()
        if kind=='swap':
            for key in ['obj_ids','boxes','labels','area']:
                f[key]=f[key].clone()
                f[key][[j,k]]=f[key][[k,j]]
        else:
            assert kind=='unique'
            f['obj_ids']=f['obj_ids'].clone()
            f['obj_ids'][k]=1000000
    return a

def state():
    return [sha(''.join(k+fp(x) for k,x in xs).encode()) for xs in (net.named_parameters(),net.named_buffers())]+[sum(p.grad is not None for p in net.parameters())]

def forward(b,t,tr,v):
    frame=tensor_list_to_nested_tensor([b['imgs'][0][t]]).to(device)
    vid=train_view_ids(train,net.backbone,frame,b,v,t)
    pred=net(frame=frame,tracks=tr,view_ids=vid)
    meta=dict(shape=list(frame.tensors.shape),view_ids=None if vid is None else vid.tolist(),
        input=fields(tr),query=fp(tr[0].query_embed),prediction=[fp(x['pred_bboxes'])+fp(x['pred_logits']) for x in [pred]+pred['aux_outputs']])
    return pred,meta

@torch.no_grad()
def run(mode):
    batch,_=dataset.load(out,train,mode)
    seed()
    C={v:fresh(batch[v]) for v in cams}
    control={v:fresh(batch[v]) for v in cams}
    tracks={v:TrackInstances.init_tracks(batch[v],256,1,device,True) for v in cams}
    records={};saved={}
    for t in range(2):
        for v in cams:
            key=v+str(t)
            tr=tracks[v]
            pred,meta=forward(batch[v],t,tr,v)
            saved[v,t]=(pred,dc(tr))
            z,r=observe(C[v],pred,tr,t)
            plain=control[v].process_single_frame(dc(pred),dc(tr),t)
            r['repeat']=snap(control[v])==snap(C[v]) and all(fields(plain[j])==fields(z[j]) for j in [0,1])
            tracks[v]=net.postprocess_single_frame(*z)
            r.update(meta=meta,updated=fields(tracks[v]),next_query=fp(tracks[v][0].query_embed))
            records[key]=r
            print(mode,key,r['layers'][0]['errors'],r['updated']['ids'],flush=True)
    torch.save(saved,out/(mode+'.pt'))
    v='c002'
    pred,tr=saved[v,0]
    for kind in ['swap','unique']:
        alt=change(batch[v],kind)
        alt['infos'][0][1]=change(dict(batch[v],infos=[batch[v]['infos'][0][1:]]),kind)['infos'][0][0]
        replay_c=fresh(alt)
        for t in (0,1):
            _,records[kind+('1' if t else '')]=observe(replay_c,*saved[v,t],t)
    b=batch[v]
    c=fresh(b)
    positive=dc(pred)
    pos=(b['infos'][0][0]['obj_ids']==0)
    positive['pred_bboxes'][0,:2]=b['infos'][0][0]['boxes'][pos].to(device)
    positive['pred_logits'][0,:2]=8
    z,r=observe(c,positive,tr,0)
    tracks2=net.postprocess_single_frame(*z)
    r.update(updated=fields(tracks2),next_query=fp(tracks2[0].query_embed))
    records['positive0']=r
    p,m=forward(b,1,tracks2,v)
    torch.save((positive,p,tracks2),out/(mode+'_positive.pt'))
    _,r=observe(c,p,tracks2,1)
    r['meta']=m
    records['positive1']=r
    (out/(mode+'_match.json')).write_text(json.dumps(records,allow_nan=False,separators=(',',':'))+'\n')
    from aggregate import replay
    replay(globals(),mode,batch,saved,records)

if __name__=='__main__':
    if not (out/'manifest.json').exists():dataset.copy8(out)
    assert not torch.is_grad_enabled() and stage=='formal'
    net=model().train()
    before=state()
    for mode in ['A0','A1']:run(mode)
    save('status',dict(before=before,after=state(),training=net.training,updater=net.query_updater.training,
        grad=torch.is_grad_enabled(),config={k:train.get(k) for k in ['USE_DAB','AUX_LOSS_WEIGHT','VIEW_POINT','SAMPLE_LENGTHS','SAMPLE_INTERVALS','REID_START_EPOCH','USE_UNCERTAINTY_LOSS','MERGE_DET_TRACK_LAYER','BATCH_SIZE','NUM_CLIPS_PER_SAMPLE','FORWARD_VIEW_IDS']},peak=torch.cuda.max_memory_allocated()))
