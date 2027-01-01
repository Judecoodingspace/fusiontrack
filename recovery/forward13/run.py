from env13 import *
from data.seq_multiview_dataset import SeqMultiViewDataset
from torch.utils.data import DataLoader
from utils.nested_tensor import tensor_list_to_nested_tensor
from structures.track_instances import TrackInstances
from utils.view_ids import submit_view_ids
from models.ops.functions.ms_deform_attn_func import MSDA
from models.runtime_tracker import RuntimeTracker
assert MSDA is native and stage=='run'
private=out/'raw'
private.mkdir()
cams=['c001','c002']
base=Path('/fusiontrackdata/datasets/UAV_V_sample')
with open('experiments/01/statistics/manifest.csv') as f:
    index={r['path']:r for r in csv.DictReader(f)}
frames={}
info={}
ds=SeqMultiViewDataset(str(base/'images/train/S10P1'),dict(submit,VIEW_POINT=2,CACHE_IMAGES=False))
assert ds.viewpoints==cams
loader=iter(DataLoader(ds,batch_size=1,shuffle=False,num_workers=0))
for i in [1,2]:
    pack=next(loader)
    assert list(pack)==cams
    for cam in cams:
        ident=f'{cam}_{i}'
        (image,decoded),paths=pack[cam]['imgs'],pack[cam]['infos']
        key=f'images/train/S10P1/{cam}/{i:08}.jpg'
        meta=index[key]
        assert Path(paths[0])==base/key and int(meta['frame'])==i
        b=(base/key).read_bytes()
        assert len(b)==int(meta['bytes']) and sha(b)==meta['git_blob_sha1_or_lfs_sha256']
        frame=tensor_list_to_nested_tensor([image[0]])
        valid=frame.masks
        info[ident]=dict(path=key,bytes=len(b),sha=sha(b),revision=meta['revision'],decoded=list(decoded.shape),resized=list(image.shape),
            padded=list(frame.tensors.shape),pixels=fp(decoded),input=fp(frame.tensors),pad=int(valid.sum()),mask=fp(valid))
        save('images',info)
        assert decoded.shape==(1,1080,1920,3) and image.shape==(1,3,800,1422)
        assert frame.tensors.shape==(1,3,800,1440) and torch.equal(frame.tensors[:,:,:,:1422],image)
        assert not valid[:,:,:1422].any() and valid[:,:,1422:].all() and not frame.tensors[:,:,:,1422:].any()
        frames[ident]=frame.to(device),paths
net=model()
def snapshot():
    return {k:[list(x.shape),str(x.dtype),fp(x)] for k,x in net.state_dict().items()}
initial=snapshot()
save('state',initial)
def typename(m):return type(m).__module__+'.'+type(m).__name__
def digest(state):return sha(json.dumps(state,sort_keys=True).encode())
T=net.transformer
ve=net.backbone.view_embedding
assert ve.view_embedding.weight.shape==(4,256)
save('model',dict(name=typename(net),parameters=sum(p.numel() for p in net.parameters()),initial=digest(initial),training=net.training,
     tree={k:typename(m) for k,m in net.named_modules()},sources={m: str(Path(sys.modules[m].__file__).relative_to(root)) for m in set(type(x).__module__ for x in net.modules()) if m.startswith('models.')},
     dab=net.use_dab,aux=net.aux_loss,checkpoint=net.use_checkpoint,internal=net.reid,table=list(ve.view_embedding.weight.shape)))
save('zero',{k:int(torch.count_nonzero(p)) for k,p in net.named_parameters() if k.endswith(('sampling_offsets.weight','attention_weights.weight','linear3.weight'))})
def summary(x):
    a=x.detach().cpu()
    z=a.float()
    return dict(shape=list(a.shape),dtype=str(a.dtype),device=str(x.device),finite=bool(torch.isfinite(z).all()),minimum=float(z.min()),maximum=float(z.max()),mean=float(z.mean()),sha=fp(a))
def diff(x,y):
    assert x.shape==y.shape
    a=x.detach().cpu().double()
    b=y.detach().cpu().double()
    d=(a-b).abs()
    return dict(equal=torch.equal(a,b),total=d.numel(),bad=int((~torch.isfinite(d)|(d>1e-5+1e-4*b.abs())).sum()),maximum=float(d.max()),l2=float(d.norm()))
def sync():torch.cuda.synchronize()
def taps(key,m):
    def start(mod,args,kw):
        sync()
        if key=='transformer':record['entry']=kw
        inputs=[v for v in list(args)+list(kw.values()) if torch.is_tensor(v)]
        if key=='pe':inputs=[args[0].tensors]
        if key=='backbone':inputs=[args[0].tensors]
        events.append([key,inputs,[],time.perf_counter()])
        stack.append(len(events)-1)
    def end(mod,args,kw,y):
        sync()
        idx=stack.pop()
        assert events[idx][0]==key
        events[idx][3]=time.perf_counter()-events[idx][3]
        if key=='backbone':events[idx][2]=[f.tensors for f in y[0]]
        else:events[idx][2]=[y] if torch.is_tensor(y) else [v for v in y if torch.is_tensor(v)]
        if key=='pe':record['pe'].append(y)
        if key=='ve':record['ve'].append((args[0].tolist(),y))
    m.register_forward_pre_hook(start,with_kwargs=True)
    m.register_forward_hook(end,with_kwargs=True)
for k,m in [('backbone',net.backbone),('pe',net.backbone.position_embedding),('ve',ve),('transformer',T),('encoder',T.encoder),('decoder',T.decoder)]:
    taps(k,m)
for key,seq in [('proj',net.feature_projs),('enc',T.encoder.layers),('dec',T.decoder.layers),('cls',net.class_embed),('box',net.bbox_embed)]:
    for i,m in enumerate(seq):taps(key+str(i),m)
def profile(f,e,a):
    if e=='c_call' and a is native.ms_deform_attn_forward:
        record['native_in'].append([f.f_locals[k].detach() for k in ('value','sampling_locations','attention_weights')])
        record['native'].append([events[stack[-1]][0],list(f.f_locals['value'].shape),list(f.f_locals['sampling_locations'].shape)])
    if e=='c_return' and a is native.ms_deform_attn_forward:record['returns']+=1
    if e=='call' and f.f_code is torchvision.ops.nms.__code__:record['nms']+=1
def tensors(x):
    for k,v in x.items():
        if k=='aux_outputs':
            for i,g in enumerate(v):
                for n,t in g.items():yield 'aux'+str(i)+'.'+n,t
        elif torch.is_tensor(v):yield k,v
def empty():
    return {c:[TrackInstances(hidden_dim=net.hidden_dim,num_classes=net.num_classes,use_dab=net.use_dab).to(device)] for c in cams}
ref={}
comparisons={}
def compare(tag,a,b):
    assert a.keys()==b.keys()
    comparisons[tag]={k:diff(v,b[k]) for k,v in a.items()}
    save('comparisons',comparisons)
def forward(label,cam,i,tracks,flag):
    global events,record,stack
    events=[];stack=[]
    record=dict(native_in=[],pe=[],ve=[],native=[],returns=0,nms=0)
    ident=f'{cam}_{i}'
    name=label+'_'+ident
    sequence.append(name)
    frame,paths=frames[ident]
    s,t=submit.copy(),train.copy()
    if flag:s['FORWARD_VIEW_IDS']=t['FORWARD_VIEW_IDS']=True
    ids=submit_view_ids(s,t,net.backbone,frame,cam,paths)
    vid=cams.index(cam) if flag else None
    assert (ids.tolist() if flag else ids)==([vid] if flag else None)
    n=len(tracks[0])
    sync()
    torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()
    sys.setprofile(profile)
    try:y=net(frame=frame,tracks=tracks,view_ids=ids)
    finally:sys.setprofile(None)
    sync()
    elapsed=time.perf_counter()-t0
    peak=torch.cuda.max_memory_allocated()
    torch.save(y,private/(name+'.pt'))
    print(name,elapsed,peak,record['native'],flush=True)
    entry=record['entry']
    levels=[]
    for l,(x,p,m) in enumerate(zip(entry['srcs'],entry['pos_embeds'],entry['masks'])):
        expected=record['pe'][l]
        if flag and l<3:
            row=ve.view_embedding.weight[vid][None,:,None,None].expand_as(p)
            assert record['ve'][l][0]==[vid] and torch.equal(row,record['ve'][l][1])
            expected=expected+row
        levels.append(dict(src=summary(x),mask=summary(m),pos=summary(p),spatial=summary(record['pe'][l]),add=diff(p,expected),pad=int(m.sum())))
    details=dict(case=name,view=cam,i=i,n=n,track_ids=tracks[0].ids.tolist(),input=fp(frame.tensors),view_id=vid,
        ve=[x[0] for x in record['ve']],native=record['native'],returns=record['returns'],levels=levels,
        native_inputs=[[summary(v) for v in group] for group in record.pop('native_in')],
        ref=summary(entry['ref_pts']),query=summary(entry['query_embed']),peak=peak,seconds=elapsed,
        outputs={k:summary(v) for k,v in tensors(y)},aux=len(y['aux_outputs']),
        events=[dict(module=k,inputs=[summary(v) for v in x],outputs=[summary(v) for v in z],seconds=dt) for k,x,z,dt in events])
    save(name,details)
    assert not y['query_mask'].any() and not any(v.requires_grad for _,v in tensors(y))
    assert all(v['finite'] for v in details['outputs'].values())
    if i==1:
        q={k:v.detach().cpu() for k,v in tensors(y)}
        for l,x in enumerate(entry['srcs']):q['src'+str(l)]=x.cpu()
        for l,x in enumerate(entry['pos_embeds']):q['pos'+str(l)]=x.cpu()
        if label in ['F0','F1']:
            ref[label,cam]=q
            if cam==cams[1]:compare(label+'_images',q,ref[label,cams[0]])
            if flag:compare('VE_'+cam,q,ref['F0',cam])
        else:compare(name,q,ref[label[:2],cam])
    return y
errors=[]
def attempt(label,action):
    try:return action()
    except Exception:
        log=traceback.format_exc()
        print(log)
        (out/(label+'.txt')).write_text(log.replace(str(out),'WORK').replace(str(Path.cwd()),'ROOT'))
        errors.append(label)
        save('errors',errors)
first={};initial_tracks={}
sequence=[]
for mode in ['F0','F1']:
    tr=empty()
    initial_tracks[mode]=tr
    for cam in cams:first[mode,cam]=attempt(mode+cam,lambda:forward(mode,cam,1,tr[cam],mode=="F1"))
if errors:sys.exit(1)
for mode in ['F0','F1']:
    for suffix in ['F2','F3']:
        tr=empty()
        for cam in (cams if suffix=='F2' else cams[::-1]):
            attempt(mode+suffix+cam,lambda:forward(mode+suffix,cam,1,tr[cam],mode=='F1'))
tracklog={}
updates=[]
def hook(m,args,outcome):updates.append([len(t) for t in outcome])
net.query_updater.register_forward_hook(hook)
def post(mode,cam,i,res):
    tr=initial_tracks[mode]
    other=tr[cams[1-cams.index(cam)]][0]
    def stamp(x):return {k:fp(v) for k,v in vars(x).items() if torch.is_tensor(v)}
    assert tr[cam][0] is not other
    before=stamp(other)
    old=len(updates)
    record['nms']=0
    sys.setprofile(profile)
    try:
        prev,new=tracker.update(model_outputs=res,tracks=tr[cam])
        n=len(new[0])
        tr[cam]=net.postprocess_single_frame(prev,new,None)
    finally:sys.setprofile(None)
    sync()
    scores=res['scores'][0,:300].max(-1).values
    assert torch.equal(scores,res['pred_logits'][0,:300].sigmoid().max(-1).values)
    assert len(updates)==old+1 and other is not tr[cam][0] and stamp(other)==before
    tracklog[f'{mode}_{cam}_{i}']=dict(threshold=tracker.det_score_thresh,count=len(scores),passed=int((scores>=tracker.det_score_thresh).sum()),
        maximum=float(scores.max()),new=n,carry=len(tr[cam][0]),ids=tr[cam][0].ids.tolist(),nms=record['nms'],updater=len(updates)-old,isolated=True)
    save('tracking',tracklog)
    return True
for mode in ['F0','F1']:
    tracker=RuntimeTracker(**{k.lower():submit[k] for k in ['DET_SCORE_THRESH','TRACK_SCORE_THRESH','MISS_TOLERANCE','USE_MOTION','MOTION_MIN_LENGTH','MOTION_MAX_LENGTH','VISUALIZE','USE_DAB']})
    ready={cam:attempt('post1'+mode+cam,lambda:post(mode,cam,1,first[mode,cam])) for cam in cams}
    for cam in cams:
        if not ready[cam]:continue
        res=attempt('second'+mode+cam,lambda:forward(mode,cam,2,initial_tracks[mode][cam],mode=='F1'))
        if res is not None:attempt('post2'+mode+cam,lambda:post(mode,cam,2,res))
assert snapshot()==initial and all(p.grad is None for p in net.parameters())
save('end',dict(state=digest(snapshot()),updates=updates,order=sequence,errors=errors,grad=False))
if errors:sys.exit(1)
