import os, sys, json, math, traceback
from pathlib import Path
mode=sys.argv[2]
assert os.environ['CUDA_VISIBLE_DEVICES']=={'cpu':'','ppu':'0'}[mode]
root=Path(sys.argv[1]).resolve()
assert root.is_relative_to('/tmp')
sys.path.insert(0,str(root/'FusionTrack_code'))
import torch, torchvision
from torchvision.ops import nms,box_iou
from utils.box_ops import box_cxcywh_to_xyxy
from structures.track_instances import TrackInstances
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
dev='cpu' if mode=='cpu' else 'cuda:0'
if mode=='ppu':assert torch.cuda.device_count()==1 and 'PPU-ZW810E' in torch.cuda.get_device_name()
else:assert torch.cuda.device_count()==0
def boxes(rows):
    return box_cxcywh_to_xyxy(torch.tensor(rows,device=dev,dtype=torch.float32).reshape(-1,4))
def corners(a):
    x,y,w,h=a
    return [x-w/2,y-h/2,x+w/2,y+h/2]
def iou(a,b):
    x,y,w,h=corners(a)
    l,t,r,z=corners(b)
    inter=max(0,min(w,r)-max(x,l))*max(0,min(h,z)-max(y,t))
    return inter/(a[2]*a[3]+b[2]*b[3]-inter)
a=[.25,.25,.25,.25]
b=[.75,.75,.25,.25]
def inner(w):return [.25,.25,w,.25]
log={'device':dev,'dtype':'float32','torch':torch.__version__,'vision':torchvision.__version__,
     'kernel':torch._C._dispatch_has_kernel_for_dispatch_key('torchvision::nms','CPU' if mode=='cpu' else 'CUDA'),
     'ops':{},'container':{},'errors':[]}
def op(name,x,y):
    s=[.75 if i==0 or name=='tie' else .7-i*.1 for i in range(len(x))]
    xx,yy=boxes(x),boxes(y)
    m=box_iou(xx,yy)
    k=nms(xx,torch.tensor(s,device=dev,dtype=torch.float32),.5)
    if mode=='ppu':torch.cuda.synchronize()
    expected=[[iou(u,v) for v in y] for u in x]
    keep=[]
    for i,u in enumerate(x):
        if all(iou(u,x[j])<=.5 for j in keep):keep.append(i)
    log['ops'][name]=dict(x=x,y=y,score=s,expected=expected,actual=m.tolist(),keep=k.tolist(),ref=keep,
        meta=[[str(v.device),str(v.dtype),list(v.shape),bool(v.isfinite().all())] for v in (xx,yy,m,k)])
    assert all(str(v.device)==dev and v.isfinite().all() for v in (xx,yy,m,k))
    assert xx.tolist()==list(map(corners,x)) and m.shape==(len(x),len(y))
    assert all(abs(g-w)<=1e-5+1e-4*abs(w) for row,ref in zip(m.tolist(),expected) for g,w in zip(row,ref))
    assert k.tolist()==keep or name=='tie' and k.tolist() in [[0],[1]]
for name,x in dict(empty=[],one=[a],apart=[a,b],same=[a,a],partial=[a,[.3125,.25,.25,.25]],
        below=[a,inner(.09375)],equal=[a,inner(.125)],above=[a,inner(.15625)],tie=[a,a],matrix=[b,a,inner(.125)]).items():
    try:op(name,x,[a,b] if name=='matrix' else x)
    except Exception:log['errors'].append(traceback.format_exc())
def create(ids,h=256,c=1):
    t=TrackInstances(hidden_dim=h,num_classes=c,use_dab=True)
    for j,(key,v) in enumerate(vars(t).items()):
        if not torch.is_tensor(v):continue
        dim=list(v.shape[1:]) if key!='scores' else [c]
        values=torch.tensor(ids,dtype=v.dtype).reshape([len(ids)]+[1]*len(dim))
        setattr(t,key,(values.expand([len(ids)]+dim)+(0 if key=='ids' else 100*j)).clone())
    return t.to(dev)
def test(label,t,ids,h=256,c=1):
    expected=create(ids,h,c)
    flags={k:torch.equal(v,getattr(expected,k)) and str(v.device)==dev and v.dtype==getattr(expected,k).dtype for k,v in vars(t).items() if torch.is_tensor(v)}
    log['container'][label]=dict(ids=t.ids.tolist(),rows=flags,meta=[t.use_dab,t.hidden_dim,t.num_classes],expected=[True,h,c])
    assert all(flags.values())
try:
    t=create([1,2,3,4])
    test('empty',create([]),[])
    test('one',t[1],[2])
    test('two',t[torch.tensor([3,1],device=dev)],[4,2])
    test('mask',t[t.ids!=3],[1,2,4])
    test('none',t[t.ids<0],[])
    test('transfer',t.to('cpu').to(dev),[1,2,3,4])
    for x,y,h,c in [([],[7],256,1),([1,2],[3,4],256,1),([5],[],256,1),([2],[3],64,2)]:
        test('cat'+str(x),TrackInstances.cat_tracked_instances(create(x,h,c),create(y,h,c)),x+y,h,c)
except Exception:log['errors'].append(traceback.format_exc())
(root/(mode+'.json')).write_text(json.dumps(log,indent=1)+'\n')
print(mode,log['kernel'],len(log['ops']),len(log['container']),log['errors'][:1])
assert not log['errors']
