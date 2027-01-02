"""只执行监督片段。保留原 for/if 父子关系，不执行训练入口。"""
import ast,sys,json,hashlib
from pathlib import Path

def extract(root,out):
    path=root/'train_engine_fixed.py'
    src=path.read_text()
    nodes=list(ast.walk(ast.parse(src)))
    def get(i):
        x,=[x for x in nodes if isinstance(x,ast.stmt) and x.lineno==i]
        return x
    outer,inner=get(919),get(934)
    assert inner in outer.body and get(1162) in outer.body and get(1175) in outer.body
    assert get(1297) in get(1267).orelse and get(1306) in get(1222).body
    def insert(code,line):
        return ast.increment_lineno(ast.parse(code).body[0],line-1)
    inner.body=[get(935),get(936),insert('play(view,view_criterion,frame_idx)',937)]
    # 原条件保留，未授权分支直接停止。
    get(1230).body=[insert("raise RuntimeError('ReID')",1231)]
    get(1243).body=[insert("raise RuntimeError('reconstruction')",1245)]
    get(1267).body=[insert("raise RuntimeError('joint')",1269)]
    get(1222).body=[get(i) for i in (1224,1227,1228,1230,1242,1243,1267,1306,1312)]
    outer.body=[get(i) for i in (921,931,934,1162,1163,1166,1172,1175,1222)]
    outer.body.append(insert('record(frame_tracking_loss,frame_total_loss,clip_total_loss,frame_losses)',1313))
    get(1384).body=[get(i) for i in (1386,1392,1398)]
    get(1398).body=[insert("raise RuntimeError('ReID')",1399)]
    get(1398).orelse=[get(1406)]
    tree=ast.Module(body=[get(i) for i in (874,878,891,919,1383,1384)],type_ignores=[])
    assert not any(isinstance(x,ast.Attribute) and x.attr=='backward' for x in ast.walk(tree))
    digest=lambda x:hashlib.sha256(x.encode()).hexdigest()
    evidence=dict(file=hashlib.sha256(path.read_bytes()).hexdigest(),ast=digest(ast.dump(tree)),code=ast.unparse(tree),
        original={i:src.splitlines()[i-1] for i in sorted({x.lineno for x in ast.walk(tree) if isinstance(x,ast.stmt)}-{937,1313,1231,1245,1269,1399})},
        scopes=[[x.lineno,x.end_lineno] for x in [outer,inner,get(1222),get(1230)]])
    (out/'engine.json').write_text(json.dumps(evidence,indent=1)+'\n')
    return compile(tree,str(path),'exec')

def replay(g,mode,batch,saved,records):
    globals().update({k:g[k] for k in 'train device root out torch fresh dc change snap build_uncertainty_loss cams'.split()})
    code=extract(root,out)
    fn=build_uncertainty_loss(train).to(device)
    result={'omega':fn.get_weights(),'runs':{}}
    def execute(name,order=cams,modify=None,counts=None,bump=None):
        b={v:(change(batch[v],'width') if modify==v else batch[v]) for v in order}
        crit={v:fresh(b[v]) for v in order}
        calls=[];frames=[];prefix={}
        def play(v,c,t):
            if counts is None:
                res,tr=saved[v,t]
                c.process_single_frame(dc(res),dc(tr),t)
                if modify is None and bump is None:
                    assert snap(c)==records[v+str(t)]['prefix']
            else:
                c.n_gts.append(counts[t])
                c.loss['box_giou_loss']+=([2.,7.] if v==cams[0] else [5.,13.])[t]/2
            if bump==(v,t):c.loss['box_giou_loss']+=128.
            prefix[v+str(t)]=dict(n=c.n_gts.copy(),loss=snap(c))
        def record(track,total,clip,items):
            frames.append([float(track),float(total),float(clip),len(items)])
        c=crit[order[0]]
        def trace(f,e,x):
            if e=='return' and f.f_code in (c.get_mean_by_n_gts.__code__,c.get_sum_loss_dict.__code__,c.process_single_frame.__code__):
                v,=[v for v in crit if crit[v] is f.f_locals['self']]
                calls.append([v,f.f_code.co_name,len(crit[v].n_gts)])
                if f.f_code==c.get_mean_by_n_gts.__code__:
                    prefix[v+str(len(crit[v].n_gts)-1)]['mean']={k:float(a.detach().clone()) for k,a in x[0].items()}
        env=dict(criterion=crit,all_view_batches=b,num_frames=2,device=device,play=play,record=record,
                 config=train,enable_reid_training=False,loss_view_dict={},uncertainty_loss_fn=fn,torch=torch)
        try:
            sys.setprofile(trace)
            exec(code,env)
        finally:sys.setprofile(None)
        result['runs'][name]=dict(order=order,prefix=prefix,frames=frames,calls=calls,
            log_items=[float(x) for x in env['tracking_loss_vals']],log=float(env['loss']),collected=env['loss_view_dict'])
    for k,order in [('F',cams),('R',cams[::-1])]:
        execute(k,order)
        for v in cams:
            execute(k+'width'+v,order,modify=v)
            for t in range(2):execute(k+v+str(t),order,bump=(v,t))
    for n in [(2,2),(2,3),(0,2),(2,0),(0,0)]:
        key='D'+str(n[0])+str(n[1])
        execute(key,counts=n)
        for t in range(2):execute(key+str(t),counts=n,bump=(cams[1],t))
    (out/(mode+'_loss.json')).write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
