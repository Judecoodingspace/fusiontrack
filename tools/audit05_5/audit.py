"""CPU only. Frames are keyed by original integer labels, never by row position."""
import csv, json, sys, math, hashlib, concurrent.futures
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import cv2
from fetch import target, seqs, cams, rev

def dump(path,x):
    path.write_text(json.dumps(x,indent=1,ensure_ascii=False,allow_nan=False))

def save(path,rows):
    with path.open('w') as f:
        if rows:
            w=csv.DictWriter(f,list(rows[0]))
            w.writeheader()
            w.writerows(rows)

def quant(v):
    return np.percentile(v,[0,25,50,75,100]).tolist() if v else []

def parse(data):
    groups=defaultdict(list)
    flags=Counter()
    seen=set()
    lines=[]
    for i,line in enumerate(data.decode().splitlines(),1):
        row=dict(line=i,raw=line,flags=[])
        lines.append(row)
        try:
            c,n,x,y,w,h=line.split()
            c,n=int(c),int(n)
            x,y,w,h=map(float,(x,y,w,h))
            if not all(map(math.isfinite,(x,y,w,h))):raise ValueError
        except ValueError:
            flags['bad']+=1
            row['flags'].append('bad')
            continue
        box=(x*1920,y*1080,w*1920,h*1080)
        if (c,n,box) in seen:row['flags'].append('duplicate_line')
        seen.add((c,n,box))
        if n<=0:row['flags'].append('zero' if n==0 else 'negative')
        if w<=0 or h<=0:row['flags'].append('size')
        if min(x-w/2,y-h/2)<0 or max(x+w/2,y+h/2)>1:row['flags'].append('outside')
        flags.update(row['flags'])
        row.update(cls=c,id=n,box=box,valid=w>0 and h>0)
        groups[n].append(row)
    return dict(ids=dict(groups),flags=flags,lines=lines)

def unique(g,n):
    return len(g.get(n,[]))==1 and g[n][0]['valid']

def compare(a,b):
    x,y,w,h=a
    u,v,p,q=b
    dx,dy=abs(x-u),abs(y-v)
    d=math.hypot(dx,dy)
    iw=max(0,min(w,p,(w+p)/2-dx))
    ih=max(0,min(h,q,(h+q)/2-dy))
    area=iw*ih
    iou=area/(w*h+p*q-area)
    return d,d/math.hypot(w,h),iou

def sets(a,b):
    ans={k:[] for k in ['11','1M','M1','MM']}
    for n in sorted(a.keys()&b.keys()):
        ans[('1' if len(a[n])==1 else 'M')+('1' if len(b[n])==1 else 'M')].append(n)
    return ans

def drift(a,b,old):
    if a is None or b is None:return None
    common=a.keys()&b.keys()
    base=sorted(n for n in common if len(a[n])==len(b[n])==1)
    result={}
    for n in base:
        if old is None:state='missing'
        elif n not in old:state='lost'
        elif len(old[n])!=1:state='ambiguous'
        elif not all(unique(g,n) for g in (a,b,old)):state='invalid'
        else:state='ok'
        result[n]=state
    return result

def motion(s,c,frames):
    segments=[]
    live={}
    changes=[]
    for t,g in enumerate(frames,1):
        if t>1 and g is not None and prev is not None:
            changes.append([t,sorted(g.keys()-prev.keys()),sorted(prev.keys()-g.keys())])
        prev=g
        good={n:r[0]['box'] for n,r in (g or {}).items() if unique(g,n)}
        for n in list(live):
            if n not in good:del live[n]
        for n,box in sorted(good.items()):
            if n not in live:
                live[n]=dict(seq=s,cam=c,id=n,start=t,boxes=[])
                segments.append(live[n])
            live[n]['boxes'].append(box)
    steps=[]
    for seg in segments:
        boxes=seg.pop('boxes')
        pairs=[compare(b,a) for a,b in zip(boxes,boxes[1:])]
        step=[p[1] for p in pairs]
        steps.extend(step)
        xs,ys=zip(*(b[:2] for b in boxes))
        seg.update(end=seg['start']+len(boxes)-1,net=math.dist(boxes[0][:2],boxes[-1][:2]),
                   total=sum(p[0] for p in pairs),xmin=min(xs),xmax=max(xs),ymin=min(ys),ymax=max(ys),
                   xrange=max(xs)-min(xs),yrange=max(ys)-min(ys),steps=step)
    return segments,changes,steps

def run(root,out):
    out.mkdir()
    stats=Path('experiments/01/statistics')
    manifest=list(csv.DictReader((stats/'manifest.csv').open()))
    hashes=dict(json.loads((root/'window.json').read_text()))
    expected={r['path']:r for r in manifest}
    assert len(expected)==400 and len(hashes)==600
    def read(p):
        path=target(root,p)
        if not path.is_file():return p,None,'missing'
        data=path.read_bytes()
        sha=hashlib.sha256(data).hexdigest()
        blob=hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()
        if p in expected:
            r=expected[p]
            assert r['revision']==rev and len(data)==int(r['bytes']) and r['git_blob_sha1_or_lfs_sha256']==(blob if p.endswith('txt') else sha),p
        if p.endswith('jpg'):
            assert cv2.imdecode(np.frombuffer(data,np.uint8),1).shape==(1080,1920,3)
            return p,None,sha
        assert hashes[p]==blob
        return p,parse(data),sha
    pool=concurrent.futures.ThreadPoolExecutor(10)
    records=list(pool.map(read,sorted(set(hashes)|set(expected))))
    pool.shutdown()
    dump(out/'sha256.json',{p:h for p,r,h in records})
    raw={p:r for p,r,h in records if p in hashes}
    dump(out/'rows.json',raw)
    summary={}
    all_frames={}
    all_pairs=[]
    all_segments=[]
    all_shifts=[]
    all_cases=[]
    legacy={(r['camera'],int(r['frame'])):r for r in csv.DictReader((stats/'frame_statistics.csv').open())}
    diffs=[]
    for s in seqs:
        views={}
        camera={}
        for c in cams:
            frames=[raw[f'labels/train/{s}/{c}/{t:08}.txt'] for t in range(1,101)]
            views[c]=[None if r is None or r['flags']['bad'] else r['ids'] for r in frames]
            du=Counter()
            events=[]
            for t,g in enumerate(views[c],1):
                if g is None:continue
                for n,rows in sorted(g.items()):
                    if len(rows)>1:
                        events.append([t,n,[r['line'] for r in rows]])
                        du[n]+=1
            all_frames[s+c]=events
            segments,changes,steps=motion(s,c,views[c])
            all_segments.extend(segments)
            dump(out/(s+c+'_changes.json'),changes)
            camera[c]=dict(missing=frames.count(None),unknown=views[c].count(None),
                empty=sum(r is not None and not r['lines'] for r in frames),
                classes=Counter(row['cls'] for r in frames if r for row in r['lines'] if 'cls' in row),
                issues=sum((r['flags'] for r in frames if r),Counter()),dup_frames=len({v[0] for v in events}),
                dup_groups=du,id_count=len({n for g in views[c] if g for n in g}),segments=len(segments),
                step_n=len(steps),step_q=quant(steps),net_q=quant([v['net'] for v in segments]),
                path_q=quant([v['total'] for v in segments]),entries=sum(len(z[1]) for z in changes),
                exits=sum(len(z[2]) for z in changes),transitions=len(changes))
        a,b=views[cams[0]],views[cams[1]]
        totals=Counter()
        for t,(left,right) in enumerate(zip(a,b),1):
            if left is None or right is None:
                totals['unknown']+=1
                all_pairs.append([s,t,None])
                continue
            counts=sets(left,right)
            all_pairs.append([s,t,counts])
            totals.update({k:len(v) for k,v in counts.items()})
            if s=='S10P1':
                for c,g in zip(cams,[left,right]):
                    row=legacy[c,t]
                    ids=lambda name:sorted(map(int,row[name].split()))
                    if not (int(row['boxes'])==sum(map(len,g.values())) and ids('ids')==sorted(g)
                            and ids('duplicate_ids')==sorted(n for n in g if len(g[n])>1)
                            and ids('shared_ids')==sorted(left.keys()&right.keys())
                            and ids('one_to_one_ids')==counts['11'] and int(row['id0_count'])==len(g.get(0,[]))):
                        diffs.append([c,t])
        summary[s]=dict(camera=camera,pairs=totals)
        for t in range(4,101):
            A,B=a[t-1],b[t-1]
            for k in range(4):
                H=b[t-1-k]
                states=drift(A,B,H)
                line=dict(seq=s,t=t,k=k,base=states,lost_shared=None,new_shared=None,lost_B=None,new_B=None)
                if states is not None and H is not None:
                    now=A.keys()&B.keys()
                    old=A.keys()&H.keys()
                    line.update(lost_shared=sorted(now-old),new_shared=sorted(old-now),
                                lost_B=sorted(B.keys()-H.keys()),new_B=sorted(H.keys()-B.keys()))
                all_shifts.append(line)
                for n,state in (states or {}).items():
                    if state!='ok':continue
                    x,y=B[n][0]['box'],H[n][0]['box']
                    d,r,i=compare(x,y)
                    if not k:assert (d,r,i)==(0,0,1)
                    all_cases.append(dict(seq=s,t=t,k=k,id=n,current=x,old=y,d=d,r=r,iou=i,changed=x!=y))
    dump(out/'pairs.json',all_pairs)
    dump(out/'duplicates.json',all_frames)
    dump(out/'shifts.json',all_shifts)
    dump(out/'segments.json',all_segments)
    dump(out/'legacy_diff.json',diffs)
    fixed=Counter((v['seq'],v['t'],v['id']) for v in all_cases)
    for v in all_cases:v['fixed']=fixed[v['seq'],v['t'],v['id']]==4
    save(out/'cases.csv',all_cases)
    table=[]
    for s in seqs:
        for k in range(4):
            pick=lambda rows:[v for v in rows if v['seq']==s and v['k']==k]
            lines=pick(all_shifts)
            z=pick(all_cases)
            states=Counter(x for v in lines for x in (v['base'] or {}).values())
            row=dict(seq=s,k=k,base=sum(states.values()),retained=states['ok']+states['ambiguous']+states['invalid'],
                     **{key:states[key] for key in ['lost','ambiguous','missing','invalid','ok']},
                     unknown_t=sum(v['lost_B'] is None for v in lines),
                     **{key:sum(len(v[key] or []) for v in lines) for key in ['lost_shared','new_shared','lost_B','new_B']})
            for prefix,zz in [('',z),('fixed_',[v for v in z if v['fixed']])]:
                row[prefix+'n']=len(zz)
                row[prefix+'changed']=sum(v['changed'] for v in zz)
                row[prefix+'center_changed']=sum(v['d']>0 for v in zz)
                for key in ['d','r','iou']:
                    row[prefix+key]=quant([v[key] for v in zz])
            table.append(row)
    save(out/'metrics.csv',table)
    dump(out/'summary.json',summary)
    options=[v for v in all_cases if v['k']]
    extremes=[] if not options else [f(options,key=lambda v:v['r']) for f in (max,min)]
    dump(out/'examples.json',extremes)
    print('01 differences',diffs,'coverage',len(records),'cases',len(all_cases))
    print(json.dumps(extremes))

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
