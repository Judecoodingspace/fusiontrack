"""Read four publicly displayed evaluation text files in memory, no training or pairing."""
import csv, json, hashlib, sys, requests
from collections import Counter, defaultdict
from pathlib import Path

rev='551f90d998087ea2d02df75700e3c7739c4ecbe1'
base=f'https://raw.githubusercontent.com/VisDrone/Multi-Drone-Multi-Object-Detection-and-Tracking/{rev}/demo/eval/test/'
out=Path(sys.argv[1])
out.mkdir()
summary={}
for seq in ('56-1','56-2','57-1','57-2'):
    url=base+seq+'.txt'
    try:
        r=requests.get(url,timeout=25)
        print(seq,r.status_code,flush=True)
        r.raise_for_status()
    except requests.RequestException as error:
        summary[seq]={'error':type(error).__name__}
        continue
    rows=r.content.decode('utf-8-sig').splitlines()
    seen=defaultdict(list)
    widths=Counter()
    issues=Counter()
    cols=defaultdict(Counter)
    unique=set()
    with (out/(seq+'.csv')).open('w') as f:
        w=csv.writer(f)
        w.writerow(['line','frame','id','flags'])
        for i,line in enumerate(rows,1):
            a=line.strip().split(',')
            widths[len(a)]+=1
            flags=[]
            try:
                t,n,x,y,b,h=map(int,a[:6])
            except ValueError:
                issues['malformed']+=1
                w.writerow([i,'','','malformed'])
                continue
            if i==1:print(seq,'first',a,'xyxy',x,y,x+b,y+h)
            if tuple(a) in unique:flags.append('exact_repeat')
            unique.add(tuple(a))
            if b<=0 or h<=0:flags.append('size')
            if x<0 or y<0 or x+b>1920 or y+h>1080:flags.append('outside_nominal')
            if n<=0:flags.append('nonpositive_id')
            for j,v in enumerate(a[6:],7):cols[j][v]+=1
            seen[t,n].append(i)
            issues.update(flags)
            w.writerow([i,t,n,' '.join(flags)])
    frames={t for t,n in seen}
    dup=[(t,n,v) for (t,n),v in seen.items() if len(v)>1]
    (out/(seq+'_groups.json')).write_text(json.dumps(dup))
    summary[seq]=dict(url=url,sha256=hashlib.sha256(r.content).hexdigest(),records=len(rows),
        columns=widths,issues=issues,first=min(frames,default=None),last=max(frames,default=None),
        observed=len(frames),dup_frames=len({t for t,n,v in dup}),groups=len(dup),
        duplicate_groups_per_id=Counter(n for t,n,v in dup),
        extra={j:dict(c.most_common(5)) for j,c in cols.items()})
    print(seq,str(summary[seq])[:540])
(out/'summary.json').write_text(json.dumps(summary,indent=1))
assert all('error' not in v for v in summary.values())
