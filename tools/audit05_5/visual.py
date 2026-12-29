"""Private candidate panels and public aggregate chart."""
import sys,json,csv,math,hashlib
from pathlib import Path
import numpy as np
import cv2
from fetch import cams,fetch,target

root,out=map(Path,sys.argv[1:])
def text(pic,x,y,s,size=.5,col=(55,45,30)):
    cv2.putText(pic,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,col,1,cv2.LINE_AA)

def write(name,pic):
    p=out/name
    assert not p.exists() and cv2.imwrite(str(p),pic)
    assert cv2.imread(str(p)).shape==pic.shape

def chart():
    rows=list(csv.DictReader((out/'metrics.csv').open()))
    missing=sum(int(v['unknown_t']) for v in rows)
    kept=sum(int(v['retained']) for v in rows)
    total=sum(int(v['base']) for v in rows)
    pic=np.full((850,1420,3),255,np.uint8)
    text(pic,30,46,'UAV_V   /   train     |     Same IDs, different boxes',1)
    text(pic,30,82,'A(t) vs B(t-k)     t = 4 ... 100    |    B = c002    |    Current unique pairs only',.62)
    text(pic,290,132,'ID retention',.72)
    text(pic,890,132,'Box IoU (B only)',.72)
    for start in [290,870]:
        for j in range(6):
            x=start+j*94
            text(pic,x-12,165,str(round(j/5,1)))
            cv2.line(pic,(x,178),(x,725),(225,225,225))
    for i,r in enumerate(rows):
        y=202+i*44
        n=int(r['n'])
        color=[(163,94,29),(74,124,7),(49,94,200)][i//4]
        text(pic,21,y+5,r['seq']+'  k='+r['k'],.52,color)
        text(pic,158,y+5,'n='+r['n'],.5)
        if int(r['base']):
            x=290+round(470*int(r['retained'])/int(r['base']))
            cv2.line(pic,(290,y),(x,y),color,3)
            cv2.circle(pic,(x,y),5,color,-1)
        if n:
            a,b,m,d,e=[870+round(470*v) for v in json.loads(r['iou'])]
            cv2.line(pic,(a,y),(e,y),color,2)
            cv2.rectangle(pic,(b,y-7),(d,y+7),color,-1)
            cv2.circle(pic,(m,y),5,(15,15,15),-1)
            for z in [a,e]:cv2.line(pic,(z,y-5),(z,y+5),color)
    text(pic,26,753,f'n = comparable boxes per row. Unknown pairs: {missing}. Line = min to max, box = middle 50%, dot = median.',.55)
    text(pic,26,788,f'Retained {kept}/{total} across offsets. Ambiguous pairs outside baseline. No physical identity or timing claim.',.55)
    text(pic,26,824,'Source: Li et al., FusionTrack / UAV_V, CC BY-NC 4.0. Aggregate analysis, 05.5.',.48)
    write('offsets.png',pic)

chart()
raw=json.loads((out/'rows.json').read_text())
def examples():
    yield 'S10P1',0,[1,2]
    for v in json.loads((out/'examples.json').read_text()):
        yield v['seq'],v['id'],list(range(v['t']-v['k'],v['t']+1))
def path(s,c,t):return f'images/train/{s}/{c}/{t:08}.jpg'
specs=sorted({(path(s,c,t),None) for s,n,ts in examples() for t in ts for c in cams})
(out/'image_plan.json').write_text(json.dumps(specs))
assert fetch(root,specs)
manifest={}
for s,n,ts in examples():
    panel=np.full((54+len(ts)*185,820,3),245,np.uint8)
    text(panel,14,32,f'{s}   ID {n}    |    c001 / c002    |    matching labels only, identity unverified',.54)
    for j,t in enumerate(ts):
        for b,c in enumerate(cams):
            p=path(s,c,t)
            data=target(root,p).read_bytes()
            image=cv2.imdecode(np.frombuffer(data,np.uint8),1)
            assert image.shape==(1080,1920,3)
            bb=raw[p.replace('images','labels').replace('.jpg','.txt')]['ids'][str(n)]
            manifest[p]=[hashlib.sha256(data).hexdigest(),bb]
            for idx,row in enumerate(bb):
                x,y,w,h=row['box']
                l,r=max(0,int(x-w*.8)),min(1920,math.ceil(x+w*.8))
                u,v=max(0,int(y-h*.8)),min(1080,math.ceil(y+h*.8))
                scale=min(185/(r-l),146/(v-u))
                img=cv2.resize(image[u:v,l:r],None,fx=scale,fy=scale)
                h1,w1=img.shape[:2]
                x1=12+b*404+idx*198
                y1=56+j*185
                text(panel,x1,y1+14,f'{c} F{t} L{row["line"]}',.47,(0,0,200) if len(bb)>1 else (50,40,20))
                panel[y1+25:y1+25+h1,x1:x1+w1]=img
    write(f'{s}_{n}.jpg',panel)
(out/'crop_lines.json').write_text(json.dumps(manifest,indent=1))
