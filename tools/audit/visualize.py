from stats import *
import tempfile,shutil,colorsys
from pathlib import Path
cv2.setNumThreads(2)
images,A,shared,stats=load()
out=Path(tempfile.mkdtemp(prefix='fusion-audit-'))
print(out,flush=True)
for d in ['videos','paired_frames','id_comparison','temporal_comparison','statistics']:(out/d).mkdir()
bg=(32,23,15);panel=(53,40,28);white=(251,248,241);muted=(207,190,163);mint=(179,225,83);red=(48,46,244)
blue=(222,137,49);orange=(45,148,246);gray=(96,81,69);green=(135,188,31)
def canvas(w,h):return np.full((h,w,3),bg,np.uint8)
def txt(im,x,y,s,k=.65,color=white,t=1):
 cv2.putText(im,str(s),(x,y),cv2.FONT_HERSHEY_SIMPLEX,k,color,t,cv2.LINE_AA)
def rect(im,x,y,w,h,c):cv2.rectangle(im,(x,y),(x+w-1,y+h-1),c,-1)
def color(i):return tuple(round(255*x) for x in colorsys.hsv_to_rgb((.12+i*.61803399)%1,.72,1)[::-1])
def box(b,pad=0):
 x,y,w,h,_=b
 return (max(0,round((x-(.5+pad)*w)*1920)),max(0,round((y-(.5+pad)*h)*1080)),min(1920,round((x+(.5+pad)*w)*1920)),min(1080,round((y+(.5+pad)*h)*1080)))
def readim(v,n):return cv2.imdecode(np.frombuffer(images[v,n][0],np.uint8),1)
def crop(im,p,x,y,w,h,b,i):
 a,c,d,e=box(b,.2);s=min((w-12)/(d-a),(h-12)/(e-c))
 ww,hh=round((d-a)*s),round((e-c)*s)
 X=x+(w-ww)//2;Y=y+(h-hh)//2
 rect(im,x,y,w,h,panel)
 im[Y:Y+hh,X:X+ww]=cv2.resize(p[c:e,a:d],(ww,hh),interpolation=cv2.INTER_CUBIC)
 u,v,r,t=box(b);u,v,r,t=round(X+(u-a)*s),round(Y+(v-c)*s),round(X+(r-a)*s),round(Y+(t-c)*s)
 for xx,dx in [(u,1),(r,-1)]:
  for yy,dy in [(v,1),(t,-1)]:
   cv2.line(im,(xx,yy),(xx+dx*10,yy),color(i),2);cv2.line(im,(xx,yy),(xx,yy+dy*10),color(i),2)
def header(im,title,sub):
 rect(im,0,0,10,96,mint);txt(im,30,42,title,1.05,white,2);txt(im,30,78,sub,.62,muted)
def save(name,im):
 assert cv2.imwrite(str(out/name),im,[cv2.IMWRITE_PNG_COMPRESSION,3])
def compare(n,raw):
 order=sorted(shared[n],key=lambda i:(i not in [0,5,9,12],i))
 im=canvas(1520,122+len(order)*308)
 header(im,f'S10P1    /    FRAME {n:08}     +     SAME-NUMBER CANDIDATES','20% context per side    /    Corners indicate GT    /    Duplicate candidates are shown in source line order.')
 for row,i in enumerate(order):
  y=110+row*308
  for j,v in enumerate(V):
   bs=A[v,n][i];w=732//len(bs)
   for k,b in enumerate(bs):
    x=24+j*748+k*w
    crop(im,raw[v],x,y+42,w-6,256,b,i)
    label=f'{v}   F{n:08}   ID {i}'+(f'   DUP {k+1}' if len(bs)>1 else '')
    rect(im,x,y+6,6,25,color(i));txt(im,x+14,y+26,label,.56 if len(bs)>1 else .72,red if len(bs)>1 else white,2)
 save(f'id_comparison/frame_{n:08}.png',im)
def temporal(i):
 ns=[1,20,40,60,80,100]
 rows=[(v,k) for v in V for k in range(max(len(A[v,n][i]) for n in ns))]
 im=canvas(1900,140+len(rows)*315)
 header(im,f'S10P1    /    TRACK {i}     +     TIME SERIES','Frame index increases to the right.    '+('DUP rows follow file order only, not physical identity.' if i==0 else 'Same annotation number across views. Physical identity requires review.'))
 for col,n in enumerate(ns):
  x=160+col*288;txt(im,x+65,130,f'F{n:08}',.74,muted,2)
  for j,(v,k) in enumerate(rows):
   y=147+j*315
   if not col:
    txt(im,24,y+138,v,.91,white,2);txt(im,24,y+174,f'ID {i}',.68,color(i),2)
    if len(A[v,n][i])>1:txt(im,24,y+208,f'DUP {k+1}',.65,red,2)
   crop(im,readim(v,n),x,y,278,300,A[v,n][i][k],i)
 save(f'temporal_comparison/id_{i:03}.png',im)
def matrix():
 im=canvas(2130,244+len(stats)*36)
 header(im,'S10P1    /    ID CO-OCCURRENCE','Frames 1-100    /    Each column represents one frame number. Duplicate status overrides shared presence.')
 for j,(name,c) in enumerate([('Neither',gray),('c001 only',blue),('c002 only',orange),('Both',green),('Duplicate',red)]):
  x=32+360*j;rect(im,x,113,26,22,c);txt(im,x+40,133,name,.73,white,2)
 txt(im,28,181,'ID',.7,muted,2)
 for n in F:
  x=100+(n-1)*20
  if n==1 or n%5==0:txt(im,x-4,182,n,.55,muted)
  for j,(i,*_) in enumerate(stats):
   y=198+j*36
   if n==1:txt(im,25,y+24,i,.66,white,2)
   a,b=[len(A[v,n].get(i,[])) for v in V]
   c=red if max(a,b)>1 else green if a*b else blue if a else orange if b else gray
   rect(im,x,y,17 if n%5==0 else 19,32,c)
 save('statistics/id_cooccurrence.png',im)
def annotate(raw,v,n):
 im=canvas(1920,1210);im[130:]=raw
 a=A[v,n];txt(im,30,53,f'{v}     /     FRAME {n:08}     /     {sum(map(len,a.values()))} BOXES',1.25,white,3)
 txt(im,30,95,f'SHARED ({len(shared[n])})     '+ '    '.join(map(str,sorted(shared[n]))),.9,mint,2)
 dup=[i for i in a if len(a[i])>1]
 if dup:txt(im,1270,64,'! DUPLICATE ID '+ids(dup),1.32,red,3)
 rect(im,0,115,1920,3,mint if not dup else red)
 placed=[(x,y+130,r-x,t-y) for bs in a.values() for x,y,r,t in map(box,bs)]
 for i,bs in a.items():
  for k,b in enumerate(bs):
   x,y,r,t=box(b);y+=130;t+=130;c=color(i);warn=len(bs)>1
   if warn:cv2.rectangle(im,(x-5,y-5),(r+5,t+5),red,4)
   cv2.rectangle(im,(x,y),(r,t),c,5 if i in shared[n] else 2)
   label=f'ID {i}'+(f' !{k+1}' if warn else '')
   w=cv2.getTextSize(label,0,.64,2)[0][0]+12
   for shift in [0,-w-6,r-x+6,-2*w,2*w,-3*w,3*w,-4*w,4*w]:
    xx=max(1,min(1919-w,x+shift));yy=y-31
    if all(xx+w+3<q or xx>q+ww+3 or yy+29<z or yy>z+hh+1 for q,z,ww,hh in placed):break
   if xx!=x:cv2.line(im,(xx+w//2,yy+25),(x,y),c,2)
   placed.append((xx,yy,w,28));rect(im,xx,yy,w,28,red if warn else c)
   txt(im,xx+5,yy+21,label,.64,white if warn else bg,2)
 return im
matrix()
for i in [0,5,9,12]:temporal(i)
path=out/'videos/cross_view_id_visualization.mp4'
writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(3840,1210))
assert writer.isOpened()
for n in F:
 raw={v:readim(v,n) for v in V}
 if n in [1,30,50,100]:compare(n,raw)
 pair=np.hstack([annotate(raw[v],v,n) for v in V])
 if n in [1,10,30,50,70,100]:save(f'paired_frames/frame_{n:08}.png',pair)
 writer.write(pair)
writer.release()
for p in out.glob('*/*'):
 dest=R/p.relative_to(out);dest.parent.mkdir(exist_ok=True)
 shutil.copyfile(p,dest)
 assert p.stat().st_size==dest.stat().st_size>0
 if p.suffix=='.png':
  assert cv2.imread(str(dest)).shape==cv2.imread(str(p)).shape
 else:
  cap=cv2.VideoCapture(str(dest));assert cap.get(5)==10
  for n in F:
   ok,im=cap.read();assert ok and im.shape==(1210,3840,3)
  assert not cap.read()[0];cap.release()
 print(dest.name,dest.stat().st_size,flush=True)
shutil.rmtree(out)
