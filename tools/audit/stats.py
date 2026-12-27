from download import *
from collections import Counter,defaultdict
import math,itertools
V=['c001','c002'];F=range(1,101)
def save(name,cols,rows):
 with (S/(name+'.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)
def ids(xs):return ' '.join(map(str,sorted(xs)))
def longest(xs):
 return max((list(g) for _,g in itertools.groupby(xs,key=lambda x,c=itertools.count():x-next(c))),key=len,default=[])
def read(r):
 p=D/r['path'];b=p.read_bytes()
 assert len(b)==int(r['bytes'])
 isimg=r['folder'].startswith('images')
 assert (hashlib.sha256(b).hexdigest() if isimg else hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest())==r['git_blob_sha1_or_lfs_sha256']
 if isimg:
  im=cv2.imdecode(np.frombuffer(b,np.uint8),1);assert im is not None
  return (p.parent.name,int(p.stem)),(b,im.shape[:2])
 return (p.parent.name,int(p.stem)),b.decode('utf-8-sig')
def load():
 rows=list(csv.DictReader((S/'manifest.csv').open()))
 assert len(rows)==400 and all(r['status'] in ['downloaded','verified_existing'] for r in rows),'Check manifest.csv for missing files'
 imgs={};labels={}
 with cf.ThreadPoolExecutor(8) as pool:
  for k,x in pool.map(read,rows):(labels if isinstance(x,str) else imgs)[k]=x
 assert imgs.keys()==labels.keys()==set(itertools.product(V,F))
 print(Counter(s for _,s in imgs.values()))
 A={};bad=[];dups=[];classes=Counter()
 for (v,n),t in sorted(labels.items()):
  a=A[v,n]=defaultdict(list)
  for l,line in enumerate(t.splitlines(),1):
   if not line.strip():continue
   def flag(kind,detail=''):bad.append([v,n,l,i,kind,detail,line])
   i=''
   try:
    c,i,x,y,w,h=line.split();c=int(c);i=int(i);x,y,w,h=map(float,[x,y,w,h])
   except ValueError:flag('parse');continue
   classes[c]+=1
   if c!=0:flag('class')
   if i<0:flag('negative_id')
   if not all(map(math.isfinite,[x,y,w,h])) or min(w,h)<=0:flag('invalid');continue
   edge=max(w/2-x,h/2-y,x+w/2-1,y+h/2-1)
   if edge>1e-6:flag('out_of_bounds',edge)
   elif edge>1e-12:flag('rounding_edge',edge)
   b=(x,y,w,h,l);a[i].append(b)
  H,W=imgs[v,n][1]
  for i,bs in a.items():
   if len(bs)>1:
    for j,(x,y,w,h,l) in enumerate(bs,1):dups.append([v,n,i,len(bs),j,l,x,y,w,h])
   if n==1 or i not in A[v,n-1]:continue
   prev=A[v,n-1][i]
   for x,y,w,h,l in bs:
    dist=min(math.hypot((x-u)*W,(y-z)*H)/max(1,math.hypot(q*W,r*H)) for u,z,q,r,_ in prev)
    if dist>1:
     line=t.splitlines()[l-1];flag('jump',round(dist,4))
 U=[set().union(*(A[v,n] for n in F)) for v in V]
 shared={n:set(A[V[0],n])&set(A[V[1],n]) for n in F}
 def count(v,n,i):return len(A[v,n].get(i,[]))
 def dup(v,n):return [i for i,b in A[v,n].items() if len(b)>1]
 def clean(n):return [i for i in shared[n] if all(count(v,n,i)==1 for v in V)]
 save('frame_statistics','camera frame boxes unique_ids ids duplicate_ids id0_count shared_count shared_ids one_to_one_count one_to_one_ids',([v,n,sum(map(len,A[v,n].values())),len(A[v,n]),ids(A[v,n]),ids(dup(v,n)),count(v,n,0),len(shared[n]),ids(shared[n]),len(clean(n)),ids(clean(n))] for n in F for v in V))
 save('duplicate_ids','camera frame id multiplicity candidate line cx cy w h',dups)
 save('abnormal_annotations','camera frame line id issue value raw',bad)
 stats=[]
 for i in sorted(set.union(*U)):
  sh=[n for n in F if i in shared[n]];ok=[n for n in F if i in clean(n)];run=longest(ok)
  stats.append([i,*[sum(count(v,n,i)>0 for n in F) for v in V],len(sh),len(ok),len(run),ids(run[:1]),ids(run[-1:]),ids(sh),ids(n for n in F if any(count(v,n,i)>1 for v in V))])
 save('shared_id_statistics','id c001_frames c002_frames shared_frames one_to_one_frames longest_clean_run start end shared_frame_list duplicate_frame_list',stats)
 print('classes',classes,'views',list(map(len,U)),'intersect',U[0]&U[1],'bad',Counter(r[4] for r in bad),'dup',Counter((r[0],r[2],r[3]) for r in dups if r[4]==1))
 print('shared',Counter(map(len,shared.values())),[(n,shared[n]) for n in [1,30,50,100]],'max',max(F,key=lambda n:len(shared[n])))
 print([r[:8] for r in stats if r[3] or r[9]])
 for v in V:print(v,Counter(count(v,n,0) for n in F),Counter(sum(map(len,A[v,n].values())) for n in F))
 return imgs,A,shared,stats
if __name__=='__main__':load()
