from pathlib import Path
import os,requests,time,threading,hashlib,csv,concurrent.futures as cf,urllib.request
import cv2,numpy as np
assert os.path.ismount('/fusiontrackdata')
D=Path('/fusiontrackdata/datasets/UAV_V_sample')
R=Path('/fusiontrackdata/results/01_dataset_audit')
S=R/'statistics'
S.mkdir(parents=True,exist_ok=True)
rev='413fab5858857b2c3d6157a0f00e47408f56d54c'
repo='datasets/seanlxh123/FusionTrack'
base='https://huggingface.co/'
local=threading.local()
proxy=urllib.request.getproxies()
def get(url):
 if not hasattr(local,'s'):
  s=local.s=requests.Session();s.trust_env=False;s.proxies={'https':proxy.get('https') or proxy.get('http') or proxy.get('all')}
 for i in range(5):
  try:
   r=local.s.get(url,timeout=(12,40));r.raise_for_status();return r
  except requests.RequestException as e:
   if i==4 or getattr(e.response,'status_code',0)==404:raise RuntimeError(str(getattr(e.response,'status_code',type(e).__name__)))
   time.sleep(2**i)
def valid(b,m):
 if len(b)!=m['size']:return False
 if 'lfs' in m:h=hashlib.sha256(b).hexdigest()
 else:h=hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()
 return h==m.get('lfs',m)['oid'] and (m['path'].startswith('labels/') or cv2.imdecode(np.frombuffer(b,np.uint8),1) is not None)
def fetch(job):
 folder,n,m=job
 row=[rev,folder,n]
 if not m:return row+['','','','missing']
 p=D/m['path'];row+=[m['path'],m['size'],m.get('lfs',m)['oid']]
 try:
  if p.exists():
   if valid(p.read_bytes(),m):return row+['verified_existing']
   return row+['existing_mismatch']
  for i in range(3):
   b=get(base+repo+'/resolve/'+rev+'/'+m['path']).content
   if valid(b,m):break
  else:return row+['bad_download']
  tmp=p.with_suffix(p.suffix+'.part');tmp.write_bytes(b);tmp.replace(p)
  return row+['downloaded']
 except Exception as e:return row+[type(e).__name__+(' '+str(e) if type(e)==RuntimeError else '')]
if __name__=='__main__':
 jobs=[]
 for k in ['labels','images']:
  for v in ['c001','c002']:
   folder=f'{k}/train/S10P1/{v}'
   (D/folder).mkdir(parents=True,exist_ok=True)
   url=base+'api/'+repo+'/tree/'+rev+'/'+folder+'?limit=200'
   found={}
   while url:
    r=get(url)
    for m in r.json():
     p=Path(m['path'])
     if p.parent.as_posix()==folder and p.stem.isdigit() and 1<=int(p.stem)<=100 and p.suffix.lower() in (['.txt'] if k=='labels' else ['.jpg','.jpeg','.png']):
      assert int(p.stem) not in found
      found[int(p.stem)]=m
    if len(found)==100:break
    url=r.links.get('next',{}).get('url')
   print(folder,len(found),flush=True)
   jobs.extend((folder,n,found.get(n)) for n in range(1,101))
 from collections import Counter
 with cf.ThreadPoolExecutor(10) as pool:
  rows=[]
  for f in cf.as_completed([pool.submit(fetch,j) for j in jobs]):
   rows.append(f.result())
   if len(rows)%50==0:print(len(rows),Counter(x[-1] for x in rows),flush=True)
 with (S/'manifest.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['revision','folder','frame','path','bytes','git_blob_sha1_or_lfs_sha256','status']);w.writerows(sorted(rows))
