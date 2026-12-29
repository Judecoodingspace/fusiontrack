"""Fetch only the frozen UAV_V window, never overwrite existing data."""
import concurrent.futures as cf
import hashlib, json, sys, time, threading
from pathlib import Path
import requests

rev = '413fab5858857b2c3d6157a0f00e47408f56d54c'
base = 'https://huggingface.co/datasets/seanlxh123/FusionTrack/resolve/'+rev+'/'
seqs = ['S10P1','S11P1','S11P2']
cams = ['c001','c002']
local = Path('/fusiontrackdata/datasets/UAV_V_sample')
sessions = threading.local()

def target(root, p):
    return (local if '/S10P1/' in p else root/'data')/p

def get(root, spec):
    p,h = spec
    dest = target(root,p)
    if not hasattr(sessions,'s'):
        sessions.s = requests.Session()
    for i in range(4):
        try:
            if dest.exists():
                data = dest.read_bytes()
            elif '/S10P1/' in p:
                raise FileNotFoundError
            else:
                resp = sessions.s.get(base+p,timeout=22)
                if resp.status_code!=200:
                    print(p,i,resp.status_code,flush=True)
                    if resp.status_code in [401,403,404]:return False
                    time.sleep(2**i)
                    continue
                data = resp.content
            if h and hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()!=h:
                raise ValueError('hash')
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True,parents=True)
                with dest.open('xb') as f:f.write(data)
            print(p,len(data),hashlib.sha256(data).hexdigest(),flush=True)
            return True
        except (OSError,ValueError,requests.RequestException) as e:
            print(p,i,type(e).__name__,flush=True)
            time.sleep(2**i)
    return False

def fetch(root,specs):
    with cf.ThreadPoolExecutor(10) as pool:
        ok=list(pool.map(lambda x:get(root,x),specs))
    print('verified',sum(ok),'of',len(ok))
    return all(ok)

if __name__=='__main__':
    root = Path(sys.argv[1])
    specs = []
    for s in seqs:
        for c in cams:
            metadata=root/'src'/(s+c+'.json')
            if not metadata.exists():
                metadata.parent.mkdir(exist_ok=True,parents=True)
                url=f'https://huggingface.co/api/datasets/seanlxh123/FusionTrack/tree/{rev}/labels/train/{s}/{c}?limit=200'
                r=requests.get(url,timeout=30)
                r.raise_for_status()
                metadata.write_bytes(r.content)
            entries=json.loads(metadata.read_text())
            for t in range(1,101):
                p=f'labels/train/{s}/{c}/{t:08}.txt'
                assert p==entries[t-1]['path']
                specs.append((p,entries[t-1]['oid']))
    plan=root/'window.json'
    text=json.dumps(specs,indent=1)
    if plan.exists():assert plan.read_text()==text
    else:plan.write_text(text)
    sys.exit(int(not fetch(root,specs)))
