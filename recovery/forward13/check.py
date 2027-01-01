"""Offline audit of public evidence without torch."""
import csv,json,sys,math,hashlib
from pathlib import Path
from collections import Counter
p=Path(sys.argv[1])
def load(key):
    return json.loads((p/(key+'.json')).read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
with open('experiments/01/statistics/manifest.csv') as f:
    files={r['path']:r for r in csv.DictReader(f)}
imgs=load('images')
cams=['c001','c002']
layers=[k+str(i) for k in ['enc','dec'] for i in range(6)]
assert len(set(r['input'] for r in imgs.values()))==4
for c in cams:
    for t in (1,2):
        im=imgs[f'{c}_{t}']
        key=f'images/train/S10P1/{c}/{t:08}.jpg'
        f=files[key]
        assert im['path']==key and im['bytes']==int(f['bytes']) and im['revision']==f['revision'] and im['sha']==f['git_blob_sha1_or_lfs_sha256']
        assert im['decoded']==[1,1080,1920,3] and im['resized']==[1,3,800,1422] and im['padded']==[1,3,800,1440] and im['pad']==14400
assert load('model')['initial']==load('end')['state']==sha(json.dumps(load('state'),sort_keys=True).encode())
assert not load('end')['grad'] and not load('end')['errors']
assert load('model')['name']=='models.fusiontrack.FusionTrack' and not load('model')['internal']
assert load('environment_run')['sha']=='cb41957f79428459ec8988a9f3681a1b311bcf9743d15e0b57ba6fad24f850a4'
assert load('model')['table']==[4,256] and not load('model')['training']
def valid(x):
    assert x['finite'] and all(math.isfinite(x[k]) for k in ['minimum','mean','maximum'])
    assert len(x['sha'])==64 and x['maximum']>=x['minimum']
def verify(name,d):
    mode,cam,i=name.split('_')
    expected=cams.index(cam) if mode.startswith('F1') else None
    assert d['case']==name and d['view']==cam and str(d['i'])==i and d['input']==imgs[cam+'_'+i]['input']
    assert d['view_id']==expected and d['ve']==([] if expected is None else [[expected]]*3)
    n=d['n']
    assert n==0 if i=='1' else n==tracking[f'{mode}_{cam}_1']['carry']
    q=300+n
    assert d['ref']['shape']==[1,q,4] and d['query']['shape']==[1,q,256]
    valid(d['ref']);valid(d['query'])
    assert [r[0] for r in d['native']]==layers and d['returns']==12
    for mod,v,loc in d['native']:
        assert v==[1,23924,8,32] and loc==[1,23924 if mod.startswith('enc') else q,8,4,4,2]
    assert len(d['levels'])==4
    for v,(h,w,num) in zip(d['levels'],[(100,180,200),(50,90,50),(25,45,0),(13,23,0)]):
        assert v['mask']['shape']==[1,h,w] and v['pad']==num and not v['add']['bad']
        valid(v['mask'])
        for k in ['spatial','pos','src']:
            valid(v[k])
            assert v[k]['shape']==[1,256,h,w]
    counts=Counter(x['module'] for x in d['events'])
    assert counts['pe']==4 and counts['ve']==len(d['ve'])
    assert all(counts[k]==1 for k in layers+['backbone','encoder','decoder','transformer']+['proj'+str(j) for j in range(4)])
    assert all(counts['cls'+str(j)]==1 and counts['box'+str(j)]==2 for j in range(6))
    assert d['events'][0]['inputs'][0]['sha']==d['input']
    for e in d['events']:
        for v in e['inputs']+e['outputs']:valid(v)
    out=d['outputs']
    assert d['aux']==5
    for v in out.values():valid(v)
    for j in range(6):
        pre='' if j==5 else 'aux'+str(j)+'.'
        for k,m in [('pred_logits',1),('pred_bboxes',4),('outputs' if j==5 else 'queries',256)]:
            v=out[pre+k]
            assert v['shape']==[1,q,m] and v['dtype']=='torch.float32' and v['device']=='cuda:0'
        box=out[pre+'pred_bboxes']
        assert 0<=box['minimum']<=box['maximum']<=1
        mask=out[pre+'query_mask']
        assert mask['shape']==[1,q] and mask['dtype']=='torch.bool' and mask['maximum']==0
    assert d['peak']>0 and d['seconds']>0
tracking=load('tracking')
cmp=load('comparisons')
cases=[]
for mode in ['F0','F1']:
    for cam in cams:
        for suffix in ['_1','_2','F2_1','F3_1']:
            part,i=suffix.split('_')
            name=mode+part+'_'+cam+'_'+i
            x=load(name)
            verify(name,x)
            cases.append(x)
            if part:
                for k in list(x['outputs'])+['src'+str(j) for j in range(4)]+['pos'+str(j) for j in range(4)]:assert cmp[name][k]['bad']==0
            else:
                t=tracking[name]
                assert t['threshold']==0.5 and t['isolated'] and t['updater']==1 and t['count']==300
                assert (t['passed']>0)==(t['maximum']>=t['threshold'])
                assert t['carry']==len(t['ids']) and (t['passed']>0)==bool(t['nms'])
        for j in range(4):
            assert not cmp['VE_'+cam]['src'+str(j)]['bad']
            assert bool(cmp['VE_'+cam]['pos'+str(j)]['bad'])==(j<3)
    assert cmp[mode+'_images']['src0']['bad'] and cmp[mode+'_images']['pred_logits']['bad']
print('完整前向',len(cases),'原生返回',sum(x['returns'] for x in cases),'首帧续轨',sum(t['carry'] for k,t in tracking.items() if k.endswith('_1')))
assert load('end')['order']==[m+'_'+c+'_1' for m in ['F0','F1','F0F2','F0F3','F1F2','F1F3'] for c in (cams[::-1] if m.endswith('F3') else cams)]+[m+'_'+c+'_2' for m in ['F0','F1'] for c in cams]
for case in cases:
    assert len(case['native_inputs'])==12
    for (_,vs,ls),group in zip(case['native'],case['native_inputs']):
        assert [v['shape'] for v in group]==[vs,ls,ls[:-1]]
        for v in group:
            valid(v)
            assert v['device']=='cuda:0' and v['dtype']=='torch.float32'
