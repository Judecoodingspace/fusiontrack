"""Compare JSON metadata only. No weight parser or automatic remapping."""
import csv, hashlib, json, math, re, sys
from collections import defaultdict
from pathlib import Path

old=Path('experiments/13')
def read(p):
    p=Path(p)
    if p.suffix!='.json':
        raise ValueError('JSON only')
    def unique(pairs):
        d=dict(pairs)
        if len(d)!=len(pairs):
            raise ValueError('duplicate key')
        return d
    return json.loads(p.read_text(),object_pairs_hook=unique)

def group(k):
    if 'bbox_embed.' in k:return 'bbox_embed'
    if 'view_embedding.' in k:return 'VE'
    if k.startswith('transformer.'):return '.'.join(k.split('.')[:2])
    return k.split('.')[0]

def compare(reg,c):
    t=read(old/'state.json')
    assert reg.keys()==t.keys()
    for k,(s,d,h) in c.items():
        if not isinstance(s,list) or not all(type(i)==int and i>=0 for i in s) or not isinstance(d,str) or not re.fullmatch('[a-f0-9]{64}',h):
            raise ValueError(k)
    both=c.keys() & t.keys()
    r=dict(missing=sorted(t.keys()-c.keys()),extra=sorted(c.keys()-t.keys()),
           prefixed=sorted(k for k in c if k.startswith('module.') and k[7:] in t),
           shape={k:c[k][0] for k in sorted(both) if c[k][0]!=t[k][0]},
           dtype={k:c[k][1] for k in sorted(both) if c[k][1]!=t[k][1]})
    good=both-r['shape'].keys()-r['dtype'].keys()
    r['matched']=sorted(good)
    r['conflicts']=[]
    paths=defaultdict(list)
    for k,(_,a,n) in reg.items():
        assert n==math.prod(t[k][0])
        paths[a].append(k)
    mods=defaultdict(lambda:dict(keys=0,matched=0,objects=0,covered=0,elements=0,covered_elements=0))
    for a,keys in paths.items():
        conflict=len({c[k][2] for k in keys if k in c})>1
        if conflict:r['conflicts'].append(keys)
        ok=not conflict and set(keys)<=good
        typ,_,n=reg[a]
        for m in [group(a)+':'+typ,'ALL:'+typ]:
            row=mods[m]
            for k,v in zip(row,[len(keys),len(set(keys)&good),1,int(ok),n,n*ok]):
                row[k]+=v
    for row in mods.values():
        row.update(key_ratio=row['matched']/row['keys'],element_ratio=row['covered_elements']/row['elements'],
                   complete=row['covered']==row['objects'])
    r['modules']=dict(mods)
    r['compatible']=not any(r[k] for k in ['missing','extra','shape','dtype','conflicts'])
    return r

def config(name):
    src=Path('FusionTrack_code/configs/'+name+'_uav_multiview_reid.yaml').read_text()
    return {k:float(v) for k,v in re.findall(r'^([A-Z_]+):[ \t]*([0-9.]+)\b',src,re.M)}

def decoder(n,entry,native,full,end,mask):
    c=config('train')
    d,l,m=[int(c[k]) for k in ('NUM_DET_QUERIES','NUM_DEC_LAYERS','MERGE_DET_TRACK_LAYER')]
    q=d+n
    return (type(n)==int and n>=0 and entry==end==q and full==[q]*l
            and native==[d if i<m else q for i in range(l)]
            and len(mask)==q and all(x is False for x in mask))

def lifecycle(score,miss,overlap,area):
    c=config('submit')
    miss=miss+1 if score<c['TRACK_SCORE_THRESH'] else 0
    old_live=miss<c['MISS_TOLERANCE']
    birth=score>=c['DET_SCORE_THRESH'] and overlap<=.5
    update=score>config('train')['UPDATE_THRESH']
    visible=score>c['RESULT_SCORE_THRESH'] and area>100
    return [score,miss,overlap,area,old_live,birth,old_live and update,birth and update,
            old_live and visible,birth and visible]

def table(file,rows):
    with file.open('w',newline='') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)

def save(file,obj):
    file.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False)+'\n')

def run(e):
    reg=read(e/'registry.json')
    t=read(old/'state.json')
    base=compare(reg,t)
    modules=base['modules']
    table(e/'modules.csv',[['module',*next(iter(modules.values()))]]+[[k,*v.values()] for k,v in modules.items()])
    pairs=[[a,k,t[k][2]==t[a][2]] for k,(_,a,_) in reg.items() if a!=k]
    table(e/'aliases.csv',[['first','second','same_hash']]+pairs)
    trials={}
    for label,key,change in [
        ('self',None,None),('head','class_embed.0.weight',None),
        ('queries','det_query_embed',[299,256]),('class','class_embed.1.bias',[2]),
        ('updater',next(k for k in t if k.startswith('query_updater.')),None),
        ('prefix',None,None),('extra',None,None),('alias',pairs[0][1],'digest'),
        ('view','backbone.view_embedding.view_embedding.weight',None),
        ('rows','backbone.view_embedding.view_embedding.weight',[2,256]),
        ('dtype','det_anchor','torch.float16')]:
        c=t.copy()
        if label=='prefix':c={'module.'+k:v for k,v in t.items()}
        if label=='extra':c['query_reid.weight']=t['det_anchor']
        if key:
            s,d,h=c.pop(key)
            if change:c[key]=[change if isinstance(change,list) else s,change if label=='dtype' else d,'f'*64 if label=='alias' else h]
        r=compare(reg,c)
        trials[label]={k:(len(v) if k in ['matched','missing','extra','prefixed'] else v) for k,v in r.items() if k!='modules'}
        trials[label].update(target=key,parameters=r['modules']['ALL:parameter'],incomplete=[k for k,v in r['modules'].items() if not v['complete']])
    save(e/'controls.json',trials)
    rows=[['N','case','entry','native','full','end','masked','accepted']]
    for n in [0,1,2,7,53]:
        q=n+300
        for kind in ['correct','uniform','late_drop','output_drop','mask','layer_drop']:
            args=[q,[300]+[q]*5,[q]*6,q,[False]*q]
            if kind=='uniform':args[1][0]=q
            if kind=='late_drop':args[1][5]=300
            if kind=='output_drop':args[3]=300
            if kind=='mask':args[4][-1]=True
            if kind=='layer_drop':args[2][0]=300
            rows.append([n,kind,*args[:4],sum(args[4]),decoder(n,*args)])
    table(e/'decoder.csv',rows)
    table(e/'thresholds.csv',[['score','miss_after','old_iou','area','keep_old','birth_after_nms','old_update','new_update','old_visible','new_visible']]+
        [lifecycle(s,m,i,a) for s in [.49999,.5,.50001] for m in [0,29] for i in [0,.5,.50001] for a in [100,101]])
    heads={}
    for i in range(6):
        prefix=f'bbox_embed.{i}.layers.2.'
        heads[i]={}
        for part in ('weight','bias'):
            k=prefix+part
            s,d,h=t[k]
            heads[i][part]=dict(sha=h,zero=h==hashlib.sha256(bytes(math.prod(s)*4)).hexdigest(),in_zero=k in read(old/'zero.json'))
        heads[i]['events']=[x['outputs'][0] for x in read(old/'F0_c001_1.json')['events'] if x['module']==f'box{i}']
    save(e/'heads.json',heads)

if __name__=='__main__':
    e=Path(sys.argv[1])
    if len(sys.argv)==2:run(e)
    else:print(json.dumps(compare(read(e/'registry.json'),read(sys.argv[2])),indent=1))
