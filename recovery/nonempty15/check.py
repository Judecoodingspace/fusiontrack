"""Public evidence verifier. Run without -O; standard library only."""
import sys,json,hashlib,math,struct,copy
from pathlib import Path
assert __debug__
e=Path(sys.argv[1]) if len(sys.argv)>1 else Path('experiments/15')
def read(k):return json.loads((e/(k+'.json')).read_text())
def digest(xs):return hashlib.sha256(struct.pack('<'+'f'*len(xs),*xs)).hexdigest()
def tol(x,y):return abs(x-y)<=1e-5+1e-4*abs(y)
def ok(v):assert v[1]==0 and all(math.isfinite(i) for i in v)
def finite(x):
    if isinstance(x,dict):x=list(x.values())
    if isinstance(x,list):
        for v in x:finite(v)
    if isinstance(x,float):assert math.isfinite(x)
def verify_frame(d):
    finite(d)
    n=d['n'];q=300+n
    assert len(d['before'])==n and not d['masked'] and d['aux_count']==5
    assert d['suffix']==[[r['query_embed'],digest(r['ref_pts'])] for r in d['before']]
    assert d['track_consumer']==[r['query_embed'] for r in d['before']]
    assert d['pass0'][2]==0
    for k,width in [('pred_logits',1),('pred_bboxes',4),('outputs',256)]:
        assert d['natural'][k][0]==[1,q,width]
    assert d['natural']['query_mask'][0]==[1,q]
    assert d['entry']['Dtgt']==d['entry']['Tquery_embed'] and d['entry']['Dtgt'][0]==[1,q,256]
    assert d['entry']['Tref_pts'][0]==[1,q,4]
    assert d['returns']==[t+str(j) for t in 'ed' for j in range(6)]==[a[0] for a in d['native']]
    assert d['boxorder']==['box'+str(i) for i in range(6)]*2
    ok(d['sigmoid'])
    for i,(_,v,l,w) in enumerate(d['native']):
        count=23924 if i<6 else 300 if i==6 else q
        assert v[0]==[1,23924,8,32] and l[0]==[1,count,8,4,4,2] and w[0]==l[0][:-1]
    assert len(d['layers'])==6
    for j,row in enumerate(d['layers']):
        assert row['full'][0]==[1,q,256] and row['cross'][0]==[1,q if j else 300,256]
        assert row['input']==(d['layers'][j-1]['full'] if j else d['entry']['Dtgt'])
        for k in ['scale','crossref','update','prediction']:ok(row[k])
        assert row['delta']==row['second']
    assert d['layers'][-1]['full']==d['natural']['outputs']
def verify_post(l):
    finite(l)
    assert l['updater']==1
    target=[r for r in l['old'] if r['id']>=0]+l['born']
    assert [r['id'] for r in target]==[r['id'] for r in l['end']]
    assert l['after_counter']==l['counter']+len(l['born'])
    assert l['high']==[r['scores'][0]>.5 for r in target]
    assert l['visible']==[r['id'] for r,a in zip(target,l['area']) if a>100 and r['scores'][0]>.5]
    for edit,s in zip(l['edits'],l['actual']):assert tol(s,edit[1]) and tol(s,1/(1+math.exp(-edit[3][0])))
    for c in l['checks'].values():
        ok(c['error']);assert c['low_exact']
    for j,(p,r) in enumerate(zip(target,l['end'])):
        for key in ('ids','labels','boxes','logits','scores','output_embed','disappear_time'):assert p[key]==r[key]
        high=l['high'][j]
        a,b,c=l['memory_sample'][j]
        assert tol(c,.99*a+.01*b if high else a)
        a,b,c=l['query_sample'][j]
        assert c==(b if high else a)
        if high:
            assert r['last_output']==r['output_embed']
            for x,y in zip(p['boxes'],r['ref_pts']):assert tol(y,math.log(max(x,1e-5)/max(1-x,1e-5)))
        else:
            assert r['ref_pts']==p['ref_pts'] and r['query_embed']==p['query_embed']
def series(label,cam):
    log=read(label)
    return [(read(f'{label}_{cam}_{i}'),log[f'{label}_{cam}_{i}']) for i in [1,2,3]]
def verify_chain(chain,core=False):
    prev=[]
    for d,l in chain:
        verify_frame(d);verify_post(l)
        assert d['before']==prev==l['start'] and l['isolated'] and l['same_input']
        assert d['image']==read('images')[d['cam']+'_'+str(d['i'])]['input']
        prev=l['end']
    if core:
        a,b,c=[l['end'] for _,l in chain]
        assert len(a)==2 and [r['id'] for r in a]==[r['id'] for r in b]==[r['id'] for r in c]
        assert all(chain[1][1]['high'])
        for x,y in zip(a,b):
            assert x['query_embed']!=y['query_embed'] and x['ref_pts']!=y['ref_pts']
def local(l):
    return [l['local'],[{k:v for k,v in r.items() if k not in ('id','ids')} for r in l['end']]]
def main():
    cfg=read('config')
    assert cfg['initial']==cfg['old']==read('end')['state'] and read('end')['no_grad'] and not read('errors')
    for mode in ('cpu','ppu'):
        op=read(mode)
        assert op['kernel'] and len(op['ops'])==len(op['container'])==10 and not op['errors']
        for k,r in op['ops'].items():
            assert r['keep']==r['ref'] or k=='tie' and r['keep'] in [[0],[1]]
            assert all(m[3] and m[0]==op['device'] for m in r['meta'])
            for x,y in zip(r['actual'],r['expected']):assert all(tol(a,b) for a,b in zip(x,y))
        assert all(all(r['rows'].values()) for r in op['container'].values())
    for k,x in read('cpu')['ops'].items():
        y=read('ppu')['ops'][k]
        if k!='tie':assert x['keep']==y['keep']
        assert x['actual']==y['actual']
    for label in ['life','risk','removals']:
        for k,r in read(label).items():
            verify_post(r)
            if label=='life':
                p=r['actual'][0]
                new=k.startswith('new')
                assert len(r['end'])==(not new or p>=.5)
                assert bool(r['nms'])==(new and p>=.5)
                if not new:assert r['end'][0]['disappear_time']==(3 if p<.5 else 0)
            if label=='risk':
                assert r['nms']==[[0]]
                if r['old']:
                    u=r['iou'][0]
                    assert u['ids']==[a['id'] for a in r['old']]
                    assert tol(u['matrix'][0][0],r['edits'][0][3][1][2]*4)
                    assert bool(r['born'])==(max(u['matrix'][0])<=.5)
                else:assert len(r['born'])==1
    assert len(read('risk'))==20 and len(read('life'))==10
    case=read('risk')['n1_m29_s0.49_w0.1275']
    assert case['iou'][0]['ids']==[-1] and not case['end']
    for k,l in read('removals').items():
        d=read(k+'next');verify_frame(d);assert d['before']==l['end']
    for k in ['source1next','causeq','causer','causeempty','causestale','causerepeat']:verify_frame(read(k))
    core=series('single','c001')
    verify_chain(core,True)
    counts=set()
    for cam in ('c001','c002'):
        ref=series('single' if cam=='c001' else 'solo',cam)
        for key in ['natural','direct','reverse','one','grow']+(['single','large'] if cam=='c001' else ['solo']):
            seq=series(key,cam)
            verify_chain(seq)
            for (d,l),(y,v) in zip(seq,ref):
                counts.add(d['n'])
                if key=='natural':assert not l['edits'] and not d['pass_rows'] and not l['end']
                if key in ('direct','reverse') or cam=='c002' and key in ('one','grow'):
                    assert local(v)==local(l) and d['natural']==y['natural']
    assert counts==set(range(5))
    for k,v in read('causes').items():
        if k in ('repeat','plain'):assert all(w[1]==0 for w in v.values())
        if k in ('q','r','stale'):assert v['cross1query'][1] and v['outputs'][1]
    rejected=[]
    for key in ['swap','wrong_query','not_updated','stale','ref','merge','nan','polluted']:
        x=copy.deepcopy(core)
        d,l=x[-1]
        if key=='swap':d['suffix'].reverse()
        if key=='wrong_query':d['suffix'][0][0]=d['suffix'][1][0]
        if key=='not_updated':x[1][1]['high'][0]=False
        if key=='stale':d['before']=x[0][1]['end']
        if key=='ref':d['suffix'][0].pop()
        if key=='merge':d['native'][6][2][0][1]=302
        if key=='nan':d['natural']['outputs'][2]=float('nan')
        if key=='polluted':l['isolated']=False
        try:verify_chain(x,True)
        except AssertionError:rejected.append(key)
    assert len(rejected)==8
    print('OK N',sorted(counts),'rejected',rejected)
if __name__=='__main__':main()
