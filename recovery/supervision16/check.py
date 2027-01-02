"""公开 JSON 的独立复算；故意保留观察到的负结果作为回归哨兵。"""
import sys,math,json,csv,io
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('experiments/16')
def load(key):
    return json.loads((root/(key+'.json')).read_text())
def eq(a,b):
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-5+1e-4*abs(b),(a,b)
def rect(p,q):
    def xywh(r):
        x,y,w,h=r
        return x-w*.5,y-h*.5,x+w*.5,y+h*.5
    a,b=map(xywh,(p,q))
    inter=outer=1.
    for j in (0,1):
        inter*=max(0,min(a[j+2],b[j+2])-max(a[j],b[j]))
        outer*=max(a[j+2],b[j+2])-min(a[j],b[j])
    u=p[2]*p[3]+q[2]*q[3]-inter
    return math.dist([p[0],p[1]],[q[0],q[1]]),[sum(map(lambda x,y:abs(x-y),p,q)),1-inter/u+(outer-u)/outer,inter/u]
def num(d):
    return sum(x*(5 if 'l1' in k else 2) for k,x in d.items())
def track(run):
    return sum(a[0] for a in run['frames'])
def target(run):
    return run['frames'][-1][2]
def coeff(n):
    a=1/max(1,sum(n))
    return [a+1/max(1,n[0]),a]
s=load('status')
assert s['before']==s['after'] and s['after'][2]==0 and s['training'] and s['updater'] and not s['grad']
assert len(load('manifest'))==8
table=io.StringIO()
writer=csv.writer(table,lineterminator='\n')
writer.writerow('mode order cam frame n weighted_increment cumulative prefix read track_coefficient objective_coefficient log_coefficient'.split())
for m in ['A0','A1']:
    data=load(m)['records']
    b=load(m+'_match')
    for key,d in data.items():
        assert b[key]['repeat'] and d['geometry'][0]==d['normalization'][0]==d['area_check'][0]==0
        assert d['ids']==b[key]['gt_ids']
        if key.endswith('1'):
            prev=b[key[:-1]+'0']
            assert prev['next_query']==b[key]['meta']['query'] and prev['updated']==b[key]['meta']['input']
    for key,r in b.items():
        assert len(r['layers'])==6
        frame=int(key.endswith('1'))
        gt=[a['box'] for a in data['c002'+str(frame)]['duplicate']]
        if key.startswith('swap'):gt.reverse()
        for i,w in enumerate(r['layers']):
            rows=[w['subset'][j] for j in w['hungarian']]
            assert rows==w['direct'][:len(rows)] and len(set(rows))==len(rows)==len(w['subset'])
            assert len(set(w['queries']))==len(w['queries'])==len(w['final'])==len(w['direct'])
            assert w['errors']==sum(x!=y for x,y in zip(w['direct'],w['final']))
            for a,z in zip(w['actual'],w['by_final']):eq(a,z)
            if key.startswith(('c001','unique')) or i==1:assert w['errors']==0
            if key.startswith(('c002','swap','positive')) and i!=1:assert w['errors']==1
            if key.startswith('c002') and i!=1:assert w['final'].count(1)==2 and 0 not in w['final']
            if not key.startswith('c001'):
                adj=[0.,0.,0.]
                for f in w['focus']:
                    for label,j in [('used','final'),('direct','row')]:
                        _,vals=rect(f['pred'],gt[f[j]])
                        for a,z in zip(vals,f[label]):eq(a,z)
                    for j in (0,1):adj[j]+=f['used'][j]-f['direct'][j]
                for a,z,h in zip(w['by_final'],w['by_row'],adj):eq(a,z+h)
        if key.startswith('c00'):
            for j,label in enumerate(['box_l1_loss','box_giou_loss','label_focal_loss']):
                for prefix,layers in [('',r['layers'][:1]),('aux_',r['layers'][1:])]:
                    name=prefix+label
                    eq(r['prefix'][name],sum(x['actual'][j] for x in layers)+(b[key[:4]+'0']['prefix'][name] if frame else 0))
    assert b['positive1']['meta']['query']==b['positive0']['next_query']
    assert 0 in b['positive1']['meta']['input']['ids']
    for kind in ['swap','unique']:
        for t in (0,1):
            for a,z in zip(b[kind+('1' if t else '')]['layers'],b['c002'+str(t)]['layers']):
                assert a['geometry']==z['geometry']
    print(m,'duplicate distance/metrics',rect(*[a['box'] for a in data['c0020']['duplicate']]))
    d=load(m+'_loss')
    runs=d['runs']
    assert len(runs)==29
    om=d['omega']
    scale=.5*math.exp(-om['omega1'])
    reg=.5*(om['omega1']+om['omega2'])
    for k,r in runs.items():
        v=r['order'][-1]
        calls=[]
        clip=0
        for i,(a,total,c,n) in enumerate(r['frames']):
            if not k.startswith('D'):calls.extend([[cam,'process_single_frame',i+1] for cam in r['order']])
            calls.extend([[v,f,i+1] for f in ['get_mean_by_n_gts','get_sum_loss_dict']])
            z=r['prefix'][v+str(i)]
            div=max(1,sum(z['n']))
            for j,x in z['mean'].items():eq(x,z['loss'][j]/div)
            eq(a,num(z['loss'])/div)
            eq(total,scale*a+reg)
            clip+=scale*a+reg
            eq(c,clip)
            assert n==1 and r['log_items'][2*i:2*i+2]==[a,a]
        assert calls==r['calls']
        eq(r['log'],track(r)*2)
    for k in ('F','R','D22','D23','D02','D20','D00'):
        r=runs[k]
        for v in (r['order'] if len(k)==1 else ['c002']):
            p,q=[r['prefix'][v+str(i)] for i in [0,1]]
            S=num(p['loss']),num(q['loss'])-num(p['loss'])
            n=q['n']
            a,b1=[x/max(1,y) for x,y in zip(S,n)]
            full=sum(S)/max(1,sum(n))
            read=v==r['order'][-1]
            print(m,k,v,S,'clip/frame/prefix',full,a+b1,a+full,'observed',track(r),target(r),r['log'])
            if read:eq(track(r),a+full)
            if len(k)==1:
                h=runs[k+'width'+v]
                assert abs(num(h['prefix'][v+'0']['loss'])-S[0])>1e-4
                assert (target(h)!=target(r))==read
            for i in (0,1):
                plus=runs[k+(v if len(k)==1 else '')+str(i)]
                delta=[(f(plus)-f(r))/256 for f in (track,target,lambda x:x['log'])]
                for j in range(2):
                    for u in r['order']:
                        z=u+str(j)
                        eq(num(plus['prefix'][z]['loss'])-num(r['prefix'][z]['loss']),256 if u==v and j>=i else 0)
                for x,y in zip(delta,[1,scale,2]):eq(x,coeff(n)[i]*read*y)
                writer.writerow([m,k,v,i+1,n[i],S[i],sum(S[:i+1]),[a,full][i],(2-i)*read,*delta])
if '--write' in sys.argv:(root/'matrix.csv').write_text(table.getvalue())
else:assert (root/'matrix.csv').read_text()==table.getvalue()
print('verified')
