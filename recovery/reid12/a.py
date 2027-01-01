from shared import *
import shared as h
history=Path('/tmp/ft11.mG9iAu5K/final')/dev/'raw'
oldtime={r['case']:r for r in original_rows('timeline')}
oldwin={r['case']:r for r in original_rows('windows')}
data0={}
bygroup={}
def measure(tag,m,z,local=False):
    assert not local
    u=z[-1]
    assert all(not v.requires_grad for v in z[:-1])
    if group=='G2':
        u=u.detach().clone().requires_grad_()
        z=z[:-1]+[u]
    if group=='G1':u.grad=None
    u.retain_grad()
    before=snap(u.grad)
    if group=='G2':
        seed(733)
        m.train()
        m.zero_grad(set_to_none=True)
        y,l1,l2=m(z,None)
        grad,=torch.autograd.grad(probe(y),u)
        sync()
        r=dict(grad=snap(grad),y=snap(y),loss=[l1.item(),l2.item()],raw=block(stack(z))[None])
    else:
        r=identity(tag,m,z,local=False)
        assert torch.equal(r['grad'],snap(u.grad))
    v=finite(r['grad'].flatten())
    prior=torch.zeros_like(v) if before is None else before.flatten()
    key=tag.rsplit('_',1)[0]
    obj='Rc' if tag.endswith('_Rc') else 'shared' if tag.endswith('_5_'+tag.split('_')[-1]) and '_c001_' in tag else 'single'
    bygroup[tag]=dict(grad=v,prior=prior,kind=desc(before)['kind'],obj=obj,y=r['y'],loss=torch.tensor(r['loss']),raw=fp(r['raw']),key=key)
    assert fp(r['raw'])==oldtime[tag]['input']
    return r
h.setup(733)
assert state(h.B)==original_rows('initial')[0]['bank'] and state(h.M['R3'])==original_rows('initial')[0]['model']
h.identity=measure
for group in ['G0','G1','G2','G3']:
    bygroup={}
    if group=='G3':
        body=src[src.index('def series('):src.index('def original(')]
        assert body.count("['R3','R6','R7','Rc']")==1
        exec(body.replace("['R3','R6','R7','Rc']","['Rc','R7','R6','R3']"),vars(h))
    plan=[[a],[a,b],[a,b,c,d],[a,c],[a,d],[a,b,c,d],[a],[a,b,c,d]]
    for name,seq in [('main',plan),('gap',[[a],[],[('c001',-1)],[a],[b,c],[a,b,c,d]]),('full',[[a]]*7)]:
        h.series(name,seq,h.B,full=True,execute=True)
    for real in [False,True]:
        for j,clock in enumerate([[100,101,102,103],[100,103,106,109],[100,101,105,110]]):
            h.series('time'+('raw' if real else 'clip')+str(j),[[a]]*4,h.B,times=clock if real else None,full=True,clock=clock,execute=True)
    assert bygroup.keys()==oldtime.keys()
    data0[group]=bygroup
    torch.save(bygroup,private/(group+'.pt'))
data.clear()
for group,rows in data0.items():
    sums={}
    for tag,r in rows.items():
        y=data0['G2'][tag]
        p=r['prior']
        key=(r['key'],r['obj'])
        ref=sums.get(key,torch.zeros_like(p)) if group in ['G0','G3'] else torch.zeros_like(p)
        sums[key]=ref+y['grad']
        v=r['grad']
        for label,x,t in [('prior',p,ref),('sum',v,sums[key]),('increment',v-p,y['grad']),('identity',r['y'],y['y']),('losses',r['loss'],y['loss'])]:
            audit(group+':'+tag,label,x,t)
        row('readings',case=tag,group=group,kind=r['kind'],before=float(p.double().norm()),after=float(v.double().norm()),after_kind=desc(v)['kind'],before_sha=fp(p),after_sha=fp(v),independent=fp(y['grad']),increment=fp(v-p),order=key[1])
        if group!='G0':continue
        file=history/(tag+'.pt')
        matched=None
        if file.is_file():
            saved=torch.load(file,map_location='cpu',weights_only=True)
            matched=torch.equal(v,saved['grad'].flatten()) and torch.equal(r['y'],saved['output'])
            audit('old:'+tag,'rawgrad',v,saved['grad'].flatten())
        w=oldwin[tag]
        audit('old:'+tag,'loss',r['loss'],torch.tensor([float(w['loss1']),float(w['loss2'])]))
        audit('old:'+tag,'norm',v.norm(),torch.tensor(float(oldtime[tag]['current_grad'])))
        row('errata',case=tag,scope=r['obj'],old=oldtime[tag]['current_grad'],g0=v.norm().item(),corrected=y['grad'].norm().item(),g3=data0['G3'][tag]['grad'].norm().item(),raw_match=matched,**metrics(v,y['grad']))
h.flush()
print('observations',len(data['errata']),'affected',sum(bool(r['bad']) for r in data['errata']),'unexplained',sum(bool(r['bad']) for r in data['math']))
# Independent leaf path in the previous driver (unchanged functions)
h.identity=identity
exec(src[src.index('def interventions('):src.index('for s in [733,734,735]:')],vars(h))
data.clear()
h.scaling()
old={i['case']:i for i in original_rows('scale')}
for r in data['scale']:
    assert abs(r['g']-float(old[r['case']]['g']))<=1e-5+1e-4*abs(r['g'])
    assert r['response']>0
assert not any(r['bad'] for r in data['math'])
with (out/'recheck.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(data['scale'][0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data['scale'])
