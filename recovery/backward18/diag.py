"""Separate graphs for causal and source measurements."""
import torch
probes={}
def insert(cs,result,device):
    for v,c in cs.items():
        def source(*args,v=v,c=c,orig=c.get_loss_box,**kw):
            l,h=orig(*args,**kw)
            if 'aux_outputs' in kw['outputs']:
                key=v+str(len(c.n_gts))
                assert key not in probes
                z=torch.zeros((),device=device,requires_grad=True)
                probes[key]=z
                h=h+z
            return l,h
        c.get_loss_box=source

def diagnose(g,T,L):
    d=g['result'];cache=g['cache'];params=g['params'];kind=g['kind']
    def grad(y,xs,rows=None):
        live={k:x for k,x in xs.items() if x.requires_grad}
        grads=dict(zip(live,torch.autograd.grad(y,list(live.values()),allow_unused=True,retain_graph=True)))
        report={}
        for k,x in xs.items():
            t=grads.get(k)
            a=dict(link=g['link'](x),shape=list(x.shape),all=g['summary'](t))
            if rows and k in rows:
                a['row']=g['summary'](None if t is None else t[rows[k]])
            if t is not None and t.numel()==1:a['signed']=float(t)
            report[k]=a
        return report
    def numerator(parts):
        return sum(5*a+2*h+2*l for a,h,l in parts)
    if kind=='probe':
        assert set(probes)==set(cache)
        d['probe']={'T':grad(T,probes),'L':grad(L,probes)}
        return
    reps={k:params[k] for k in ['class_embed.5.weight','transformer.decoder.bbox_embed.5.layers.2.weight',
        'transformer.decoder.layers.5.norm1.weight','transformer.encoder.layers.5.norm1.weight',
        'backbone.backbone.backbone.layer4.2.conv3.weight','query_updater.query_feat_ffn.linear2.weight',
        *['feature_projs.%d.0.weight'%i for i in range(4)]]}
    if kind=='cell':
        d['direct']=grad(T,{f'{k}/{i}/{j}':x for k,c in cache.items() for i,part in enumerate(c['parts']) for j,x in enumerate(part)})
        d['cell_grad']={}
        for k,c in cache.items():
            xs=dict(reps)
            for i,o in enumerate([c['p']]+c['p']['aux_outputs']):
                for name in ('pred_logits','pred_bboxes'):xs[name+str(i)]=o[name]
            s=numerator(c['parts'])
            d['cell_grad'][k]=dict(S=float(s.detach()),grad=grad(s,xs))
        return
    a=cache['c0020'];b=cache['c0021'];sel=d['chosen']
    r=sel['r'];q=sel['q'];p=a['p']
    assert d['cells']['c0021']['old']['matched_idx'][r]==sel['next']
    xs=dict(query=a['hist'].query_embed,feat=a['feat'],output=p['outputs'],
          auxquery=p['aux_outputs'][-1]['queries'],ref=p['last_ref_pts'],
          **{'class_embed.0.weight':params['class_embed.0.weight']},**reps)
    rows=dict(query=r,feat=r,output=(0,q),auxquery=(0,q),ref=(0,q))
    d['cross']={}
    for name,y in [('main',numerator(b['parts'][:1])),('aux0',b['terms'][1][300:].sum())]:
        d['cross'][name]=dict(loss=float(y.detach()),grad=grad(y,xs,rows))
