"""Full local and detached experiments; run after CPU entry."""
from native06 import *
assert gpu
decisions={}
def inputs_for_replay(raw):
    return {k:raw[k] for k in names+['refs']}

def diff_run(label,case,ref):
    a,g=case
    b,h=ref
    m=b['mask']
    assert torch.equal(a['up'],b['up'])
    for j in range(6):
        for k in ['mem','loc','weight','query','value']:
            key=k+str(j)
            regions(label+'/'+key,a[key],b[key],m)
        for k in ['@mem','@input','@query']:
            key=k+str(j)
            regions(label+'/grad'+key,g[key],h[key],m)
    for k in ['@src','@pos']:
        regions(label+'/grad'+k,g[k],h[k],m)
    for k,x in g.items():
        if k.startswith('@'):continue
        assert (x is None)==(h[k] is None)
        if x is not None:compare(label+'/param/'+k,x,h[k])

def forward_group(enc,group,tag,label):
    enc.zero_grad(set_to_none=True)
    z=build(tag,group)
    res=local(label,z,enc,enc is tr.encoder)
    if enc is not tr.encoder:
        # Inspect all shared upstream gradients as well as the independent encoder.
        ps={k:t for k,t in params().items() if 'tr.encoder.' not in k}
        before=grads(label+'_upstream',z,ps)
        save(label+'_upstream',before)
        res[1].update({k:v for k,v in before.items() if not k.startswith('@')})
    return res

vekey='back.view_embedding.view_embedding.weight'
def contrast(tag,a,b):
    r,g=b
    x,h=a
    m=x['mask']
    assert torch.equal(m,r['mask']) and torch.equal(r['src'],x['src'])
    assert h[vekey] is None and g[vekey] is not None
    for key in ['query0','loc0','weight0','input0','value0','mem0','mem5']:
        regions(tag+'/'+key,r[key],x[key],m)
    for j,(start,sz) in enumerate(zip(x['start'],x['shape'])):
        sl=slice(int(start),int(start+sz.prod()))
        for key in ['pos','query0','mem5']:
            regions(tag+f'/level{j}/'+key,r[key][:,sl],x[key][:,sl],m[:,sl])
    assert torch.equal(x['p3'],r['p3'])
    decisions[tag]=dict(query_changed=int((x['query0']!=r['query0']).count_nonzero()),
        loc_changed=int((x['loc0']!=r['loc0']).count_nonzero()),
        weight_changed=int((x['weight0']!=r['weight0']).count_nonzero()),
        valid_changed=int((x['mem5'][~m]!=r['mem5'][~m]).count_nonzero()),
        ve_grad=stat(g[vekey]),row_norms=g[vekey].norm(dim=1).tolist())
    print('response',tag,decisions[tag])

def test_full():
    pairs={}
    for tag in ('pair','single','wide'):
        for group in 'AB':
            label=tag+'_'+group
            main=forward_group(tr.encoder,group,tag,label)
            if group=='A':control=main
            else:contrast('VE_'+tag,control,main)
            if tag=='pair':
                pairs[group]=main
                repeat=forward_group(tr.encoder,group,tag,label+'_repeat')
                diff_run('repeat_'+group,repeat,main)
                operator_test('op_'+group,main[0])
            flush_all()
    for group in ['swap','perm']:
        z=forward_group(tr.encoder,group,'pair','pair_'+group)[0]
        for k in ['src','mask','pos','query0','loc0','weight0','mem5']:
            x=z[k].flip(0) if group=='perm' else z[k]
            compare('order/'+group+'/'+k,x,pairs['B'][0][k])
    return pairs

def replay(enc,group,suffix):
    p=read(out/('entry_pair_'+group+'.pt'))
    c=read(out.parent/'cpu'/('entry_pair_'+group+'.pt'))
    for k in ('mask','shape','start','ratio','refs'):
        assert compare('gate/'+suffix+group+'/'+k,p[k],c[k],k not in ['ratio','refs'])
    m=p['mask']
    versions=['base','repeat','all','valid_src','pad_src','valid_pos','pad_pos','inject_src','inject_pos']
    for case in versions:
        reset()
        enc.zero_grad(set_to_none=True)
        label=suffix+'_'+group+'_'+case
        parts=inputs_for_replay(p)
        for k in ['src','pos']:
            x=p[k].clone()
            if case=='all':
                x=c[k].clone()
            elif case.endswith('_'+k):
                use=~m if case.startswith('valid') else m
                if case.startswith('inject'):x[use]+=0.125
                else:x[use]=c[k][use]
            parts[k]=x
            regions('hit/'+label+'/'+k,x,p[k],m)
        for k,x in parts.items():
            parts[k]=x.to(dev).detach().requires_grad_(k in ['src','pos'])
            assert torch.equal(host(parts[k]),x)
        result=local(label,parts,enc,full=False)
        if case=='base':
            ref=result
            live=read(out/(('pair_' if suffix=='base' else 'sensitive_')+group+'.pt'))
            regions('live/'+label,result[0]['mem5'],live['raw']['mem5'],m)
        else:diff_run('replay/'+label,result,ref)
        assert hashes(enc)==enc_hash[suffix]
    flush_all()

def projection():
    # One upstream comparison suffices only if A and B raw features are identical.
    a=read(out/'entry_pair_A.pt')
    b=read(out/'entry_pair_B.pt')
    c=read(out.parent/'cpu/entry_pair_A.pt')
    assert all(torch.equal(a['raw'+str(j)],b['raw'+str(j)]) for j in range(3))
    for version in ['native','cpu_pad','injected_pad']:
        reset()
        record={}
        for j,proj in enumerate(projs):
            i=str(min(j,2))
            raw=a['raw'+i]
            m=a['mask'+i]
            x=raw.clone().permute(0,2,3,1)
            if version=='cpu_pad':x[m]=c['raw'+i].permute(0,2,3,1)[m]
            if version=='injected_pad':x[m]+=((torch.arange(x.shape[-1])%17)-8).float()/16
            assert torch.equal(x[~m],raw.permute(0,2,3,1)[~m])
            y=x.permute(0,3,1,2).contiguous().to(dev).requires_grad_()
            conv=proj[0](y)
            norm=proj[1](conv)
            sync()
            for key,t in [('raw',y),('conv',conv),('proj',norm)]:
                record[key+str(j)]=host(t)
                ref=a['raw'+i] if key=='raw' else a[key+str(j)]
                regions('projection/'+version+'/'+key+str(j),host(t).permute(0,2,3,1),
                        ref.permute(0,2,3,1),a['mask'+(i if key=='raw' else str(j))])
        save('proj_'+version,record)
        checkstate()

def flush_all():
    dump('native.json',logs)
    dump('decisions.json',decisions)
    dump('layout.json',events)
    flush()

def init_report(enc):
    return {n:dict(**stat(p),sha256=digest(p)) for n,p in enc.named_parameters()
            if 'sampling_offsets' in n or 'attention_weights' in n}

def diagnostic():
    enc=copy.deepcopy(tr.encoder)
    gen=torch.Generator().manual_seed(733)
    with torch.no_grad():
        for layer in enc.layers:
            for linear in (layer.self_attn.sampling_offsets,layer.self_attn.attention_weights):
                linear.weight.copy_(torch.randn(linear.weight.shape,generator=gen)*.001)
    enc_hash['sensitive']=hashes(enc)
    dump('sensitive.json',init_report(enc))
    save('sensitivity_state',enc.state_dict())
    for group in 'AB':
        pair=forward_group(enc,group,'pair','sensitive_'+group)
        if group=='A':a=pair
        else:
            contrast('VE_sensitive',a,pair)
            operator_test('op_sensitive',pair[0])
        assert hashes(enc)==enc_hash['sensitive']
    flush_all()
    return enc

def run():
    entry()
    flush_all()
    enc_hash['base']=hashes(tr.encoder)
    dump('initial.json',init_report(tr.encoder))
    test_full()
    projection()
    for group in 'AB':replay(tr.encoder,group,'base')
    sens=diagnostic()
    for group in 'AB':replay(sens,group,'sensitive')

enc_hash={}
try:run()
finally:flush_all()
