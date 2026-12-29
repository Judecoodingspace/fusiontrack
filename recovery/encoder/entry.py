"""Real Backbone and extracted entry, independent integer layout oracle."""
from support import *

names='src shape start ratio pos mask'.split()
events={}
gradstats={}
def build(tag,group):
    reset()
    image,mask=inputs[tag]
    ids={'A':None,'B':list(range(len(image))),'swap':[1,0],'perm':[1,0]}[group]
    if group=='perm':
        image,mask=image.flip(0),mask.flip(0)
    image=image.clone().to(dev).requires_grad_()
    frame=NestedTensor(image,mask.clone().to(dev))
    ids=None if ids is None else torch.tensor(ids,dtype=torch.long,device=dev)
    pe,ve,conv,orig=[],[],[],[]
    def grab(lst):
        def hook(module,args,result):
            lst.append(result)
        return hook
    handles=[back.position_embedding.register_forward_hook(grab(pe)),
             back.view_embedding.register_forward_hook(grab(ve)),
             projs[3].register_forward_pre_hook(lambda m,a:orig.append(a[0]))]
    handles.extend(p[0].register_forward_hook(grab(conv)) for p in projs)
    try:
        f,srcs,masks,pos=project(run_backbone=bb.run_backbone,backbone=back,frame=frame,view_ids=ids,
            use_checkpoint=False,checkpoint_level=cfg['CHECKPOINT_LEVEL'],feature_projs=projs,n_feature_levels=4)
        sync()
    finally:
        for h in handles:h.remove()
    assert len(f)==3 and len(srcs)==len(masks)==len(pos)==len(pe)==len(conv)==4
    assert len(ve)==(3 if ids is not None else 0) and orig[0] is f[2].tensors
    pack=dict(zip(names,flatten(srcs=srcs,masks=masks,pos_embeds=pos,level_embed=tr.level_embed,
                               get_valid_ratio=tr.get_valid_ratio)))
    pack['refs']=tr.encoder.get_reference_points(pack['shape'],pack['ratio'],dev)
    tensor=dict(image=image,image_mask=frame.masks,**pack)
    for key,parts in [('raw',[v.tensors for v in f]),('proj',srcs),('conv',conv),('mask',masks),
                      ('pe',pe),('ve',ve),('p',pos)]:
        tensor.update({key+str(j):x for j,x in enumerate(parts)})
    check_layout(tag+'/'+group,tensor,ids)
    return tensor

def check_layout(name,z,ids):
    w=z['image'].shape[-1]
    shapes=[(12,w//8),(6,w//16),(3,w//32),(2,2 if w==128 else 3)]
    b=len(z['image'])
    expected=256 if w==128 else 321
    assert z['src'].shape==z['pos'].shape==(b,expected,256)
    assert z['mask'].shape==(b,expected) and z['mask'].dtype==torch.bool
    assert z['shape'].dtype==z['start'].dtype==torch.long and z['shape'].tolist()==[list(x) for x in shapes]
    assert all(v.device==dev and (v.dtype in (torch.bool,torch.long,torch.float32)) and
               torch.isfinite(v).all() for v in z.values())
    ratio=torch.empty(b,4,2)
    coords=torch.empty(b,expected,2)
    src=torch.empty(b,expected,256)
    pos=torch.empty_like(src)
    mask=torch.empty(b,expected,dtype=torch.bool)
    starts=[]
    offset=0
    for j,(h,width) in enumerate(shapes):
        starts.append(offset)
        p=host(z['p'+str(j)])
        base=host(z['pe'+str(j)])
        if j<3 and ids is not None:
            addition=host(E)[ids.tolist(),:,None,None].expand_as(base)
            assert compare(name+f'/ve{j}',host(z['ve'+str(j)]),addition,True)
            assert compare(name+f'/increment{j}',p-base,addition)
        else:assert compare(name+f'/space{j}',p,base,True)
        m=host(z['mask'+str(j)])
        manual=host(z['image_mask'])[:,torch.arange(h)*96//h][:,:,torch.arange(width)*w//width]
        assert torch.equal(m,manual)
        raw=host(z['proj'+str(j)])
        level=host(tr.level_embed[j])
        valid=[]
        for i in range(b):
            vh=int((~m[i]).any(1).sum())
            vw=int((~m[i]).any(0).sum())
            assert vh>0 and vw>0 and not m[i,:vh,:vw].any() and int((~m[i]).sum())==vh*vw
            valid.append([vw,vh])
            ratio[i,j]=torch.tensor([vw/width,vh/h])
        for y in range(h):
            for x in range(width):
                index=offset+y*width+x
                src[:,index]=raw[:,:,y,x]
                pos[:,index]=p[:,:,y,x]+level
                mask[:,index]=m[:,y,x]
                coords[:,index]=torch.tensor([[(x+.5)/vw,(y+.5)/vh] for vw,vh in valid])
        offset+=h*width
    assert offset==expected and z['start'].tolist()==starts
    assert torch.equal(mask,host(z['mask']))
    for k,v in [('src',src),('pos',pos),('ratio',ratio)]:
        assert compare(name+'/layout/'+k,host(z[k]),v,k=='src')
    refs=coords[:,:,None]*ratio[:,None]
    regions(name+'/references',z['refs'],refs,mask)
    assert compare(name+'/layout/ref',host(z['refs']),refs)
    corrupted=host(z['src']).clone()
    corrupted[:,[0,1]]=corrupted[:,[1,0]]
    assert not compare(name+'/negative/order',corrupted,src,True)
    events[name]=dict(ids=None if ids is None else ids.tolist(),shapes=shapes,starts=starts,
        ratios=ratio.tolist(),valid=(~mask).sum(1).tolist(),negative_detected=not torch.equal(corrupted,src),
        ve_calls=0 if ids is None else 3,grids=offset)
    print('layout',name,events[name])

def reject():
    calls=[]
    h=back.view_embedding.view_embedding.register_forward_pre_hook(lambda m,a:calls.append(1))
    try:
        bb.run_backbone(back,NestedTensor(images.to(dev),masks.to(dev)),view_ids=torch.zeros(1,dtype=torch.long,
            device=dev),use_checkpoint=False,checkpoint_level=2)
    except ValueError as ex:
        (out/'negative.txt').write_text(traceback.format_exc())
        assert 'shape must be [2]' in str(ex) and not calls
        print('length rejected before lookup',str(ex))
    else:raise AssertionError('accepted wrong length')
    finally:h.remove()

def params():
    return {k:v for k,v in modules.named_parameters() if not k.startswith('tr.') or
            k.startswith('tr.encoder.') or k=='tr.level_embed'}

def grads(label,z,ps):
    values={k:x.grad for k,x in ps.items()}
    for k,x in z.items():
        if x.requires_grad and (x.is_leaf or x.retains_grad):values['@'+k]=x.grad
    gradstats[label]={k:stat(v) for k,v in values.items()}
    return {k:host(x) if x is not None else None for k,x in values.items()}

def retain(z):
    for x in z.values():
        if x.requires_grad:x.retain_grad()

def frozen(z):
    return {k:host(t) for k,t in z.items()}

def entry():
    reject()
    for tag in inputs:
        base=None
        for group in (['A','B','swap','perm'] if tag=='pair' else ['A','B']):
            z=build(tag,group)
            lab=tag+'_'+group
            data=frozen(z)
            if group=='A':base=data
            else:
                ref=other if group=='perm' else base
                for k in ['src','mask','refs','p3','pe3','proj3','raw0','raw1','raw2']+(['pos'] if group=='perm' else []):
                    compare('mapping/'+lab+'/'+k,data[k].flip(0) if group=='perm' else data[k],ref[k])
            if group=='B':other=data
            if group in ('A','B'):
                retain(z)
                u,v=upstream(z['src']),upstream(z['pos'],29)
                ((u*z['src']).sum()+(v*z['pos']).sum()).backward()
                sync()
                g=grads('entry/'+lab,z,{k:t for k,t in params().items() if 'encoder.' not in k})
                save('pregrad_'+lab,dict(g=g,u=host(u),v=host(v)))
                if gpu:
                    ref=read(out.parent/'cpu'/('pregrad_'+lab+'.pt'))
                    assert torch.equal(host(u),ref['u']) and torch.equal(host(v),ref['v'])
                    for k,x in g.items():
                        y=ref['g'][k]
                        assert (x is None)==(y is None)
                        if x is None:continue
                        compare('pregrad/'+lab+'/'+k,x,y)
                        if k in ['@src','@pos']:
                            regions('preparts/'+lab+'/'+k,x,y,data['mask'])
                        elif k.startswith('@') and x.ndim==4:
                            region_mask=data['image_mask' if k=='@image' else 'mask'+k[-1]]
                            regions('preparts/'+lab+'/'+k,x.permute(0,2,3,1),y.permute(0,2,3,1),region_mask)
            save('entry_'+lab,data)
            if gpu:
                cpu=read(out.parent/'cpu'/('entry_'+lab+'.pt'))
                for k,x in data.items():
                    if k.startswith('mask') or k in ['image','image_mask','shape','start','ratio','refs']:
                        assert compare('struct/'+lab+'/'+k,x,cpu[k],k not in ['ratio','refs'])
                    elif k in ('src','pos'):
                        regions('cross/'+lab+'/'+k,x,cpu[k],data['mask'])
                    else:
                        regions('cross/'+lab+'/'+k,x.permute(0,2,3,1),cpu[k].permute(0,2,3,1),data['mask'+k[-1]])
            checkstate()
            print('entry done',lab)
    dump('layout.json',events)

def flush():
    dump('metrics.json',metrics)
    dump('gradients.json',gradstats)
    print('comparisons',len(metrics),'outside metrics',sum(bool(m.get('outside')) for m in metrics))

if __name__=='__main__':
    try:entry()
    finally:flush()
