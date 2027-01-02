import csv,hashlib,sys,random,os,json
from pathlib import Path
cams=('c001','c002')
def copy8(out):
    base=Path('/fusiontrackdata/datasets/UAV_V_sample')
    old=Path('experiments/01/statistics')
    with (old/'manifest.csv').open() as f:index={r['path']:r for r in csv.DictReader(f)}
    files={}
    for cam in cams:
        for i in (1,2):
            for folder,ext in [('images','jpg'),('labels','txt')]:
                path=f'{folder}/train/S10P1/{cam}/{i:08}.{ext}'
                b=(base/path).read_bytes()
                h=hashlib.sha256(b).hexdigest()
                ref=index[path]
                assert len(b)==int(ref['bytes'])
                gitblob=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
                assert ref['git_blob_sha1_or_lfs_sha256'] in [gitblob,h]
                files[path]=[len(b),h,ref['revision'],ref['git_blob_sha1_or_lfs_sha256']]
                dest=out/'UAV_V'/path
                dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open('xb') as f:f.write(b)
    (out/'manifest.json').write_text(json.dumps(files,indent=1)+'\n')
    return files
def load(out,config,mode):
    import torch,numpy as np
    from data import uav_lazy as L,uav_transforms as T
    from data.utils import collate_fn_multiview_multiclip
    c=dict(config,DATA_ROOT=str(out),VIEW_POINT=2,BATCH_SIZE=1,NUM_CLIPS_PER_SAMPLE=1,SAMPLE_INTERVALS=[1])
    random.seed(733);np.random.seed(733);torch.manual_seed(733)
    ds=L.MUAVMotLazy(c,'train',L.build_dataset2transform('val' if mode=='A0' else 'train',c))
    meta=dict(length=len(ds),views=ds.viewpoints,offset=ds.scene_offset_dict,total=ds.total_num_classes)
    assert len(ds)==1
    geom={}
    events=[]
    def trace(f,e,x):
        if e!='return':return
        loc=f.f_locals
        if f.f_code==L.MUAVMotLazy.get_single_frame.__code__:
            events.append(str(Path(loc['frame_path']).relative_to(out)))
        if f.f_code in (T.crop_mot.__code__,T.hflip.__code__,T.resize.__code__):
            key=events[-1].split('/')[-2]
            ops=geom.setdefault(key,[])
            ops.append([f.f_code.co_name,list(loc['image'].size),list(x[0].size),list(loc.get('region',[]))])
    try:
        sys.setprofile(trace)
        item=ds[0]
    finally:sys.setprofile(None)
    result=collate_fn_multiview_multiclip([item])
    batch=result['clips'][0]
    meta.update(paths=events,geom=geom,records={})
    assert len(events)==4 and len(result['clips'])==1
    with open('experiments/01/statistics/duplicate_ids.csv') as f:
        old={(int(r['frame']),int(r['line'])):r for r in csv.DictReader(f) if r['camera']=='c002' and r['id']=='0' and int(r['frame'])<=2}
    for v,cam in enumerate(cams):
        assert len(batch[cam]['imgs'])==1
        for i in range(2):
            image=batch[cam]['imgs'][0][i]
            t=batch[cam]['infos'][0][i]
            assert (t['view_id'],t['view_name'])==(v,cam)
            path=out/events[2*v+i]
            assert path.stem==f'{i+1:08}' and path.parent.name==cam
            raw=ds._read_gt_file(ds.gt_file_paths['S10P1'][cam][i+1])
            pil,original=ds.get_single_frame(str(path))
            assert len(raw)==len(original['boxes'])
            seq=geom[cam][i::2]
            assert geom[cam][::2]==geom[cam][1::2]
            records=[]
            for j,(label,tid,x,y,w,h) in enumerate(raw):
                if cam=='c002' and tid==0:
                    oo=old[i+1,j+1]
                    assert [float(oo[k]) for k in ['cx','cy','w','h']]==[x,y,w,h]
                W,H=pil.size
                width,height=round(w*W),round(h*H)
                a,b=round(x*W-width/2),round(y*H-height/2)
                z,u=a+width,b+height
                assert original['boxes'][j].tolist()==[a,b,z,u]
                valid=True
                for name,(W,H),(nw,nh),reg in seq:
                    if name=='hflip':a,z=W-z,W-a
                    elif name=='resize':a,z,b,u=a*nw/W,z*nw/W,b*nh/H,u*nh/H
                    else:
                        top,left,_,_=reg
                        a,z,b,u=a-left,z-left,b-top,u-top
                        valid &= min(nw,z)>max(0,a) and min(nh,u)>max(0,b)
                if valid:records.append((j+1,tid,label,[(a+z)/2/nw,(b+u)/2/nh,(z-a)/nw,(u-b)/nh],(z-a)*(u-b)))
            idx=[r[0] for r in records]
            assert t['obj_ids'].tolist()==[r[1]+(ds.scene_offset_dict['S10P1'] if r[1]>=0 else 0) for r in records]
            assert t['labels'].tolist()==[r[2] for r in records]
            def delta(a,b):
                err=abs(a.double()-b)
                return [int((err>1e-5+1e-4*b.abs()).sum()),float(err.max()) if err.numel() else 0]
            err=delta(t['boxes'],torch.tensor([r[3] for r in records],dtype=torch.double).reshape(-1,4))
            area=delta(t['area'],torch.tensor([r[4] for r in records],dtype=torch.double))
            norm=(t['ori_img'].double()-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
            meta['records'][cam+str(i)]=dict(raw=len(raw),size=pil.size,shape=list(image.shape),lines=idx,
                ids=t['obj_ids'].tolist(),labels=t['labels'].tolist(),area_check=area,geometry=err,normalization=delta(image,norm),
                pixel_sha=hashlib.sha256(image.numpy().tobytes()).hexdigest(),view=v,
                duplicate=[dict(line=j+1,raw=raw[j],xyxy=original['boxes'][j].tolist(),area=int(original['area'][j]),
                    index=idx.index(j+1) if j+1 in idx else None,
                    box=t['boxes'][idx.index(j+1)].tolist() if j+1 in idx else None) for j in range(len(raw)) if cam=='c002' and raw[j][1]==0])
    (out/(mode+'.json')).write_text(json.dumps(meta,indent=1)+'\n')
    return batch,meta
if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    assert out.is_relative_to('/tmp') and os.environ['CUDA_VISIBLE_DEVICES']==''
    sys.path.insert(0,str(out/'FusionTrack_code'))
    import yaml
    copy8(out)
    for mode in ('A0','A1'):
        _,m=load(out,yaml.safe_load((out/'FusionTrack_code/configs/train_uav_multiview_reid.yaml').read_text()),mode)
        print(m['geom'],[(k,t['raw'],len(t['ids']),t['geometry'],t['area_check']) for k,t in m['records'].items()])
