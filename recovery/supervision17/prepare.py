import hashlib,difflib,subprocess,sys,json
from pathlib import Path
out=Path(sys.argv[1]).resolve()
g=Path(__file__).parent
variant=sys.argv[2]
assert variant in ['D0','D1','D2','D3'] and out.is_relative_to('/tmp')
subprocess.run([sys.executable,'-B','recovery/forward13/prepare.py',out],check=True)
root=out/'FusionTrack_code'
diffs={}
def write(name,text):
    p=root/name
    old=p.read_text() if p.exists() else ''
    diff=''.join(difflib.unified_diff(old.splitlines(True),text.splitlines(True),'a/'+name,'b/'+name,n=1))
    compile(text,name,'exec')
    p.write_text(text)
    diffs[name]=diff
def lines(name,repl):
    src=(root/name).read_text().splitlines(True)
    for a,b,match,s in sorted(repl,reverse=True):
        assert match in src[a-1],(name,a,src[a-1])
        src[a-1:b]=[s+'\n']
    write(name,''.join(src))
# 所有组共用只读附列，原始组不使用附列改变监督。
write('data/rows17.py',(g/'rows.py').read_text())
name='data/uav_lazy.py'
s=(root/name).read_text()
assert s.count('return img, info')==1
write(name,s.replace('return img, info','from .rows17 import annotate\n        return img, annotate(frame_path, self.gt_file_paths[scene_id], gt, info)'))
name='data/uav_transforms.py'
s=(root/name).read_text()
write(name,s.replace('fields = ["labels", "area", "obj_ids"]','fields = ["labels", "area", "obj_ids"] + [k for k in ("physical","parsed","local","det_valid","id_valid","pair_valid") if k in target]'))
name='models/criterion.py'
(root/'models/original17.py').write_bytes((root/name).read_bytes())
if variant in ('D1','D3'):
    lines(name,[
    (69,69,'ids =',"""                info = batch["infos"][b][c]
                assert info["det_valid"].all()
                gt = gt_trackinstances[b]
                gt.ids = info["obj_ids"]
                gt.id_valid = info["id_valid"]
                gt.pair_valid = info["pair_valid"]
                gt.physical = info["physical"]"""),
    (154,158,'gt_ids_to_idx =',"""        from collections import Counter
        gt_ids_to_idx = []
        for old,gt in zip(tracked_instances,gt_trackinstances):
            hc = Counter(old.ids.tolist())
            gc = Counter(gt.ids.tolist())
            gt_ids_to_idx.append({x:j for j,x in enumerate(gt.ids.tolist())
                if x >= 0 and hc[x]==gc[x]==1 and gt.id_valid[j].item()})
            # 历史重复或当前存在同号但不可确认时撤销身份，防止旧 IoU 残留复活。
            bad = [x >= 0 and (hc[x]>1 or (x in gc and x not in gt_ids_to_idx[-1])) for x in old.ids.tolist()]
            if bad:
                bad = torch.tensor(bad,device=old.ids.device)
                old.ids[bad] = -1
                old.iou[bad] = 0
        subset_rows = []"""),
    (183,183,'untracked_gt_trackinstances.append',"""            subset_rows.append(gt_full_idx[b][idx_bool])
            untracked_gt_trackinstances.append(gt_trackinstances[b][idx_bool])"""),
    (191,195,'ids = untracked',"""                res[bi][1] = subset_rows[bi][res[bi][1].cpu()]"""),
    (206,208,'gt_ids =',"""            gt_idx = subset_rows[b][gt_idx.cpu()]
            gt = gt_trackinstances[b]
            trackinstances.ids = gt.ids[gt_idx].masked_fill(~gt.id_valid[gt_idx], -1)""")])
    s=(root/name).read_text()
    old='gt_trackinstances[b].ids[idx_to_gts_idx[b][1][idx_to_gts_idx[b][1] >= 0]]'
    assert s.count(old)==1
    write(name,s.replace(old,old.replace('.ids[','.ids.masked_fill(~gt_trackinstances[b].pair_valid,-1)[')).replace('valid_mask = is_classified_correctly\n','valid_mask = is_classified_correctly & (gt_ids_tensor >= 0)\n'))
    lines('models/query_updater.py',[(190,190,'keep_idxes =',"""                    keep_idxes = (scores > self.update_threshold) | (active_tracks.ids >= 0)
                    # 只过滤已完成检测监督但无有效身份的新行，不碰原始未匹配候选。
                    start = len(previous_tracks[b])
                    keep_idxes[start:start+len(new_tracks[b])] &= new_tracks[b].ids >= 0""")])
if variant in ('D2','D3'):
    write('models/clip17.py',(g/'clip.py').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*.py'))}
assert files['models/original17.py']==sha(Path('FusionTrack_code/models/criterion.py'))
for k in diffs:
    p=Path('FusionTrack_code')/k
    old=p.read_text() if p.exists() else ''
    diffs[k]=''.join(difflib.unified_diff(old.splitlines(True),(root/k).read_text().splitlines(True),'a/'+k,'b/'+k,n=1))
(out/'variant.json').write_text(json.dumps(dict(name=variant,sha=files,patch=diffs),indent=1,ensure_ascii=False))
