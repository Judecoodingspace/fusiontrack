"""Generate a fresh local tree, never write to the production checkout."""
import ast,difflib,hashlib,json,subprocess,sys
from pathlib import Path
base='9371af07ce680f226a713d5b3678cf6e21b7121d'
out=Path(sys.argv[1]).resolve()
assert out.is_relative_to('/tmp')
out.mkdir()
folder=out/'FusionTrack_code'
folder.mkdir()
def sha(b):return hashlib.sha256(b).hexdigest()
meta={}
for f in subprocess.check_output(['git','ls-tree','-r','--name-only',base,'FusionTrack_code']).decode().splitlines():
    if not f.endswith(('.py','.yaml')):continue
    b=subprocess.check_output(['git','show',base+':'+f])
    assert b==Path(f).read_bytes()
    dst=out/f
    dst.parent.mkdir(exist_ok=True,parents=True)
    dst.write_bytes(b)
    meta[f]=dict(original=sha(b),copy=sha(b))
diff=''
for name,edits in {
'fusiontrack':[
('from .REID_model import build as build_reid_model\n',''),
('from .REID_model import build_transformer\n',''),
('query_reid: build_transformer,','query_reid: nn.Module | None,'),
('        self.reid = reid','        if reid or query_reid is not None:\n            raise NotImplementedError("Internal REID_model unavailable in research copy")\n        self.reid = reid'),
('def build(config: dict):','def build(config: dict, *, disable_internal_reid=False):\n    if disable_internal_reid is not True or config.get("USE_REID", False):\n        raise NotImplementedError("Internal REID_model unavailable in research copy")'),
('    query_reid = build_reid_model(config=config)','    query_reid = None'),
('    return MeMOTR(','    return FusionTrack('),
('        query_reid=query_reid,','        query_reid=query_reid, reid=False,')],
'backbone':[('weights=ResNet50_Weights.DEFAULT','weights=None')]}.items():
    f=folder/'models'/(name+'.py')
    original=f.read_bytes()
    a=b=f.read_text()
    for x,y in edits:
        assert b.count(x)==1,x
        b=b.replace(x,y)
    def forward(s):
        return next(n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name=='forward')
    if name=='fusiontrack':
        left,right=forward(a),forward(b)
        assert ast.dump(left)==ast.dump(right)
        assert ast.get_source_segment(a,left)==ast.get_source_segment(b,right)
        meta['forward']={'ast':sha(ast.dump(left).encode()),'body':sha(ast.get_source_segment(a,left).encode()),'lines':[left.lineno,left.end_lineno]}
    rel=str(f.relative_to(out))
    diff+=''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),'a/'+rel,'b/'+rel,n=0))
    f.write_bytes(b.replace('\n','\r\n' if b'\r\n' in original else '\n').encode())
    meta[rel]['copy']=sha(f.read_bytes())
(out/'minimal.patch').write_text(diff)
(out/'source.json').write_text(json.dumps(meta,indent=1)+'\n')
