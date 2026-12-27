"""Check the real source without importing or constructing FusionTrack."""
import ast
import inspect
import subprocess
from pathlib import Path

root = Path('FusionTrack_code')
path = root/'models/fusiontrack.py'
old = subprocess.check_output(['git','show','78b4cdf61ae900f26e92e19bd4dde27a2468b4cc:'+str(path)])
new = path.read_bytes()
assert old.split(b'srcs, masks = [], []')[1] == new.split(b'srcs, masks = [], []')[1]
print('Post-dispatch suffix including scale 4 and factory identical')
for data in (old,new):
    tree = ast.parse(data)
    cls = next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='FusionTrack')
    fn = next(c for c in cls.body if isinstance(c,ast.FunctionDef) and c.name=='forward')
    a = fn.args
    assert not a.vararg and not a.kwarg and not a.posonlyargs
    assert [p.arg for p in a.args]==['self','frame','tracks','obj_ids']
    assert [p.arg for p in a.kwonlyargs]==(['view_ids'] if data==new else [])
    assert [ast.literal_eval(v) for v in a.defaults]==[None]
    p = inspect.Parameter
    params = [p(x.arg,p.POSITIONAL_OR_KEYWORD,default=None if i==2 else p.empty)
              for i,x in enumerate(a.args[1:])]
    params += [p(x.arg,p.KEYWORD_ONLY,default=ast.literal_eval(v)) for x,v in zip(a.kwonlyargs,a.kw_defaults)]
    sig = inspect.Signature(params)
    print(path,fn.lineno,'bound method signature from AST',sig)
    for args,kw in [(('F','T'),{}),(('F','T','O'),{}),(('F','T'),dict(obj_ids='O')),
                    (('F','T','O'),dict(view_ids='V')),(('F','T','O','V'),{})]:
        try:
            bound = sig.bind(*args,**kw)
        except TypeError as e:
            assert len(args)==4 or (data==old and kw.get('view_ids'))
            print(args,kw,e)
        else:
            bound.apply_defaults()
            print(bound.arguments)
            assert bound.arguments['obj_ids']==('O' if len(args)>2 or kw else None)
    calls = [ast.unparse(c) for c in ast.walk(fn) if isinstance(c,ast.Call) and ast.unparse(c.func)=='run_backbone']
    if data==new:
        assert calls==['run_backbone(self.backbone, frame, view_ids=view_ids, use_checkpoint=self.use_checkpoint, checkpoint_level=self.checkpoint_level)']
for name in ['models/fusiontrack.py','models/backbone.py','train_engine_fixed.py','submit_engine.py',
             'utils/view_ids.py','data/uav_lazy.py','data/utils.py','data/seq_multiview_dataset.py']:
    path = root/name
    data = path.read_text()
    tree = ast.parse(data)
    print(path)
    for i,line in enumerate(data.splitlines(),1):
        if any(s in line for s in ['view_ids','view_id\'','view_name\'','checkpoint(','checkpoint_level !=',
                                    'run_backbone','BackboneWithPE','build_backbone','self.backbone =',
                                    'pos.append','viewpoints =','VIEW_POINT','training_config','train_config =',
                                    'info = file_path','def collate_fn_multiview','FORWARD_VIEW_IDS']):
            print(i,line.strip())
    if 'engine' in name:
        selected = [c for c in ast.walk(tree) if isinstance(c,ast.Call) and
                    ast.unparse(c.func) in ('model','self.model') and any(k.arg=='view_ids' for k in c.keywords)]
        assert len(selected)==2
        for c in selected:
            print(c.lineno,ast.unparse(c))

