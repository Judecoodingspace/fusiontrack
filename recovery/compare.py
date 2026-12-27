import ast,csv,sys,difflib
from pathlib import Path
up=Path(sys.argv[1])
root=Path(__file__).resolve().parents[1]/'FusionTrack_code'
w=csv.writer(sys.stdout)
w.writerow(['FusionTrack','MeMOTR','AST_equal','AST_line_match_pct','FusionTrack_signatures','MeMOTR_signatures','common_self_attrs','FusionTrack_only_attrs','MeMOTR_only_attrs'])
def inspect(p):
 if not p.is_file():return [],'',set()
 m=ast.parse(p.read_bytes())
 return (ast.dump(m,indent=2).splitlines(),'; '.join(f'{n.name}({ast.unparse(n.args)})' for n in ast.walk(m) if isinstance(n,ast.FunctionDef)),{n.attr for n in ast.walk(m) if isinstance(n,ast.Attribute) and isinstance(n.ctx,ast.Store) and ast.unparse(n.value)=='self'})
for p in sorted(up.rglob('*.py')):
 k=str(p.relative_to(up))
 if k.split('/')[0] not in ['data','models','structures','log','utils','main.py','train_engine.py','submit_engine.py','eval_engine.py']:continue
 f={'models/memotr.py':'models/fusiontrack.py','train_engine.py':'train_engine_fixed.py'}.get(k,k)
 a,s,x=inspect(root/f);b,t,y=inspect(p)
 w.writerow([f if a else '-',k,a==b,round(100*difflib.SequenceMatcher(None,a,b).ratio(),2) if a else '',s,t,*[' '.join(sorted(z)) for z in [x&y,x-y,y-x]]])
