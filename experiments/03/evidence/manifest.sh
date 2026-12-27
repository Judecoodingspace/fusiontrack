python - <<'PY'
import os,json,hashlib,ast,subprocess
from pathlib import Path
r=Path(os.environ['R'])
out={}
for env,repo in [('M','MCG-NJU/MeMOTR'),('D','fundamentalvision/Deformable-DETR'),('F','local')]:
 root=Path(os.environ[env])
 p=root if env!='F' else root/'FusionTrack_code'
 files=sorted((p/'models/ops').rglob('*'))+([root/'LICENSE'] if env!='F' else [root/'recovery/MeMOTR.LICENSE',root/'recovery/Deformable-DETR.LICENSE'])
 out[env]=dict(repository='https://github.com/'+repo if env!='F' else str(root),commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()})
for k,v in out['M']['sha256'].items():
 if k.startswith('models/ops/'):
  assert out['F']['sha256']['FusionTrack_code/'+k]==v
  print(k,'identical' if out['D']['sha256'].get(k)==v else 'different')
  if k.endswith('.py'):
   a,b=[ast.dump(ast.parse((Path(os.environ[z])/k).read_bytes())) for z in 'MD']
   print('AST equal',a==b)
(r/'source_manifest.json').write_text(json.dumps(out,indent=2))
PY
git -C "$M" archive HEAD models/ops LICENSE > "$R/evidence/MeMOTR.tar"
git -C "$D" archive HEAD models/ops LICENSE > "$R/evidence/DETR.tar"
grep -nE 'error:|FAILED|not found|^\[[0-9]' "$W/build_original.log" | cut -c1-140 | tail -16
git status --short
cat "$O"/functions/__init__.py; grep -n 'def get_reference_points\|class ' FusionTrack_code/models/deformable_encoder.py
