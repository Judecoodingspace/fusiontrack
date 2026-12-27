cp "$W/numerical_comparison.log" "$R/numerical_comparison_attempt1.log"
cat "$W/commands.tsv"
PYTHONPATH="$T" python -Bu - <<'PY'
from guard import torch
import os,hashlib,json
from pathlib import Path
r=Path(os.environ['R'])
e=r/'evidence'
so,=e.glob('*.so')
assert hashlib.sha256(so.read_bytes()).hexdigest() in (r/'extension_import.log').read_text()
for case,report in json.loads((r/'numerical_comparison.json').read_text()).items():
 x,cpu,ppu=[torch.load(e/f'{case}_{k}.pt',map_location='cpu',weights_only=True) for k in ['inputs','reference','actual']]
 assert x['grad_output'].std()>0 and torch.allclose(x['attention_weights'].sum((-1,-2)),torch.ones(1,4,2))
 assert (x['sampling_locations']<0).any().item()==(case=='edge')
 for k in cpu:
  a,b=cpu[k].double(),ppu[k].double()
  assert (a-b).abs().max().item()==report[k]['max_abs']
  assert torch.isfinite(a).all() and torch.isfinite(b).all() and ((a-b).abs()<=1e-5+1e-4*a.abs()).all()
  print(case,k,'verified',a.numel())
for p in (r/'patches').glob('*'):print(p.name,p.stat().st_size)
PY
git status --short
grep -n 'class\|def ' "$O/modules/ms_deform_attn.py"; sed -n '60,78p' FusionTrack_code/models/deformable_decoder.py
