"""Run the immutable 11 driver definitions only. argv: device fresh_tmp_dir."""
from pathlib import Path
import subprocess
old=Path(__file__).resolve().parents[1]/'reid11/run.py'
src=old.read_text()
assert subprocess.check_output(['git','show','4a8033db93b09df9281e7e9c4811f40e7eddba02:recovery/reid11/run.py'])==old.read_bytes()
exec(compile(src.split('\nsetup(733)')[0],str(old),'exec'))
def original_rows(table):
    with (root.parent/'experiments/11'/dev/(table+'.csv')).open() as f:
        return list(csv.DictReader(f))
def snap(x):
    return None if x is None else block(x).clone()
def flat(x):
    return snap(x).flatten()
def finite(x):
    assert torch.isfinite(x).all()
    return x
