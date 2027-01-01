"""独立核对源码约束、归档和本地相对路径，不导入任何模型。"""
import ast
import csv
import re
import sys
import tempfile
from pathlib import Path
import audit

repo = audit.root.parent
archive = repo/"experiments/09"
with tempfile.TemporaryDirectory(dir="/tmp") as folder:
    audit.generate(Path(folder))
    for table in Path(folder).glob("*.csv"):
        assert table.read_bytes() == (archive/table.name).read_bytes(), table
with (archive/"config_matrix.csv").open() as stream:
    matrix = {(r["file"].split("_")[0],r["key"]):r for r in csv.DictReader(stream)}
for mode in ("train","submit"):
    assert matrix[mode,"REID_UPDATE_WEIGHT"]["parsed"]=="0.1"
    assert matrix[mode,"USE_SIMPLE_REID"]["parsed"]=="False"
    assert matrix[mode,"REID_LOSS"]["parsed"]=="True"
    for k in ("USE_REID","REID_MODEL","REID_USE_TRANSFORMER"):
        assert not matrix[mode,k]["literal_sites"]
assert matrix["train","USE_MLP_MAPPING"]["parsed"]=="True"
assert matrix["submit","USE_MLP_MAPPING"]["parsed"]=="<absent>"

def nodes(path):
    return list(ast.walk(ast.parse((audit.root/path).read_bytes())))

f = nodes("models/fusiontrack.py")
assert [n.lineno for n in f if isinstance(n,ast.ImportFrom) and n.module=="REID_model"]==[16,18]
assert not any(isinstance(n,ast.Attribute) and n.attr=="query_reid" and isinstance(n.ctx,ast.Load) for n in f)
assert {ast.unparse(n.func) for n in f if isinstance(n,ast.Call) and n.lineno in (325,327)}=={"build_reid_model","MeMOTR"}
for file in ("train_engine_fixed.py","submit_engine.py"):
    assert any(isinstance(n,ast.ImportFrom) and n.module=="models.reid_model_reversible_mlp" for n in nodes(file))
s = nodes("submit_engine.py")
fn = next(n for n in s if isinstance(n,ast.FunctionDef) and n.name=="submit")
refs = sorted((n.lineno,type(n.ctx).__name__) for n in ast.walk(fn) if isinstance(n,ast.Name) and n.id=="neighbor_filter")
assert refs[:2]==[(758,"Load"),(780,"Store")],refs
assert not (audit.root/"models/REID_model.py").exists()
if "--docs" in sys.argv:
    for page in [*archive.glob("*.md"),repo/"discussions/10.md"]:
        for link in re.findall(r'\]\(([^)]+)\)',page.read_text()):
            if not link.startswith("https://"):
                assert (page.parent/link.split("#")[0]).exists(),link
    text = (repo/"GPT_CONTEXT.md").read_text()
    for report in (repo/"experiments").glob("*/report.md"):
        def normalize(match):
            path = report.parent / match[1].split("#")[0]
            return "](" + path.resolve().relative_to(repo).as_posix() + ")"
        body = re.sub(r"\]\((?!https?://|#)([^)]+)\)",normalize,report.read_text())
        assert text.count(body.strip())==1,report
print("09 checks OK")
