"""09 只解析版本化源码。默认只输出到新临时目录。"""
import ast
import csv
import hashlib
import pathlib
import re
import subprocess
import tempfile
import yaml

P = pathlib.Path
root = P(__file__).resolve().parents[2] / "FusionTrack_code"
keys = set("""USE_REID REID_MODEL REID_LOSS USE_SIMPLE_REID REID_USE_TRANSFORMER
USE_MULTIFRAME_REID REID_QUERY_WINDOW_SIZE USE_REVERSIBILITY_LOSS REID_START_EPOCH
REID_WARMUP_EPOCHS REID_UPDATE_WEIGHT NUM_REID NUM_CLASS EMBED_DIM RESUME1 RESUME2
SUBMIT_MODEL1 SUBMIT_MODEL2 USE_MLP_MAPPING USE_REID_QUERY_UPDATE VIEW_POINT
MAX_QUERY_SEQ_LEN REID_TRANSFORMER_DEPTH REID_TRANSFORMER_LAYERS ID_LOSS_TYPE
REID_MLP_LAYERS USE_UNCERTAINTY_LOSS USE_LEARNABLE_REV_WEIGHT""".split())


def definitions(data):
    return {n.name: ast.dump(n) for n in ast.parse(data).body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef))}


def generate(out):
    files = subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
    rows, calls, reads, fingerprints = [], [], [], []
    for file in files:
        if not file.endswith((".py", ".yaml", ".sh", ".md")):
            continue
        data = (root / file).read_bytes()
        fingerprints.append([file, hashlib.sha256(data).hexdigest()])
        if not file.endswith(".py"):
            continue
        tree = ast.parse(data, file)
        parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        for n in ast.walk(tree):
            if not isinstance(n, (ast.ImportFrom, ast.Import, ast.Constant, ast.Call, ast.Attribute)):
                continue
            stack, a = [], n
            while a in parents:
                a = parents[a]
                if isinstance(a, (ast.ClassDef, ast.FunctionDef, ast.If, ast.Try, ast.With)):
                    stack.append(getattr(a, "name", type(a).__name__) + "@" + str(a.lineno))
            prefix = [file, n.lineno, "/".join(reversed(stack)) or "top"]
            if isinstance(n, (ast.ImportFrom, ast.Import)):
                for x in n.names:
                    mod = x.name if isinstance(n, ast.Import) else n.module or ""
                    if getattr(n, "level", 0):
                        mod = ".".join((*P(file).parts[:-n.level], mod)).rstrip(".")
                    path = mod.replace(".", "/")
                    status = "external?"
                    if (root / (path + ".py")).is_file():
                        status = "file"
                    elif (root / path).is_dir():
                        status = "package" if (root/path/"__init__.py").exists() else "namespace"
                    elif path.split("/")[0] in ("models", "data", "utils", "structures", "configs", "eval_engine", "log"):
                        status = "absent"
                    rows.append(prefix + [mod, x.name, x.asname, status])
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in keys:
                reads.append(prefix + [n.value, type(parents[n]).__name__])
            elif isinstance(n, (ast.Call, ast.Attribute)):
                name = ast.unparse(n.func if isinstance(n, ast.Call) else n)
                if re.search(r"reid|classifier|memory_bank|build_model|checkpoint|backward|\.step$|requires_grad|detach|MeMOTR|\.associate", name, re.I):
                    calls.append(prefix + [type(n).__name__, name[:100]])
    config = []
    for file in sorted(root.glob("configs/*.yaml")):
        raw = file.read_text()
        cfg = yaml.safe_load(raw)
        # 在安全解析后只对同一份本地普通标量配置复核生产加载器的重复键处理
        assert cfg == yaml.load(raw, Loader=yaml.FullLoader)
        pairs = yaml.compose(raw, Loader=yaml.SafeLoader).value
        for k in sorted(keys | {k.value for k,v in pairs if sum(t.value == k.value for t,_ in pairs)>1}):
            def display(v):
                return P(str(v)).name if "/" in str(v) else str(v)
            seq = [f"{t.start_mark.line+1}={display(v.value)}" for t,v in pairs if t.value == k]
            config.append([file.name,k,"|".join(seq),display(cfg.get(k,"<absent>")),
                           "|".join(f"{r[0]}:{r[1]}" for r in sorted(reads) if r[3]==k)])
    for name, header, body in [
            ("dependencies","file line scope module symbol alias module_path",rows),
            ("calls","file line scope node expression",calls),
            ("keys","file line scope literal context",reads),
            ("config_matrix","file key occurrences parsed literal_sites",config),
            ("inventory","file sha256",fingerprints)]:
        with (out/(name+".csv")).open("w",newline="") as stream:
            w = csv.writer(stream,lineterminator="\n")
            w.writerow(header.split())
            w.writerows(sorted(body))
        print(name,len(body))


if __name__ == "__main__":
    import sys
    out = P(tempfile.mkdtemp(prefix="reid09-",dir="/tmp"))
    print(out)
    generate(out)
    if len(sys.argv)==2:
        a = definitions(P(sys.argv[1]).read_bytes())
        b = definitions((root/"models/backbones/vit_pytorch.py").read_bytes())
        print("TransReID vit",len(a),len(b),sum(v==b.get(k) for k,v in a.items()))
