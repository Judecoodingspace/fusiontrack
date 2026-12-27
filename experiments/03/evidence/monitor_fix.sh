mkdir "$R/evidence/attempt1"
cp "$R/numerical_comparison.log" "$R/evidence/"main*.pt "$T/check.py" "$R/evidence/attempt1/"
python - <<'PY'
from pathlib import Path
p=Path('recovery/attention/check.py')
s=p.read_text()
s=s[:s.index('    def trace(')]+'''    import threading
    def observe(fn):
        def invoke(*args,**kwargs):
            result=fn(*args,**kwargs)
            events.append(fn.__name__)
            print('native returned',fn.__name__,threading.get_ident(),args[0].device)
            return result
        return invoke
    for fn in symbols:
        setattr(ext,fn.__name__,observe(fn))
    try:
        yield
    finally:
        for fn in symbols:
            setattr(ext,fn.__name__,fn)
'''+s[s.index("        print(label,"):]
s=s.replace("packet=dict(value=v,", "packet=dict(im2col_step=64,value=v,")
p.write_text(s)
PY
grep -nE 'class |def build|Backbone' FusionTrack_code/models/backbone.py
grep -nE 'Backbone|REID_model' FusionTrack_code/models/fusiontrack.py
diff -u "$R/evidence/attempt1/check.py" "$T/check.py" || :
