"""Python 标准库复核公开结果。断言检验现象，不将原功能失败判为成功。"""
import csv,sys,json,hashlib
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'experiments/10'
def read(p,name):
    with (p/(name+'.csv')).open() as f:return list(csv.DictReader(f))
for dev in ('cpu','ppu'):
    p=root/dev
    rows=read(p,'shapes')
    d={r['case']:r for r in rows}
    assert len(d)==len(rows)==228,len(d)
    assert [d['A_original'][k] for k in ('shape','cut','elements','request')]==['1x7x256','1x3x256','768','1792']
    for r in rows:
        n,t,c=map(int,r['shape'].split('x'))
        lim=int(r['limit'])
        assert r['cut']==f'{n}x{min(t,lim)}x256'
        assert r['after']=='/'.join(v[:lim] for v in r['before'].split('/'))
        expected=t>lim and r['train']==r['rebuild']=='True'
        assert bool(r['error'])==expected,r
        if expected:assert 'shape' in r['error'] and 'invalid' in r['error']
        else:assert r['finite']=='True' and r['backward']==r['grad']
    for idx in (1,2,3,6):
        for mode in 'BE':
            r=d[f'D_{mode}_{idx}']
            assert r['valid']=='0' and float(r['pool_norm'])==0
    for r in read(p,'slots'):
        if r['case'].startswith('C_') and r['case'].endswith('_base'):
            assert r['kind']==('signal' if r['kept']=='True' else 'zero'),r
    edits=[r for r in read(p,'interventions') if r['item']=='output']
    assert len(edits)==108
    for r in edits:
        j=int(r['edit'])
        silent=j==8 or (4<=j<=7 and r['mode'] in ('B','E'))
        if j!=9:assert (r['equal']=='True')==silent,r
    assert len(read(p,'engine'))==8
    for r in read(p,'engine'):
        assert (r['same_loss1']=='True')==r['case'].endswith('_0')
    assert all(r['finite']!='False' for r in read(p,'gradients'))
    for r in read(p,'optimizer'):
        k=int(r['stage'])
        assert int(r['registered'])==27
        assert (int(r['changed'])>0)==(k in (2,3))
        assert (int(r['trainable'])==27)==(k in (2,3))
    for r in json.loads((p/'compatibility.json').read_text()):
        assert r['ok']==(not r['strict'] or r['src']==r['dst'])
        if r['src']!=r['dst']:assert r['matched']==14 and not r['shape']
    for r in read(p,'mapping'):
        if r['item'] in ('eval','train'):assert r['equal']=='True'
    for key,sha in json.loads((p/'extract.json').read_text())['sha'].items():
        f=Path(__file__).resolve().parents[2]/'FusionTrack_code'/key
        assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
    print(dev,'cases',len(rows),'shape failures',sum(bool(r['error']) for r in rows),'reference violations',sum(int(r['bad']) for r in read(p,'reference')))
assert read(root/'cpu','initial')==read(root/'ppu','initial')
print('initial states and inputs equal')
