"""Public evidence check; no torch, device or historical tensors required."""
import json,csv,sys,math
from pathlib import Path
from collections import Counter
p=Path(sys.argv[1])
def js(name):return json.loads((p/(name+'.json')).read_text())
def rows(name):return list(csv.DictReader((p/(name+'.csv')).open()))
def bad(a,b):
    assert math.isfinite(a) and math.isfinite(b)
    return abs(a-b)>1e-5+1e-4*abs(b)
def matrix(x,y):
    return ('T' if x==y else 'F')+('P' if x else 'N')
for sample,s in js('prediction_summary').items():
    total=next(t for t in rows('coordinate_analysis') if t['kind']=='all' and t['axis']=='xy' and t['sample']==sample)
    assert all(int(total[k])==v for k,v in s['matrix'].items())
    assert sum(s['matrix'].values())==int(total['n'])
    assert int(total['failed'])==js('reproduction')[sample]['pair']['loc0']['outside']
for subset in ['smooth_controls','boundary_controls','intervention']:
    if not (p/(subset+'.csv')).exists():
        assert subset=='intervention' and 'B' not in js('prediction_summary')
        continue
    t=rows(subset)
    for row in t:
        x,y,b,c=[float(row[j]) for j in ['ppu','cpu','B','C']]
        assert int(row['outside'])==bad(x,y)
        assert int(row['model_error'])==(bad(x,b) or bad(y,c))
        if row.get('fd_error'):
            diffs=[abs(float(row['fd'+j+'_'+k])-float(row[k])) for j in '12' for k in ['left','right']]
            assert max(diffs)==float(row['fd_error'])
    print(subset,len(t),'outside',sum(int(r['outside']) for r in t),'model errors',sum(int(r['model_error']) for r in t))
if (p/'gradient_classification.csv').exists():
    s=js('prediction_summary')['B']
    mat=Counter();cats=Counter();seen=set();errors=[]
    for row in rows('gradient_classification'):
        index=0
        for k,n in zip(('batch','query','head','level','point','axis'),[2,256,8,4,4,2]):
            assert 0<=int(row[k])<n
            index=index*n+int(row[k])
        assert index==int(row['flat']) and index not in seen
        seen.add(index)
        x,y,b,c=[float(row[j]) for j in ['ppu','cpu','B','C']]
        pred,obs=bad(b,c),bad(x,y)
        assert pred or obs
        err=(x-y)-(b-c)
        assert err==float(row['residual'])
        explained=pred and obs and not(bad(x,b) or bad(y,c) or bad(x-y,b-c)) and (x-y)*(b-c)>0
        assert explained==int(row['explained'])
        mat[matrix(pred,obs)]+=1
        f=math.floor(float(row['direct']))!=math.floor(float(row['grid']))
        m=float(row['direct'])==-1
        if obs:
            cat='unexplained' if not explained else 'multi' if f and m else 'floor' if f else 'minus_one' if m else 'other'
            assert cat==row['category']
            cats[cat]+=1
            errors.append(abs(err))
    assert s['remaining']['max_margin_actual']<=0 and s['remaining']['max_margin_prediction']<=0
    mat['TN']=131072-len(seen)
    assert mat['TN']==s['remaining']['n']
    assert all(mat[k]==v for k,v in s['matrix'].items()) and all(cats[k]==v for k,v in s['mechanisms'].items())
    assert max(errors)==s['peak_bad_residual']
    print(mat,cats,'max residual on failures',max(errors))
print('Public consistency checks passed')
