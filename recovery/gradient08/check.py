"""Check the published scalars without torch or historical tensors."""
import csv,json,math,sys
from pathlib import Path
if not __debug__:raise RuntimeError('Run without -O')
p=Path(sys.argv[1])
def rows(f):
    with (p/(f+'.csv')).open() as fp:return list(csv.DictReader(fp))
def js(f):return json.loads((p/(f+'.json')).read_text())
def close(x,y):assert math.isclose(x,y,abs_tol=1e-14,rel_tol=1e-11)
def total(a,k):return sum(int(i[k]) for i in a)
def select(a,k,v):return [i for i in a if i[k]==v]
def ok(x,y):return abs(x-y)<=1e-5+1e-4*abs(y)
repro=js('reproduction');hist=js('history');log=js('run_records')['runs']
for h in repro:
    a=select(rows('layerwise_gradients'),'group',h)
    assert len(a)==6 and total(a,'n')==7693056
    assert total(a,'previous')==hist[h]['total']==total(a,'overlap')+total(a,'removed')
    assert total(a,'outside')==sum(repro[h]['layers'])==total(a,'overlap')+total(a,'new')
    assert total(a,'against_old')==0
    q=select(rows('activation_summary'),'group',h)
    assert total(q,'n')==6*2*256*2048 and total(q,'flips')==len(select(rows('activation_flips'),'group',h))
    for t in q:
        assert int(t['positive'])+int(t['negative'])+int(t['zero'])==int(t['n'])
        assert int(t['flips'])==int(t['up'])+int(t['down'])
    print(h,total(a,'previous'),total(a,'outside'),total(q,'flips'))
for r in rows('activation_flips'):
    assert (float(r['P_Z'])>0)!=(float(r['other_Z'])>0)
    for g in ['P','other']:
        assert float(r[g+'_D'])==float(r[g+'_U'])*(float(r[g+'_Z'])>0)
        assert float(r[g+'_A'])==max(0,float(r[g+'_Z']))
assert not total(rows('fp64'),'outside')
for h in 'FV':
    x=select(rows('candidate_1150'),'group',h)
    assert sorted(int(v['channel']) for v in x)==list(range(256))
    for t in x:
        v={k:float(a) for k,a in t.items() if k!='group'}
        close(v['predicted'],v['dB']*(v['xP']+v['xOther'])/2)
        close(v['dW'],v['mask']+v['upstream']+v['input']+v['residual'])
        close(v['dW']-v['predicted'],v['fit_residual'])
        assert ok(v['dW'],v['predicted'])
    assert total(x,'changed')==js('prediction_summary')[h]['row_bad']
a=rows('intervention_results');b=rows('residual_analysis')
for lab,item in log.items():
    if not lab.startswith('I'):continue
    assert item['same_receiver_forward']
    for k in ['loss','up','input_hashes','state']:assert item[k]==log[item['group']][k]
    for gate in item['gate_records']:close(gate['u']*gate['after'],gate['d'])
    tests=select(a,'run',lab)
    for rel in ('original','receiver','donor'):
        r=select(tests,'relation',rel)
        t=select(r,'part','all')[0]
        layers=[i for i in r if i['part'].isdigit()]
        assert total(layers,'outside')==int(t['outside'])
        close(sum(float(i['l2'])**2 for i in layers),float(t['l2'])**2)
        if rel=='receiver' and lab.startswith(('I0','I5','I3')):assert total(r,'outside')==0
        if rel=='donor' and lab.startswith('I6all'):assert total(r,'outside')==0
    for row in select(b,'run',lab):
        assert int(row['original'])==int(row['overlap'])+int(row['removed'])
        assert int(row['residual'])==int(row['overlap'])+int(row['new'])
        assert int(row['fixed_P_residual'])==int(row['fixed_P_remaining'])+int(row['fixed_P_new'])
        if row['part']=='all':
            rec=select(tests,'part','all')
            x=float(select(rec,'relation','original')[0]['l2'])
            if x:close(float(row['recovery']),1-float(select(rec,'relation','donor')[0]['l2'])/x)
            print(lab,row['fixed_P_residual'])
for k in ['FP','PF','VP','PV']:
    t=select(rows('historical_test'),'run','I6all_'+k)
    assert len(t)==6 and not total(t,'residual_fixed_P') and not total(t,'outside_donor')
print('OK: scalar evidence and internal consistency only')
