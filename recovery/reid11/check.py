"""仅用公开表格核对原预期，参数是含 cpu 和 ppu 两个子目录的目录。"""
import sys,csv,math,ast,json
from pathlib import Path
from collections import Counter
base=Path(sys.argv[1])
def table(key):
    with (folder/(key+'.csv')).open() as f:return list(csv.DictReader(f))
def near(x,y):
    assert math.isfinite(x+y) and abs(x-y)<=1e-5+1e-4*abs(y),(x,y)
for device in ['cpu','ppu']:
    folder=base/device
    assert (folder/'initial.csv').read_bytes()==(base/'cpu/initial.csv').read_bytes()
    assert json.loads((folder/'environment.json').read_text())['count']==int(device=='ppu')
    w={r['case']:r for r in table('windows')}
    assert [k for k,v in w.items() if v['error']]==['orig_R0'] and '768' in w['orig_R0']['error']
    for k,v in w.items():
        assert v['after']=='/'.join(m[:int(v['limit'])] for m in v['mask'].split('/'))
        assert v['after'].count('1')==int(v['valid'])
    for r in table('timeline'):
        times=ast.literal_eval(r['source'])
        prior=ast.literal_eval(r['pre'])
        size=int(w[r['case']]['t'])-1
        tag=r['case'][2:].rsplit('_',4)[0]
        ids={int(i['t']) for i in table('memory') if i['case'].rsplit('_',3)[0]==tag and i['cam']==r['cam'] and i['tid']==r['tid']}
        assert times==[v if v in ids else None for v in prior[len(prior)-min(len(prior),size):]]
        assert int(r['t']) not in prior and r['history_grad']=='False' and float(r['current_grad'])>0
        assert w[r['case']]['mask']==''.join('1' if v is not None else '0' for v in times).zfill(size)+'1'
    for r in table('reconstruction'):
        den=int(r['valid'])*256
        assert den==int(r['den1']) and int(r['den2'])==256*int(r['n'])
        near(float(r['actual1']),float(r['sum1'])*0.1/max(1,den))
        near(float(r['actual2']),sum(ast.literal_eval(r['per_target2']))*0.1/int(r['den2']))
    for r in table('scale'):near(float(r['g']),float(r['single'])/int(r['n']))
    rows=table('math')
    print(device,len(w),len(rows),sum(int(r['total']) for r in rows),Counter(r['item'] for r in rows if int(r['bad'])))
    assert all(r['finite']=='True' and not int(r['bad']) for r in rows)
    y={r['case']:int(r['bad']) for r in table('interventions') if r['item']=='y'}
    for s in range(733,736):
        for k in ['R1','R3','R6','R7','Rc']:
            for mode in ['train','eval']:
                h=f'{s}_{k}_{mode}_'
                for action in ['outside','repeat','target','camera']:assert y[h+action]==0
                assert bool(y[h+'current'])==(k!='R1')
                for i in range(int(w[h+'base']['t'])):
                    assert bool(y[h+'slot'+str(i)])==(i<int(w[h+'base']['used']))
            if k in ['R3','R6','R7']:
                assert not y[h+'swap'] and not y[h+'reverse'] and y[h+'pre0']
                for n in range(3):assert y[f'cold{s}_{n}_{k}']
        for n in range(3):assert not y[f'cold{s}_{n}_R1']
        for k in [3,6]:
            for n in range(8):assert bool(y[f'N{s}_{n}_R{k}_vs7'])==(n>=k)
        for case in ['repeat','restore','new','empty','short']:
            assert bool(y[f'state{s}_{case}_R7_eval'])==(case not in ['repeat','restore'])
            assert not y[f'state{s}_{case}_Rc_eval']
    assert not y['timeclip1'] and not y['timeclip2'] and y['timeraw1'] and y['timeraw2']
    assert all(r['last']==r['history_last']=='True' for r in table('duplicate'))
    print(device,'汇总与预设机制相符，原始功能仍失败')
