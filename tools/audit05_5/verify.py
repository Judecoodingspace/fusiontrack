"""Independent Decimal corner geometry and contract tests. No accelerator imports."""
import csv,json,sys,math
from decimal import Decimal as D
from collections import Counter
from pathlib import Path
from audit import parse,drift,sets,motion,compare

def tests():
    ok=parse(b'0 0 .5 .5 .2 .2')['ids']
    bad=parse(b'0 0 0 .2 .5 .2\n0 0 0 .2 .5 .2\n0 -1 .2 .3 -1 .1\nbroken')
    assert bad['flags']==Counter(zero=2,outside=2,size=1,negative=1,bad=1,duplicate_line=1)
    many=bad['ids']
    assert drift(ok,ok,None)=={0:'missing'} and drift(ok,ok,{})=={0:'lost'}
    assert drift(None,ok,ok) is None and drift(ok,ok,many)=={0:'ambiguous'}
    assert not drift(many,ok,ok) and sets(many,many)['MM']==[0]
    assert sets(ok,many)['1M']==[0] and sets(many,ok)['M1']==[0]
    assert len(motion('s','c',[ok,None,ok,many,ok])[0])==3
    assert compare((1,1,2,2),(3,1,2,2))[2]==0
    print('PASS missing, gaps, empty, duplicates, negative, invalid, malformed, bounds, disjoint')

def corner(row):
    x,y,w,h=map(D,row['raw'].split()[2:])
    return (1920*(x-w/2),1080*(y-h/2),1920*(x+w/2),1080*(y+h/2))

def verify(p):
    data=json.loads((p/'rows.json').read_text())
    def at(s,t,n,c='c002'):
        rows=data[f'labels/train/{s}/{c}/{t:08}.txt']['ids'][n]
        assert len(rows)==1
        return corner(rows[0])
    count=Counter()
    errors=[0.,0.,0.]
    cases=list(csv.DictReader((p/'cases.csv').open()))
    for v in cases:
        s,t,k,n=v['seq'],int(v['t']),int(v['k']),v['id']
        assert 4<=t<=100 and k in range(4)
        at(s,t,n,'c001')
        x,y,r,b=at(s,t,n)
        u,z,q,l=at(s,t-k,n)
        inter=max(0,min(q,r)-max(u,x))*max(0,min(l,b)-max(z,y))
        iou=inter/((r-x)*(b-y)+(q-u)*(l-z)-inter)
        d=((x+r-u-q)**2+(y+b-z-l)**2).sqrt()/2
        ratio=d/((r-x)**2+(b-y)**2).sqrt()
        for i,(name,value) in enumerate(zip(['d','r','iou'],[d,ratio,iou])):
            errors[i]=max(errors[i],abs(float(v[name])-float(value)))
        if not k:assert (d,iou)==(0,1)
        count[k]+=1
    assert max(errors)<1e-9
    print('verified',count,'max error d,r,iou',errors)
    stats=Path('experiments/01/statistics')
    old=list(csv.DictReader((stats/'shared_id_motion.csv').open()))
    seg=json.loads((p/'segments.json').read_text())
    for r in old:
        if r['id']=='0':continue
        a,=[x for x in seg if x['seq']=='S10P1' and x['cam']==r['camera'] and x['id']==int(r['id'])]
        assert (a['start'],a['end'])==(1,100)
        for name in ['xrange','yrange','net']:
            assert round(a[name],2)==float(r[{'xrange':'x_range_px','yrange':'y_range_px','net':'net_px'}[name]])
        print(r['camera'],r['id'],*[round(a[k],4) for k in ['net','total','xrange','yrange']])
    issues=Counter()
    borders=[]
    for path,frame in data.items():
        if not frame:continue
        for row in frame['lines']:
            if 'outside' in row['flags']:
                x,y,w,h=map(D,row['raw'].split()[2:])
                edge=max(w/2-x,h/2-y,x+w/2-1,y+h/2-1)
                issues[path.split('/')[2],str(edge>D('0.000001'))]+=1
                borders.append(float(edge))
    print('strict outside, by sequence and >1e-6',issues,'max',max(borders,default=0))
    print('01 issue categories',Counter(x['issue'] for x in csv.DictReader((stats/'abnormal_annotations.csv').open())))
    print('metadata diff',json.loads((p/'legacy_diff.json').read_text()))
    print('examples',[(path,[(v['line'],v['raw']) for v in rows]) for path,(_,rows) in json.loads((p/'crop_lines.json').read_text()).items() if 'c002' in path])
    assert all(not x['unknown_t'] or x['unknown_t']=='0' for x in csv.DictReader((p/'metrics.csv').open()))
    print('no missing controls')
if __name__=='__main__':
    tests()
    verify(Path(sys.argv[1]))
