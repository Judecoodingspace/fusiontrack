# 仅审核检查器的人工错误

下列公开材料独立复核命令退出 0。保留原分母，分别抹掉一整路分子、重复加入两路首帧、再除一次全局计数，同时伪改任务调用与总日志，测试外部参考能否拒绝。未对真实运行实施修改。

```bash
E=experiments/17
python -B - "$E" <<'PY'
import sys
sys.path.insert(0,'recovery/supervision17')
from check import *
for m in ('A0','A1'):
 d=get('D3',m+'fixed')
 z=cells(d)
 om=get('D3',m+'state')['omega']
 for op,r in get('D3',m+'totals')['fixed'].items():
    for kind in ['omit_view','repeat_frame','normalize_twice']:
        f=deepcopy(r)
        for name,y in f.items():
            inputs=deepcopy(z)
            if '+' in name:inputs[name.split('+')[1]][1]+=256
            if kind=='omit_view':
                for k in ('c0010','c0011'):inputs[k][1]=0
            if kind=='repeat_frame':
                for k in ('c0010','c0020'):inputs[k][1]*=2
            x=sum(inputs[k][1]*w for k,w in zip(keys,weights(z,op,'F')))
            if kind=='normalize_twice':x/=66
            a=.5*(math.exp(-om['omega1'])*x+om['omega1']+om['omega2'])
            y.update(track=x,objective=a,log=a,calls=[[x,0,a]])
        try:verify(z,op,f,om)
        except AssertionError as err:print(m,op,kind,'rejected',err)
        else:raise AssertionError('missed')
PY

```

结果
    A0 G omit_view rejected (17.512226747744013, 31.63632331472455)
    A0 G repeat_frame rejected (47.454034324848294, 31.63632331472455)
    A0 G normalize_twice rejected (0.47933823204128106, 31.63632331472455)
    A0 V omit_view rejected (15.207986386198746, 31.854243054425808)
    A0 V repeat_frame rejected (47.781247609764115, 31.854243054425808)
    A0 V normalize_twice rejected (0.4826400462791789, 31.854243054425808)
    A1 G omit_view rejected (17.493420969356194, 31.625169623981826)
    A1 G repeat_frame rejected (47.43154801021923, 31.625169623981826)
    A1 G normalize_twice rejected (0.47916923672699735, 31.625169623981826)
    A1 V omit_view rejected (15.191655052335637, 31.846930252430134)
    A1 V repeat_frame rejected (47.7652052219649, 31.846930252430134)
    A1 V normalize_twice rejected (0.48252924624894145, 31.846930252430134)
