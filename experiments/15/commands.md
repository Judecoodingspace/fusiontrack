# 复验与证据格式

从研究仓库根目录执行。依赖第01轮本地六张样本、第03轮已校验扩展及原环境，禁止自动下载。目录必须为全新的本机临时树。复用13轮 prepare.py 从 9371af07ce680f226a713d5b3678cf6e21b7121d 取源码并逐文件对照，应用[既有差异](../13/minimal.patch)，不写生产目录。run.py 读取13轮 run.py 开头至 zero 记录前的真实数据和初始化代码，只扩展范围到第三帧。使用 env13 的设备、初始化和离线构造约束。

```bash
set -e
G=recovery/nonempty15
R=$(mktemp -d /tmp/ft15.XXXXXXXX)
python -B recovery/forward13/prepare.py "$R/final"
CUDA_VISIBLE_DEVICES='' python -B "$G/ops.py" "$R/final" cpu
CUDA_VISIBLE_DEVICES=0 python -B "$G/ops.py" "$R/final" ppu
CUDA_VISIBLE_DEVICES=0 python -B "$G/run.py" "$R/final" run
python -B "$G/check.py" "$R/final"
# 只复核公开记录无需模型或设备
python -B "$G/check.py"
sha256sum -c experiments/15/manifest.sha256
```

正式批次 2027-01-02 UTC 02:22:55–02:23:52（含提交），上述前五条退出码均为0。正式目录 /tmp/ft15.ixVlkQvs/final，640980809 字节（含派生时间线）；raw 目录639216011字节，248个文件，含自然输出、编辑后副本、状态和局部追踪。父目录 raw.sha256 的 SHA-256 为 1a950f31c07fc25cea194357b452e2ffeb9f73ddf867459b133be859df626f2f，可在 final 执行 sha256sum -c ../raw.sha256。重复初始化模板的临时输出仅留同名末次，正式序列按案例分开。未写持久卷，无 bundle，Notebook 重建可能丢失临时材料。公开哈希不能还原原张量，需按上述命令重算。

## 读表

- 每个前向 JSON 的 natural 为当次干预前摘要，仅 natural 组全程无干预。每个摘要为形状、原始连续字节 SHA-256、最小、最大；native 为层名、值、采样位置、注意力权重。suffix 逐行存查询与参考哈希；track_consumer 为第1层入口轨迹查询指纹。浮点比较数组为元素数、超差数、最大绝对差、差的二范数。空对照仅比较共同的检测部分。
- 每组同名 JSON 存 post 过程。start 是旧状态，old 已经刷新得分和失踪数，born 为抑制后新行，end 是更新器输出。edits 每条为原行、目标分数、修改前后各自的 logit 和框；actual 为重新计算分数。nms 是候选内部索引。memory_sample 依次为旧记忆、输出、更新后记忆的第0分量；query_sample 为旧查询、网络结果、写回查询。长向量公开指纹和误差，完整数据留在本机。
- [失败与复验](failures.txt)另列。以下为附加统计复核，仓库根目录将代码块存为临时脚本后传入新的结果目录作为首参。不要在归档目录覆盖时间线。

```python
import csv,json,sys,math,copy
from pathlib import Path
s=Path('recovery/nonempty15')
sys.path.insert(0,str(s))
from check import *
logs={}
for k in ['natural','single','solo','direct','reverse','one','grow','large']:
    m=0
    for tag,l in read(k).items():
        d=read(tag)
        assert l['counter']==m
        assert [r['id'] for r in l['born']]==list(range(m,m+len(l['born'])))
        m+=len(l['born'])
        assert l['after_counter']==m
        logs[tag]=[tag,d['n'],d['scores'][3],l['candidates'],l['nms'],l['counter'],m,
                   [r['id'] for r in l['end']],l['local'],l['visible'],l['high'],l['isolated']]
        if k=='natural' and d['i']<=2:
            z=json.load(open('experiments/13/'+tag.replace('natural','F0')+'.json'))
            for key in d['natural']:
                assert z['outputs'][key]['sha']==d['natural'][key][1],key
with (e/'timeline.csv').open('w') as f:
    csv.writer(f,lineterminator='\n').writerows([['case','n','raw_max_all','passed_after_control','nms','before','after','ids','births','local_visible','high','isolated'],*logs.values()])
print('frames',len(logs))
a=series('single','c001')
b=series('reverse','c001')
b[1][1]['end'][0]['long_memory']=series('solo','c002')[1][1]['end'][0]['long_memory']
assert local(b[1][1])!=local(a[1][1])
print('other-view long_memory pollution distinguished')
for x in read('uprobe')['base'],read('uprobe')['changed']:verify_post(x)
for label in ['mixed','partial','drop']:
 print(label,[v['id'] for v in read('removals')[label]['end']])
for i in [1,2,3]:
 x=read(f'single_c001_{i}')
 print(i,x['n'],[v[2][0][1] for v in x['native'][6:]])
for k in ['query_embed','ref_pts','long_memory','last_output']:
 print(k,max(v['checks'][k]['error'][2] for z in ['natural','single','solo','direct','reverse','one','grow','large','risk','life','removals'] for v in read(z).values()))
```
