"""仅为指定图像和标注提供可追溯的附加列。"""
from collections import Counter
from pathlib import Path
import torch,math

def parse(path):
    rows=[]
    for line,s in enumerate(Path(path).read_text().splitlines(),1):
        a=s.split()
        if len(a)==5:a=['0']+a
        if len(a)!=6:continue
        try:r=[int(a[0]),int(a[1]),*map(float,a[2:])]
        except ValueError:continue
        rows.append((line,r))
    return rows

def flags(ids,other):
    c=Counter(ids)
    o=Counter(other)
    local=[x>=0 and c[x]==1 for x in ids]
    return local,[ok and o[x]<=1 for x,ok in zip(ids,local)]

def annotate(image,paths,raw,info):
    p=Path(image)
    view=p.parent.name
    k=int(p.stem)
    if not p.is_file():raise FileNotFoundError(p)
    rows=parse(paths[view][k])
    assert [r for _,r in rows]==raw
    if any(not math.isfinite(y) for _,r in rows for y in r):raise ValueError('nonfinite')
    if (info['area']<=0).any():raise ValueError('area')
    ids=[r[1] for _,r in rows]
    others=[r[1] for v in paths if v!=view for _,r in parse(paths[v][k])]
    local,cross=flags(ids,others)
    info.update(physical=torch.tensor([l for l,_ in rows],dtype=torch.long),
                parsed=torch.arange(len(rows)),local=torch.tensor(ids,dtype=torch.long),
                det_valid=torch.ones(len(rows),dtype=torch.bool),
                id_valid=torch.tensor(local,dtype=torch.bool),pair_valid=torch.tensor(cross,dtype=torch.bool))
    return info
