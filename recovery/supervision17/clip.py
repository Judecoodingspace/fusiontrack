"""第17轮独立片段出口。每视角在最后一帧取一次活张量。"""
import torch
def finish(criteria,option,task):
    if option not in ('G','V') or not criteria:raise ValueError(option)
    parts=[]
    for v,c in criteria.items():
        assert len(c.n_gts)==2
        parts.append((c.get_sum_loss_dict(c.loss),sum(c.n_gts)))
    if option=='G':
        track=sum(x for x,n in parts)/max(1,sum(n for x,n in parts))
    else:
        track=sum(x/max(1,n) for x,n in parts)/len(parts)
    loss,_=task(track,track.new_zeros(()))
    return track,loss,dict(track=track.detach().item(),total=loss.detach().item())
