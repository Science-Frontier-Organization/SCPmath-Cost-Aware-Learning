"""Check if evaluation can use smaller, cache-friendly batches without changing a single score.
Does not modify the registered training, policy or reference evaluation implementation.
"""
import time
from causal_train import torch,F,model,score,Segments,M,W,SEQ
from catalog_replicate import get_model
from utils import write_table,write_json
import numpy as np
@torch.inference_mode()
def tiled(net,d,tile):
    out=np.zeros((d.N,4),float)
    for k in range(1,M+1):
        j=np.where(d.K==k)[0]
        t=k*W
        block=max(1,tile//t)
        for a in range(0,len(j),block):
            ix=j[a:a+block]
            y=d.y[ix,:t]
            v=net(d.x[ix,:t])
            loss=F.cross_entropy(v.flatten(0,1),y.reshape(-1),reduction='none').reshape(-1,t)
            hit=v.argmax(-1)==y
            end=d.tail[ix,:t]
            vals=torch.stack([loss.sum(1),hit.sum(1),(loss*end).sum(1),(hit&end).sum(1)],1)
            np.add.at(out,d.owner[ix],vals.numpy().astype(float))
    L=d.story_lengths
    tail=L-2*L//3
    out/=np.stack([L,L,tail,tail],1)
    assert np.isfinite(out).all()
    return out.astype('f')
def bench():
    d=Segments('probe').attach()
    rng=np.random.default_rng(78854)
    records=[]
    path=SEQ/'eval_bench'
    path.mkdir(exist_ok=True)
    for label in ('initial','causal','reset64'):
        net=get_model(label)
        with torch.inference_mode():
            net(d.x[:2])
        choices=[0,512,1024,2048,3072]
        order=rng.permutation(choices)
        times={};outputs={}
        for t in order:
            t=int(t)
            start=time.perf_counter()
            outputs[t]=tiled(net,d,t) if t else score(net,d)
            times[t]=time.perf_counter()-start
            print(label,t,round(times[t],3),flush=True)
        for t in choices:
            v=outputs[t];ref=outputs[0]
            row=dict(label=label,tile=t,seconds=times[t],ratio=times[t]/times[0],
                     maxdiff=np.max(abs(v-ref)),count=np.sum(v!=ref),acc_diff=np.sum(v[:,1]!=ref[:,1]))
            records.append(row)
            print('verify',t,row['count'],row['maxdiff'],flush=True)
        with (path/f'{label}.npz').open('xb') as h:np.savez_compressed(h,order=order,raw=np.stack([outputs[t] for t in order]))
    write_table(path/'bench.csv',records)
    eligible=[t for t in choices if all(r['count']==0 for r in records if r['tile']==t)]
    def duration(t):return np.mean([r['seconds'] for r in records if r['tile']==t])
    speed=min(eligible,key=duration)
    pick=speed if duration(speed)<.9*duration(0) else 0
    write_json(path/'preferred.json',dict(selected=pick,raw=duration(0),option=duration(pick),eligible=eligible))
if __name__=='__main__':bench()
