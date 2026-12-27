"""Evaluation-only speed and identity checks. This file never changes the optimizer or logits.
Keep existing operation order, batch composition and PyTorch reductions. Apply argmax to the
same float32 CPU buffer via an equivalent first-maximum implementation. Check for nonfinite NLL.
"""
import time
import numpy as np
from causal_train import torch,F,model,score,Segments,M,W,SEQ
from catalog_replicate import get_model
from utils import write_table,write_json,hash_of
EX=SEQ/'eval_bench'/'equivalence'

@torch.inference_mode()
def equal_score(net,d,option=1,check=False):
    out=np.zeros((d.N,4),float)
    for k in range(1,M+1):
        j=np.where(d.K==k)[0]
        t=k*W
        block=16 if k<=5 else 10
        for a in range(0,len(j),block):
            ix=j[a:a+block]
            y=d.y[ix,:t]
            v=net(d.x[ix,:t])
            flat=v.flatten(0,1)
            labels=y.reshape(-1)
            if option==1:
                loss=F.cross_entropy(flat,labels,reduction='none').reshape(-1,t)
                hit=torch.from_numpy(v.numpy().argmax(-1))==y
            else:
                # Cross-entropy is per row. Every row has the same inner stride and length.
                probs=[];pred=[]
                for z in range(0,len(flat),option):
                    q=flat[z:z+option]
                    pred.append(q.numpy().argmax(-1))
                    probs.append(F.cross_entropy(q,labels[z:z+option],reduction='none'))
                loss=torch.cat(probs).reshape(-1,t)
                hit=torch.from_numpy(np.concatenate(pred)).reshape(-1,t)==y
            if check:
                assert torch.isfinite(v).all()
                assert torch.equal(hit,v.argmax(-1)==y)
                assert torch.equal(loss,F.cross_entropy(flat,labels,reduction='none').reshape(-1,t))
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
    rng=np.random.default_rng(589411)
    records=[]
    EX.mkdir(exist_ok=True,parents=True)
    choices=[0,1,256,1024]
    for label in ('initial','causal','reset64'):
        net=get_model(label)
        with torch.inference_mode():
            net(d.x[:2])
        order=rng.permutation(choices)
        times={};outputs={}
        for a in order:
            a=int(a)
            start=time.perf_counter()
            outputs[a]=equal_score(net,d,a) if a else score(net,d)
            times[a]=time.perf_counter()-start
            print(label,a,round(times[a],3),flush=True)
        for a in choices:
            v=outputs[a];ref=outputs[0]
            row=dict(label=label,option=a,seconds=times[a],ratio=times[a]/times[0],
                     maxdiff=np.max(abs(v-ref)),count=np.sum(v!=ref),acc_diff=np.sum(v[:,1]!=ref[:,1]))
            records.append(row)
            print('verify',a,row['count'],row['maxdiff'],flush=True)
        with (EX/f'{label}.npz').open('xb') as h:np.savez_compressed(h,order=order,raw=np.stack([outputs[a] for a in order]))
    write_table(EX/'bench.csv',records)
    eligible=[t for t in choices if all(r['count']==0 for r in records if r['option']==t)]
    def duration(t):return np.mean([r['seconds'] for r in records if r['option']==t])
    speed=min(eligible,key=duration)
    # Keep any option changing the CE call boundaries as a benchmark only.
    pick=1 if 1 in eligible and duration(1)<.97*duration(0) else 0
    print('chosen',pick,'ratio',duration(pick)/duration(0))
    if pick:
        for label in ('causal','initial'):
            with np.load(EX/f'{label}.npz') as z:
                ref=z['raw'][np.where(z['order']==0)[0][0]]
            assert np.array_equal(equal_score(get_model(label),d,pick,True),ref)
    write_json(EX/'preferred.json',dict(selected=pick,raw=duration(0),option=duration(pick),eligible=eligible,
        fastest=speed,source=hash_of(__file__),rows=d.N,draw_seed=589411))

if __name__=='__main__':bench()
