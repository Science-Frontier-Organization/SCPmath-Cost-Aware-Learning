"""Independent fixed-budget experiment under the stronger forward distillation target."""
import argparse
import time
import csv
import torch
import numpy as np
from train import RUN, P, L, streams, models, optimizer, evaluate, targets, valid
from model import read, CORPUS, examples
from torch.nn import functional as F
from extras import sample_t, teacher_cost

OUT=RUN/'strong'
# samples, long samples, end, common length, compensation
PLANS={'full16':(16,16,64,64,False), 'quota':(16,8,64,32,True),
       'thin12':(12,12,64,64,False),'short48':(16,16,48,48,False),
       'flat':(16,8,64,32,False)}
SEEDS=range(501,507)


def heldout():
    x,enc=examples()
    raw=list(dict.fromkeys(s.strip() for s in read(CORPUS).decode().split('<|endoftext|>') if s.strip()))
    order=np.random.default_rng(7841).permutation(len(raw))
    extension=enc.encode([raw[i] for i in order[13000:14500]],add_bos=True,num_threads=3)
    seen=set(map(tuple,x.tolist()))
    rows=[]
    for ids in extension:
        k=tuple(ids[:129])
        if len(k)==129 and k not in seen:
            seen.add(k)
            rows.append(k)
            if len(rows)==512:break
    assert len(rows)==512
    return x[:10000,:P],torch.tensor(rows)


def ops(name):
    n,m,end,cut,_=PLANS[name]
    def one(length):
        t=P-1+length
        layer=2*t*(64*192+3*64*172)+2*64*t*(t+1)
        return 3*(3*layer+2*t*64*512)+5*layer+2*length*64*512
    return m*one(end)+(n-m)*one(cut)


@torch.no_grad()
def rollout_t(t,x,u,m,end,cut):
    n=len(x)
    buf=torch.empty(t.n,2,n,P+end,4,8)
    seq=torch.zeros(n,P+end,dtype=torch.long)
    seq[:,:P]=x
    z=torch.zeros(n,end,512)
    for i in range(end):
        b=n if i<cut else m
        j=P+i-1
        a=t(x,buf,0,last=True) if i==0 else t(seq[:b,j:j+1],buf,j,last=True)
        z[:b,i]=a
        v=a.softmax(-1).cumsum(-1)
        seq[:b,i+P]=torch.searchsorted(v,u[:b,i,None].contiguous()).squeeze(1).clamp(max=511)
    return seq,z


def step(s,t,opt,x,u,plan):
    n,m,end,cut,cor=plan
    seq,z=rollout_t(t,x,u,m,end,cut)
    denom=n*end if cor else m*end+(n-m)*cut
    opt.zero_grad(set_to_none=True)
    for a,b,h in [(0,m,end),(m,n,cut)]:
        if a==b:continue
        ids=seq[a:b,:P+h]
        logits=s(ids[:,:-1])[:,P-1:]
        loss=-(z[a:b,:h].softmax(-1)*logits.log_softmax(-1)).sum(-1)*valid(ids)
        obj=(loss[:,:cut].sum()+n/m*loss[:,cut:].sum()) if cor else loss.sum()
        (obj/denom).backward()
    opt.step()


def run(seed,t,data,test,truth):
    ix,u,rng=streams(seed)
    perm=torch.stack([torch.randperm(16,generator=rng) for _ in range(96)])
    rows=[]
    for name in np.random.default_rng(seed+91).permutation(list(PLANS)):
        _,s=models()
        opt=optimizer(s)
        plan=PLANS[name]
        n,m,end,cut,cor=plan
        elapsed=cpu=0.
        for j in range(96):
            t0,p0=time.perf_counter(),time.process_time()
            pick=perm[j,:n]
            step(s,t,opt,data[ix[j,pick]],u[j,pick],plan)
            elapsed+=time.perf_counter()-t0
            cpu+=time.process_time()-p0
            k=j+1
            if k==96 or (name=='full16' and k in [80,88]):
                ev=evaluate(s,test,truth)
                assert torch.isfinite(ev).all()
                np.save(OUT/f'{name}_{seed}_{k}.npy',ev.numpy())
                rows.append(dict(method=name,seed=seed,step=k,generated=k*(m*end+(n-m)*cut),
                                 flop_proxy=k*ops(name),train_sec=elapsed,cpu_sec=cpu))
        print(seed,name,round(elapsed,2),flush=True)
    with (OUT/f'{seed}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    OUT.mkdir(exist_ok=True,parents=True)
    data,test=heldout()
    t,s=models()
    truth=targets(t,test)
    assert ops('full16')==teacher_cost(1,1)['flop_proxy']
    u=torch.rand(16,L,generator=torch.Generator().manual_seed(83))
    x,z=sample_t(t,data[:16],u)
    opt=optimizer(s)
    for n,m,end,cut,cor in PLANS.values():
        a,b=rollout_t(t,data[:n],u[:n],m,end,cut)
        for j,k,h in [(0,m,end),(m,n,cut)]:
            if j==k:continue
            assert torch.equal(a[j:k,:P+h],x[j:k,:P+h])
            torch.testing.assert_close(b[j:k,:h],z[j:k,:h],atol=4e-5,rtol=1e-5)
        step(s,t,opt,data[:n],u[:n],(n,m,end,cut,cor))
    for seed in args.parse_args().seeds:
        run(seed,t,data,test,truth)
