"""Exploratory forward-loss ablations, selected using development curves only."""
import argparse
import csv
import time
import torch
import numpy as np
from torch.nn import functional as F
from extras import sample_t,teacher_cost
from train import RAW, WORK, SEEDS, datasets, targets, evaluate, models, optimizer, streams
from teacher import P,L,work,valid,rollout

N=16
T=96
METHODS=['teacher_fwd','teacher_hard','online_fwd']


def apply(s,opt,z,t,hard):
    mask=valid(z)
    opt.zero_grad(set_to_none=True)
    a=s(z[:,:-1])[:,P-1:]
    if hard:
        loss=F.cross_entropy(a.reshape(-1,512),z[:,P:].reshape(-1),reduction='none').reshape(N,L)
    else:
        loss=-(t.softmax(-1)*a.log_softmax(-1)).sum(-1)
    ((mask*loss).sum()/(N*L)).backward()
    opt.step()


def run(seed,modes,t,data,dev,tdev):
    teacher_sampling=modes[0].startswith('teacher_')
    assert all(m.startswith('teacher_')==teacher_sampling for m in modes)
    ix,u,_=streams(seed)
    states={}
    for name in modes:
        _,s=models()
        states[name]=(s,optimizer(s),[],[0.,0.])
        (WORK/f'{name}_{seed}').mkdir(exist_ok=True,parents=True)
    for j in range(T):
        start,pc=time.perf_counter(),time.process_time()
        prompt=data[ix[j,:N],:P]
        if teacher_sampling:
            z,target=sample_t(t,prompt,u[j,:N])
        else:
            z=rollout(states['online_fwd'][0],prompt,u[j,:N],N,L,L)
            target=t(z[:,:-1])[:,P-1:]
        # Both teacher-sampled runs charge the full generation, though executed together.
        sampling=time.perf_counter()-start,time.process_time()-pc
        for name in (modes if j%2==0 else modes[::-1]):
            s,opt,h,sec=states[name]
            st,p0=time.perf_counter(),time.process_time()
            apply(s,opt,z,target,name=='teacher_hard')
            sec[0]+=time.perf_counter()-st+sampling[0]
            sec[1]+=time.process_time()-p0+sampling[1]
            k=j+1
            if k%8==0:
                metrics=evaluate(s,dev,tdev)
                assert torch.isfinite(metrics).all()
                if teacher_sampling:
                    c=teacher_cost(k,1)
                else:
                    a,b=work(N,5,16)
                    c=dict(new_samples=k*N,generated=k*N*L,full_rows=k*N,student_ops=a*k,
                           teacher_ops=b*k,setup_ops=0,flop_proxy=k*(a+b))
                row=dict(name=name,seed=seed,step=k,setup_sec=0,train_sec=sec[0],cpu_sec=sec[1],**c)
                row.update(dict(zip(('dev_kl','dev_ce','dev_acc','dev_tail','dev_tail_kl'),metrics.mean(0).tolist())))
                np.save(RAW/f'{name}_{seed}_{k}_dev.npy',metrics.numpy())
                torch.save(s.state_dict(),WORK/f'{name}_{seed}'/f'{k}.pt')
                h.append(row)
    for name in modes:
        hist=states[name][2]
        with (RAW/f'{name}_{seed}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows(hist)
        print(seed,name,hist[-1]['dev_ce'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=p.parse_args()
    data,dev,_=datasets()
    t,s=models()
    tdev=targets(t,dev)
    RAW.mkdir(exist_ok=True,parents=True)
    u=torch.rand(N,L,generator=torch.Generator().manual_seed(8))
    z,b=sample_t(t,data[:N,:P],u)
    opt=optimizer(s)
    for hard in [False,True]:
        apply(s,opt,z,b,hard)
    for seed in args.seeds:
        order=[METHODS[:2],METHODS[2:]]
        for group in (order if seed%2 else order[::-1]):
            run(seed,group,t,data,dev,tdev)
