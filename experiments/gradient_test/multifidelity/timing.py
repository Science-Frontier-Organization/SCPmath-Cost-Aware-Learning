"""Additional wall-clock check without concurrent experimental workers."""
import csv
import time
import numpy as np
import torch
from strong import step,PLANS
from replicate import PLANS as EXTRA, OUT as REP_DATA
from train import RUN,SPECS,datasets,models,streams,optimizer,update,P,L
from losses import apply,rollout

PLANS.update(EXTRA)
PLAIN=['full','thin','online_fwd','labels']
TEST=PLAIN+list(PLANS)
REPEATS=4
WINDOW=8


def bench(name,steps,seed,t,data):
    _,s=models()
    opt=optimizer(s)
    ix,u,rg=streams(seed)
    perm=torch.stack([torch.randperm(16,generator=rg) for _ in range(steps+2)])
    for j in range(steps+2):
        if j==2:
            start=time.perf_counter()
            cpu=time.process_time()
        if name in PLANS:
            p=PLANS[name]
            pick=perm[j,:p[0]]
            step(s,t,opt,data[ix[j,pick],:P],u[j,pick],p)
        elif name=='online_fwd':
            z=rollout(s,data[ix[j,:16],:P],u[j,:16],16,L,L)
            target=t(z[:,:-1])[:,P-1:]
            apply(s,opt,z,target,False)
        else:
            spec=SPECS[name]
            update(s,t,opt,data[ix[j,:spec[0]]],u[j],rg,spec,None)
    return (time.perf_counter()-start)/steps,(time.process_time()-cpu)/steps


def main():
    deadline=time.perf_counter()+480
    while REP_DATA.exists() and len(list(REP_DATA.glob('*.csv')))<6 and time.perf_counter()<deadline:
        time.sleep(3)
    data,_,_=datasets()
    t,_=models()
    assert torch.get_num_threads()==1
    log=[]
    for i in range(REPEATS):
        for name in np.random.default_rng(6128+i).permutation(TEST):
            wall,cpu=bench(name,WINDOW,601+i,t,data)
            log.append(dict(method=name,repeat=i,steps=WINDOW,sec_step=wall,cpu_step=cpu))
        print('timing repeat',i+1,flush=True)
    with (RUN/'timing.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    for name in TEST:
        v=[e['sec_step'] for e in log if e['method']==name]
        print(name,np.round(v,4),np.round(np.median(v),4))


if __name__=='__main__':
    main()
