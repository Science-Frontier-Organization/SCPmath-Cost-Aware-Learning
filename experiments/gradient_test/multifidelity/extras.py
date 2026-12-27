"""Reference-free teacher sampling controls, plus a text-only cheap-teacher ablation."""
import argparse
import time
import csv
import torch
import numpy as np
from teacher import fit_ops,work,models,kl,valid,L,P
import train
from train import RAW, WORK, datasets, optimizer, targets, evaluate, streams,SEEDS

EXTRAS={'teacher1':(16,112,False,5,16,1),
        'teacher4':(16,144,False,5,16,4),
        'reuse4':(16,192,False,5,16,4),
        'text_proxy':(16,128,True,4,0,1)}
train.SPECS.update(EXTRAS)


@torch.no_grad()
def sample_t(t,prompts,u):
    n=len(prompts)
    cache=torch.empty(t.n,2,n,P+L,4,8)
    seq=torch.empty(n,P+L,dtype=torch.long)
    seq[:,:P]=prompts
    z=torch.empty(n,L,512)
    for i in range(L):
        j=P+i-1
        logit=t(prompts,cache,0,last=True) if i==0 else t(seq[:,j:j+1],cache,j,last=True)
        z[:,i]=logit
        p=logit.softmax(-1).cumsum(-1)
        seq[:,i+P]=torch.searchsorted(p,u[:,i,None].contiguous()).squeeze(1).clamp(max=511)
    return seq,z


def teacher_cost(k,rep):
    n=16
    a,b=work(n,5,n,False)
    gen=k//rep
    t=gen*(b-2*n*(P-1)*64*512)
    return dict(new_samples=gen*n,generated=gen*n*L,full_rows=gen*n,
                student_ops=k*a,teacher_ops=t,setup_ops=0,flop_proxy=t+a*k)


def block(t,s,opt,x,u,rep):
    seq,z=sample_t(t,x,u)
    v=valid(seq)
    for _ in range(rep):
        opt.zero_grad(set_to_none=True)
        output=s(seq[:,:-1])[:,P-1:]
        loss=(kl(output,z)*v).sum()/(len(x)*L)
        loss.backward()
        opt.step()


def extra_one(name,seed,t,data,dev,tdev,save_steps=None,heldout=None):
    if not name.startswith('teacher'):
        return train.train_one(name,seed,t,data,dev,tdev,save_steps,heldout)
    n,steps,_,_,_,rep=EXTRAS[name]
    _,s=models()
    opt=optimizer(s)
    ix,u,_=streams(seed)
    path=RAW/f'{name}_{seed}.csv'
    folder=WORK/f'{name}_{seed}'
    if save_steps is None:
        folder.mkdir(parents=True,exist_ok=True)
    else:
        steps=max(save_steps)
        with path.open() as f:
            checks={int(row['step']):float(row['dev_ce']) for row in csv.DictReader(f)}
    sec=cpu=0.
    hist=[]
    for i in range(0,steps,rep):
        j=i//rep
        t0=time.perf_counter()
        c0=time.process_time()
        block(t,s,opt,data[ix[j,:n],:P],u[j,:n],rep)
        cpu+=time.process_time()-c0
        sec+=time.perf_counter()-t0
        k=i+rep
        if k%8==0:
            ev=evaluate(s,dev,tdev)
            assert torch.isfinite(ev).all()
            if save_steps is None:
                row=dict(name=name,seed=seed,step=k,setup_sec=0,train_sec=sec,cpu_sec=cpu,
                         **teacher_cost(k,rep))
                row.update(dict(zip(('dev_kl','dev_ce','dev_acc','dev_tail','dev_tail_kl'),ev.mean(0).tolist())))
                hist.append(row)
                np.save(RAW/f'{name}_{seed}_{k}_dev.npy',ev.numpy())
                torch.save(s.state_dict(),folder/f'{k}.pt')
            else:
                assert abs(float(ev[:,1].mean())-checks[k])<3e-6
                if k in save_steps:
                    np.save(RAW/f'{name}_{seed}_{k}_test.npy',evaluate(s,*heldout).numpy())
    if save_steps is None:
        with path.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows(hist)
        print(seed,name,steps,round(sec,3),'dev',hist[-1]['dev_ce'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--rerun-selected',action='store_true')
    args=p.parse_args()
    RAW.mkdir(exist_ok=True,parents=True)
    data,dev,hold=datasets()
    t,s=models()
    tdev=targets(t,dev)
    if args.rerun_selected:
        import json
        choices=json.loads((train.RUN/'frozen.json').read_text())['evaluate']
        test=hold,targets(t,hold)
    opt=optimizer(s)
    u=torch.rand(16,L,generator=torch.Generator().manual_seed(5))
    seq,logits=sample_t(t,data[:16,:P],u)
    diff=(logits-t(seq[:,:-1])[:,P-1:]).abs().max().item()
    print('KV error',diff,flush=True)
    assert diff<.001
    block(t,s,opt,data[:16,:P],u,2)
    for seed in args.seeds:
        for name in np.random.default_rng(932+seed).permutation(list(EXTRAS)):
            if args.rerun_selected:
                extra_one(name,seed,t,data,dev,tdev,choices[name],test)
            else:
                extra_one(name,seed,t,data,dev,tdev)
