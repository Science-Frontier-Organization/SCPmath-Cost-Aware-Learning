"""Cost and validation curves for fresh, corrected, reused and text-based training."""
import time, csv, argparse, os, json
import numpy as np
import torch
from torch.nn import functional as F
from teacher import HERE, RUN, fit, target, valid, work, fit_ops, examples, models, kl, P,L
from experiment import BATCH,LR,rollout,targets,evaluate

SEEDS=tuple(range(401,407))
# (number of samples, steps, uses reference text, teacher depth, full-depth rows, repeats)
SPECS={
 'full': (24,96,False,5,24,1),
 'thin': (16,144,False,5,16,1),
 'correct': (16,144,False,4,8,1),
 'proxy': (16,144,False,4,0,1),
 'reuse2': (16,192,False,5,16,2),
 'text': (16,128,True,5,16,1),
 'text_correct': (16,128,True,4,8,1),
 'labels': (16,144,True,0,0,1),
}
WORK=HERE.parent/'tmp'/'mf_states'
RAW=RUN/'runs'
CAL_N=64


def datasets():
    x,_=examples()
    assert len(x)>=12536
    # Equal length prefixes. Split by unique 129-token excerpt. Neither final split used in pilot.
    return x[:10000,:P+L],x[12280:12536],x[11256:12280]


def optimizer(s):
    return torch.optim.AdamW(s.parameters(),lr=LR,betas=(.9,.99),weight_decay=.01,foreach=True)


def streams(seed):
    rg=torch.Generator().manual_seed(seed)
    idx=torch.randint(10000,(192,BATCH),generator=rg)
    u=torch.rand(192,BATCH,L,generator=rg)
    return idx,u,torch.Generator().manual_seed(50000+seed)


def cost(name,k):
    n,_,text,d,m,rep=SPECS[name]
    fresh=(k+rep-1)//rep
    train,_=work(n,d,m,False)
    all_s,teacher=work(n,d,m,not text)
    cal=fit_ops(CAL_N) if 0<d<5 else 0
    return dict(new_samples=fresh*n,generated=fresh*n*L if not text else 0,
                full_rows=fresh*m,student_ops=train*k+(all_s-train)*fresh,
                teacher_ops=teacher*fresh,setup_ops=cal,
                flop_proxy=train*k+(all_s-train+teacher)*fresh+cal)


def update(s,t,opt,batch,u,choice,spec,bridge):
    n,_,text,d,m,rep=spec
    # A repeated update uses the same generation and the same detached teacher target.
    seq=batch if text else rollout(s,batch[:,:P],u[:n],n,L,L)
    mask=valid(seq)
    inp=seq[:,:-1]
    with torch.no_grad():
        if d==5:
            teach=t(inp)[:,P-1:]
        elif d:
            chosen=torch.randperm(n,generator=choice)[:m]
            teach=target(t,inp,d,bridge,chosen)[:,P-1:]
    for _ in range(rep):
        opt.zero_grad(set_to_none=True)
        logits=s(inp)[:,P-1:]
        if d:
            loss=(kl(logits,teach)*mask).sum()/(n*L)
        else:
            hard=F.cross_entropy(logits.reshape(-1,512),seq[:,P:].flatten(),reduction='none')
            loss=(hard.view(n,L)*mask).sum()/(n*L)
        loss.backward()
        opt.step()


def train_one(name,seed,t,data,dev,tdev,save_steps=None,heldout=None):
    spec=SPECS[name]
    n,steps,text,d,m,rep=spec
    _,s=models()
    opt=optimizer(s)
    ix,u,choice=streams(seed)
    sec=cpu=0.
    hist=[]
    tic,pc=time.perf_counter(),time.process_time()
    bridge=fit(t,data[:CAL_N,:-1],[d])[d] if 0<d<5 else None
    sec=time.perf_counter()-tic
    cpu=time.process_time()-pc
    setup=sec
    path=RAW/f'{name}_{seed}'
    if save_steps is not None:
        steps=max(save_steps)
        with path.with_suffix('.csv').open() as h:
            checks={int(row['step']):float(row['dev_ce']) for row in csv.DictReader(h)}
    state_dir=WORK/f'{name}_{seed}'
    if save_steps is None:
        state_dir.mkdir(parents=True,exist_ok=True)
    for i in range(0,steps,rep):
        j=i//rep
        tic,pc=time.perf_counter(),time.process_time()
        update(s,t,opt,data[ix[j,:n]],u[j],choice,spec,bridge)
        sec+=time.perf_counter()-tic
        cpu+=time.process_time()-pc
        step=i+rep
        if step%8==0:
            scores=evaluate(s,dev,tdev)
            assert torch.isfinite(scores).all()
            if save_steps is None:
                row=dict(name=name,seed=seed,step=step,setup_sec=setup,train_sec=sec,cpu_sec=cpu,
                         **cost(name,step))
                row.update(dict(zip(('dev_kl','dev_ce','dev_acc','dev_tail','dev_tail_kl'),scores.mean(0).tolist())))
                hist.append(row)
                np.save(RAW/f'{name}_{seed}_{step}_dev.npy',scores.numpy())
                # All checkpoints written locally. Test set is not consulted during selection.
                torch.save(s.state_dict(),state_dir/f'{step}.pt')
            else:
                assert abs(float(scores[:,1].mean())-checks[step])<3e-6
                if step in save_steps:
                    np.save(RAW/f'{name}_{seed}_{step}_test.npy',evaluate(s,*heldout).numpy())
    if save_steps is None:
        with path.with_suffix('.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows(hist)
        print(seed,name,steps,round(sec,2),'dev',hist[-1]['dev_ce'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    parser.add_argument('--modes',nargs='+',default=tuple(SPECS))
    parser.add_argument('--rerun-selected',action='store_true')
    args=parser.parse_args()
    RAW.mkdir(exist_ok=True,parents=True)
    data,dev,hold=datasets()
    t,s=models()
    tdev=targets(t,dev)
    opt=optimizer(s)
    for mode in args.modes:
        spec=SPECS[mode]
        n,_,_,d,_,_=spec
        b=fit(t,data[:CAL_N,:-1],[d])[d] if 0<d<5 else None
        update(s,t,opt,data[:n],torch.rand(n,L,generator=torch.Generator().manual_seed(6)),
               torch.Generator().manual_seed(7),spec,b)
    if args.rerun_selected:
        steps=json.loads((RUN/'frozen.json').read_text())['evaluate']
        test=(hold,targets(t,hold))
    for seed in args.seeds:
        for name in np.random.default_rng(seed+42).permutation(args.modes):
            if args.rerun_selected:
                train_one(name,seed,t,data,dev,tdev,steps[name],test)
            else:
                train_one(name,seed,t,data,dev,tdev)


if __name__=='__main__':
    main()
