"""Use development data only to select a common checkpoint for each method.
Recreate missing checkpoints with the original stream. No timing from replays used.
"""
import csv
import json
import argparse
import numpy as np
import torch
from experiment import BASE, SEEDS, MODES, LR, BATCH, P, L, plans, do_step, targets, evaluate
from model import examples,models

RUNS=BASE/'runs'


def curves(mode,seed):
    with (RUNS/f'{mode}_{seed}.csv').open(encoding='utf-8') as f:
        return {int(r['step']):{k:float(v) for k,v in r.items() if k!='mode'} for r in csv.DictReader(f)}


def select():
    def all_curves(mode):
        return [curves(mode,seed) for seed in SEEDS]
    def at(ds,j):
        return np.array([[d[j][k] for k in ('ce','tail_ce','acc')] for d in ds]).mean(0)
    base=at(all_curves('full'),96)
    target={'full':96}
    for method in MODES[1:]:
        ds=all_curves(method)
        target[method]=None
        for step in sorted(ds[0]):
            diff=at(ds,step)-base
            if diff[0]<=0 and diff[1]<=0 and diff[2]>=0:
                target[method]=step
                break
    return target


def rerun(seed,j,mode,data,teacher,dev,devlog,test,testlog):
    if not j or j in (96,144):
        return
    _,s=models()
    opt=torch.optim.AdamW(s.parameters(),lr=LR,betas=(.9,.99),weight_decay=.01,foreach=True)
    rng=torch.Generator().manual_seed(seed)
    ix=torch.randint(10000,(144,BATCH),generator=rng)
    u=torch.rand(144,BATCH,L,generator=rng)
    hist=curves(mode,seed)
    for i in range(j):
        do_step(s,teacher,opt,data[ix[i],:P],u[i],plans(mode))
        if (i+1)%8==0:
            check=evaluate(s,dev,devlog).mean(0).numpy()
            expected=np.array([hist[i+1][k] for k in ('kl','ce','acc','tail_ce','tail_kl')])
            np.testing.assert_allclose(check,expected,rtol=0,atol=1e-6)
    val=evaluate(s,test,testlog)
    np.save(RUNS/f'{mode}_{seed}_step{j}.npy',val.numpy())
    print('matched checkpoint',mode,seed,j,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--select-only',action='store_true')
    args=p.parse_args()
    selection=select()
    print(selection,flush=True)
    if args.select_only:
        (BASE/'selected.json').write_text(json.dumps(selection,indent=2)+'\n',encoding='utf8')
    else:
        data,_=examples()
        teacher,_=models()
        dev=data[10000:10128]
        test=data[10128:10640]
        devlog,testlog=targets(teacher,dev),targets(teacher,test)
        for seed in args.seeds:
            for mode,j in selection.items():
                rerun(seed,j,mode,data,teacher,dev,devlog,test,testlog)
