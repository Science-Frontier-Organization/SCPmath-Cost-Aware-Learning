"""Fixed replication and milder truncation after the 25% generation cut.
Compare all four at step 96 only. The extra full16 80/88 files are not used for selection.
"""
import argparse
import numpy as np
from pathlib import Path
import csv
import sys

ROOT=Path(__file__).resolve().parent/'results'
OUT=ROOT/'replicate'
SEEDS=tuple(range(701,707))
PLANS={'full16':(16,16,64,64,False),'thin12':(12,12,64,64,False),
       'mild':(16,12,64,32,True),'thin14':(14,14,64,64,False)}


def execute(seeds):
    import torch
    import strong
    from model import read,CORPUS,examples
    from train import targets,models,optimizer,L
    OUT.mkdir(exist_ok=True,parents=True)
    x,enc=examples()
    raw=list(dict.fromkeys(s.strip() for s in read(CORPUS).decode().split('<|endoftext|>') if s.strip()))
    order=np.random.default_rng(7841).permutation(len(raw))
    more=enc.encode([raw[i] for i in order[13000:16500]],add_bos=True,num_threads=3)
    seen=set(map(tuple,x.tolist()))
    rows=[]
    for pos,v in enumerate(more,13000):
        k=tuple(v[:129])
        if len(k)==129 and k not in seen:
            seen.add(k)
            if pos>=14500:rows.append(k)
        if len(rows)==1024:break
    assert len(rows)==1024
    test=torch.tensor(rows)
    data=x[:10000,:strong.P]
    strong.OUT=OUT
    strong.PLANS=PLANS
    t,s=models()
    truth=targets(t,test)
    opt=optimizer(s)
    u=torch.rand(16,L,generator=torch.Generator().manual_seed(92))
    for p in PLANS.values():
        n=p[0]
        strong.step(s,t,opt,data[:n],u[:n],p)
    for seed in seeds:
        strong.run(seed,t,data,test,truth)


def analyze():
    from analysis import save,stats,compare,weights
    w=weights(5000,1024,69571)
    logs={}
    for i in SEEDS:
        with (OUT/f'{i}.csv').open() as f:
            for r in csv.DictReader(f):
                if r['step']=='96':logs[r['method'],i]=r
    def score(m):
        a=np.stack([np.load(OUT/f'{m}_{i}_96.npy') for i in SEEDS]).astype(float)
        assert a.shape==(6,1024,5) and np.isfinite(a).all()
        return a
    results=[]
    for m,ref in [(p,'full16') for p in PLANS]+[('mild','thin14')]:
        x,b=score(m),score(ref)
        d=dict(method=m,step=96,ref=ref,**compare(x,b,w,stats(b,w)))
        for field in ['generated','flop_proxy','train_sec','cpu_sec']:
            a,b=[np.array([float(logs[g,i][field]) for i in SEEDS]) for g in (m,ref)]
            d[field]=a.mean()
            d[field+'_saved']=1-a.mean()/b.mean()
            if field=='train_sec':
                lo,hi=np.quantile(1-(w[0]@a)/(w[0]@b),[.025,.975])
                d.update(sec_save_lo=lo,sec_save_hi=hi)
        print(m,ref,np.round(100*np.array([d[j] for j in ['ppl_rise','tail_rise','acc_loss','u95',
                                  'flop_proxy_saved','train_sec_saved','sec_save_lo','sec_save_hi']]),3))
        results.append(d)
    save(ROOT/'replication.csv',results)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    ap.add_argument('--analyze',action='store_true')
    args=ap.parse_args()
    if args.analyze:analyze()
    else:execute(args.seeds)
