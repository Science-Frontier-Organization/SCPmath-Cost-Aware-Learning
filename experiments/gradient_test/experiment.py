"""CPU experiment on student-generated trajectories. Does not call a remote service."""
import argparse
import csv
import time
import os
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import HERE, models, examples

BATCH=24
P=9
L=64
CUT=16
DEFAULT_STEPS=96
EVERY=8
LR=0.001
SEEDS=(301,302,303,304,305,306)
MODES=('full','quota','thin','short','uncorrected')
BASE=HERE/'results'
torch.set_num_threads(int(os.environ.get('STORY_THREADS', '1')))
torch.set_num_interop_threads(1)


def plans(mode):
    # Input positions are P+actions-1. First P positions include prompt prefill.
    if mode=='full':
        return [(BATCH,L,1.,1.)]
    if mode=='thin':
        return [(BATCH*2//3,L,1.,1.)]
    if mode=='short':
        return [(BATCH,40,L/40,L/40)]
    if mode in ('quota','uncorrected','cv'):
        a,b,c=(1.,1.,2.) if mode=='quota' else (1.6,1.6,1.6)
        if mode=='cv':
            a,b,c=1.5,.5,2.
        return [(BATCH//2,L,b,c),(BATCH//2,CUT,a,a)]
    raise ValueError(mode)


@torch.no_grad()
def rollout(student, prompt, u, long_n, end, tail):
    # All prompts form an iid batch; indices [0:long_n] are the random continuation cohort.
    # u is indexed by (example, position), shared across methods, with independent rows.
    b=prompt.shape[0]
    cache=torch.empty(student.n,2,b,P+end,4,8)
    seq=torch.empty(b,P+end,dtype=torch.long)
    seq[:,:P]=prompt
    for i in range(end):
        n=b if i<tail else long_n
        if i==0:
            logits=student(prompt,cache,0,last=True)
        else:
            pos=P+i-1
            logits=student(seq[:n,pos:pos+1],cache,pos,last=True)
        cdf=logits.softmax(-1).cumsum(-1)
        seq[:n,P+i]=torch.searchsorted(cdf,u[:n,i,None].contiguous()).squeeze(1).clamp(max=511)
    return seq


def kl(student_logits,teacher_logits,reverse=True):
    s=F.log_softmax(student_logits,-1)
    t=F.log_softmax(teacher_logits,-1)
    if reverse:
        return (s.exp()*(s-t)).sum(-1)
    return (t.exp()*(t-s)).sum(-1)


def token_loss(student,teacher,seq):
    x=seq[:,:-1]
    # BOS marks story boundaries in this checkpoint. Include the terminal prediction.
    actions=seq[:,P:]
    stopped=(actions==1)|(actions==2)
    valid=(stopped.long().cumsum(1)-stopped.long()==0)
    with torch.no_grad():
        teach=teacher(x)[:,P-1:]
    model=student(x)[:,P-1:]
    return kl(model,teach)*valid,valid


def do_step(student,teacher,opt,prompt,u,plan):
    n=sum(g[0] for g in plan)
    long_n,end=plan[0][:2]
    shortest=plan[-1][1]
    buf=rollout(student,prompt[:n],u[:n],long_n,end,shortest)
    opt.zero_grad(set_to_none=True)
    start=valid=0
    for k,length,head,tail in plan:
        losses,mask=token_loss(student,teacher,buf[start:start+k,:P+length])
        start+=k
        valid+=mask.sum().item()
        loss=(head*losses[:,:CUT].sum()+tail*losses[:,CUT:].sum())/(n*L)
        loss.backward()
    opt.step()
    return valid


@torch.no_grad()
def targets(teacher,x):
    return torch.cat([teacher(z[:,:-1]) for z in x.split(32)])


@torch.no_grad()
def evaluate(student,x,logits):
    measures=[]
    for z,t in zip(x.split(32),logits.split(32)):
        out=student(z[:,:-1])
        fkl=kl(out,t,False)
        ce=F.cross_entropy(out.flatten(0,1),z[:,1:].flatten(),reduction='none').view_as(fkl)
        hit=(out.argmax(-1)==z[:,1:]).float()
        measures.append(torch.stack([fkl[:,P-1:].mean(1),ce[:,P-1:].mean(1),hit[:,P-1:].mean(1),
                                      ce[:,P-1+L:].mean(1),fkl[:,P-1+L:].mean(1)],1))
    return torch.cat(measures)


def counts(mode):
    # Dense matmul proxy: linear maps (attention projections, FFN, LM head)
    # plus causal QK and AV. Use 2 FLOPs per multiply-add.
    def forward(depth,t):
        dense=depth*(64*(64+32+32+64)+3*64*172)+64*512
        return 2*t*dense+depth*2*64*t*(t+1)
    actions=positions=ops=0
    for n,length,_,_ in plans(mode):
        t=P-1+length
        actions+=n*length
        positions+=n*t
        # Autoregressive generation only computes the head at the last prompt position.
        ops+=n*(4*forward(3,t)+forward(5,t)-2*(P-1)*64*512)
    return actions,positions,ops


def run(mode,seed,data,teacher,dev,dev_logits,test,test_logits,steps,out,save):
    _,s=models()
    opt=torch.optim.AdamW(s.parameters(),lr=LR,betas=(.9,.99),weight_decay=.01,foreach=True)
    plan=plans(mode)
    nact,npos,op=counts(mode)
    rng=torch.Generator().manual_seed(seed)
    # Separate stream for prompts vs draws, independent of evaluation frequency.
    ix=torch.randint(10000,(max(144,steps),BATCH),generator=rng)
    samples=torch.rand(max(144,steps),BATCH,L,generator=rng)
    elapsed=cpu=valid=0
    rows=[]
    if steps==DEFAULT_STEPS and mode!='full':
        steps=steps*3//2
    for step in range(steps+1):
        if step%EVERY==0 or step==steps:
            scores=evaluate(s,dev,dev_logits).mean(0).tolist()
            row=dict(mode=mode,seed=seed,step=step,positions=step*npos,generated=nact*step,
                     unmasked=valid,flop_proxy=op*step,train_sec=elapsed,process_sec=cpu)
            row.update(dict(zip(['kl','ce','acc','tail_ce','tail_kl'],scores)))
            rows.append(row)
            if step in (DEFAULT_STEPS, 144):
                np.save(out/f'{mode}_{seed}_step{step}.npy',evaluate(s,test,test_logits).numpy())
            if save and mode=='full' and step==48:
                np.savez_compressed(out/f'{mode}_{seed}_mid.npz',
                                    **{k:v.detach().numpy() for k,v in s.state_dict().items()})
        if step==steps:
            break
        p=data[ix[step],:P]
        start=time.perf_counter()
        pc=time.process_time()
        valid+=do_step(s,teacher,opt,p,samples[step],plan)
        cpu+=time.process_time()-pc
        elapsed+=time.perf_counter()-start
    def write_csv(path,values):
        with path.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)
    write_csv(out/f'{mode}_{seed}.csv',rows)
    summary=evaluate(s,test,test_logits)
    if save:
        np.savez_compressed(out/f'{mode}_{seed}_weights.npz',
                            **{k:v.detach().numpy() for k,v in s.state_dict().items()})
    print(mode,seed,'sec',round(elapsed,3),'test',summary.mean(0).tolist(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=DEFAULT_STEPS)
    ap.add_argument('--out',default='results/runs')
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    ap.add_argument('--modes',nargs='+',default=MODES)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    data,_=examples()
    teacher,student=models()
    dev=data[10000:10128]
    test=data[10128:10640]
    if args.smoke:
        dev=data[10640:10672]
        test=data[10672:10704]
    out=HERE/args.out
    out.mkdir(parents=True,exist_ok=True)
    dev_logits=targets(teacher,dev)
    test_logits=targets(teacher,test)
    # Identical short warmup outside the clock to initialize PyTorch dispatch/optimizer.
    opt=torch.optim.AdamW(student.parameters(),lr=LR,foreach=True)
    for mode in args.modes:
        do_step(student,teacher,opt,data[:BATCH,:P],torch.rand(BATCH,L,generator=torch.Generator().manual_seed(77)),plans(mode))
    for seed in args.seeds:
        for idx in np.random.default_rng(seed+18).permutation(len(args.modes)):
            run(args.modes[idx],seed,data,teacher,dev,dev_logits,test,test_logits,args.steps,out,not args.smoke and seed==SEEDS[0])
