"""Check the cost-variance criterion at seven block boundaries for fixed random quotas."""
import csv
import numpy as np
import torch
from model import examples,models
from experiment import P,L,token_loss,rollout,BASE,counts
from probe import get_grad


def work(j):
    t=P-1+j
    def f(d):
        return 2*t*(d*(64*192+3*64*172)+64*512)+2*d*64*t*(t+1)
    return 4*f(3)+f(5)-2*(P-1)*64*512


def scan(t,s,data,step):
    if step:
        source=BASE/'runs'/('full_301_mid.npz' if step==48 else 'full_301_weights.npz')
        with np.load(source) as f:
            s.load_state_dict({key:torch.tensor(f[key]) for key in f.files})
    x=data[11000:11256,:P]
    u=torch.rand(len(x),L,generator=torch.Generator().manual_seed(9126))
    seq=rollout(s,x,u,len(x),L,L)
    # Row 0 is the full gradient. Other rows are sums of remaining gradients.
    cuts=list(range(0,L,8))
    width=sum(p.numel() for p in s.parameters())
    acc=torch.zeros((len(cuts),width),dtype=torch.float64)
    ss=torch.zeros(len(cuts),dtype=torch.float64)
    for z in seq:
        token=token_loss(s,t,z[None,:])[0]
        for i,k in enumerate(cuts):
            g=get_grad(s,token[:,k:].sum()/L,i!=len(cuts)-1).double()
            acc[i]+=g
            ss[i]+=g.dot(g)
    v=(ss/len(seq)-(acc/len(seq)).square().sum(1)).numpy()
    r=v/v[0]
    result=[]
    for i,k in enumerate(cuts[1:],1):
        frac=1-work(k)/work(L)
        q=min(1,np.sqrt((1-frac)*r[i]/((1-r[i])*frac))) if 0<r[i]<frac else 1.
        ratio=(1-frac+frac*q)*(1+r[i]*(1/q-1))
        result.append(dict(step=step,cut=k,n=len(seq),suffix_variance_share=r[i],
                           remaining_compute=frac,optimal_continuation=q,
                           best_two_stage_saving=1-ratio,half_cost_ratio=(1-.5*frac)*(1+r[i])))
    return result


if __name__=='__main__':
    assert work(64)*24==counts('full')[2]
    data,_=examples()
    t,s=models()
    rows=[]
    for j in [0,48,96]:
        chunk=scan(t,s,data,j)
        print('Frozen',j,[(r['cut'],round(r['best_two_stage_saving'],5)) for r in chunk],flush=True)
        rows.extend(chunk)
    with (BASE/'thresholds.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
