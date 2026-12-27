"""Frozen gradient audit on held-out, fresh on-policy trajectories. CPU."""
import csv
import math
import numpy as np
import torch
from model import examples,models
from experiment import P,L,CUT,rollout,token_loss,BASE,counts


def get_grad(s,loss,retain=False):
    return torch.cat([x.flatten() for x in torch.autograd.grad(loss,tuple(s.parameters()),
                                                              retain_graph=retain)])


def one(t,s,seq):
    loss,_=token_loss(s,t,seq)
    prefix=get_grad(s,loss[:,:CUT].sum()/L,True)
    suffix=get_grad(s,loss[:,CUT:].sum()/L)
    return prefix,suffix


def audit(t,s,data,step):
    if step!=0:
        path=BASE/'runs'/('full_301_mid.npz' if step==48 else 'full_301_weights.npz')
        with np.load(path) as f:
            s.load_state_dict({key:torch.tensor(f[key]) for key in f.files})
    # Pull from the part of the story list unused in training or scoring.
    prompt=data[11000:11256,:P]
    samples=torch.rand(len(prompt),L,generator=torch.Generator().manual_seed(9126))
    seq=rollout(s,prompt,samples,len(prompt),L,L)
    p_sum=h_sum=None
    ss=np.zeros((len(prompt),3))
    for i,z in enumerate(seq):
        p,h=one(t,s,z[None,:])
        if i==0:
            p_sum=torch.zeros_like(p,dtype=torch.float64)
            h_sum=torch.zeros_like(h,dtype=torch.float64)
        p_sum+=p
        h_sum+=h
        ss[i]=[p.dot(p),p.dot(h),h.dot(h)]
    n=len(prompt)
    p_mean,h_mean=p_sum/n,h_sum/n
    pp,ph,hh=ss.mean(axis=0)-np.array([p_mean@p_mean,p_mean@h_mean,h_mean@h_mean])
    v=pp+2*ph+hh
    r=hh/v
    c=counts('quota')[2]/counts('full')[2]
    beta=(pp+ph)/pp
    # A hypothetical scalar control chosen using these same probe labels, for diagnosis only.
    r_opt=(hh-ph*ph/pp)/v
    smax=2*(1-c)
    q_star=min(1,math.sqrt((1-smax)*r/(smax*(1-r)))) if 0<r<smax else 1.
    # A swap check using actual backpropagation, including the short student computation.
    z=seq[:12]
    main=token_loss(s,t,z)[0]
    g=get_grad(s,main.sum()/L/len(z))
    def split(ids):
        a=token_loss(s,t,z[ids])[0]
        b=token_loss(s,t,z[~ids,:P+CUT])[0]
        return get_grad(s,(a[:,:CUT].sum()+2*a[:,CUT:].sum()+b.sum())/(L*len(z)))
    mask=torch.arange(len(z))%2==0
    err=(.5*(split(mask)+split(~mask))-g).norm()/g.norm()
    assert err<5e-5,err
    return dict(step=step,n=n,gradient_mean_norm=(p_mean+h_mean).norm().item(),var_trace=v,
                suffix_var_ratio=r,remaining_compute=smax,quota_cost_ratio=c,
                equal_mse_cost_ratio=c*(1+r),control_beta=beta,oracle_residual_ratio=r_opt,
                oracle_equal_mse_ratio_at_half=c*(1+r_opt),best_q_for_beta1=q_star,
                relative_check_error=float(err))


if __name__=='__main__':
    data,_=examples()
    t,s=models()
    rows=[]
    for j in (0,48,96):
        m=audit(t,s,data,j)
        rows.append(m)
        print(m,flush=True)
    with (BASE/'gradient_probe.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(m))
        w.writeheader()
        w.writerows(rows)
