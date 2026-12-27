"""Finite conditional gradient audit at a common point, outside all timers."""
import numpy as np
from design import ARMS,P,G,flop,BINS,gammas,Plan,config
from archive import path,meta
def calc(blocks,policies,L):
    # [group, sample, block, parameter]. Zero unused suffixes are bookkeeping only.
    B=blocks.astype('f8')
    n=B.shape[1]
    pref=B.cumsum(2)
    full=pref[:,:,-1]
    mu=full.mean((0,1));m=float(mu@mu)
    S=(full**2).sum(-1).mean(1)
    inner=np.einsum('gnjd,gnd->gnj',pref,full).mean(1)
    norms=(pref**2).sum(-1).mean(1)
    ls=inner/np.maximum(1.e-30,norms)
    R=np.maximum(0.,S[:,None]-ls*inner)
    U=flop(L)
    rec={}
    for name,law in policies.items():
        w,q,beta=[np.array(law[a]) for a in ('w','q','beta')]
        assert abs(P@w-1)<1.e-9
        residual=S[:,None]+beta**2*norms-2*beta*inner
        mean=np.zeros_like(mu)
        second=cost=direction=mass=0.
        for g,k in enumerate(G):
            z=P[g]*w[g]
            for j,prob in enumerate(q[g,:k]-np.r_[q[g,1:k],0.],1):
                if prob<=0:continue
                a=np.zeros(8)
                if name in ('flat','fixed'):a[:j]=k/j
                else:a=gammas(beta,q,g,j)/w[g]
                grad=np.einsum('j,njd->nd',a,B[g])
                mag=np.linalg.norm(grad,axis=1)
                mass+=z*prob
                mean+=z*prob*grad.mean(0)
                second+=z*prob*(mag**2).mean()
                cost+=z*prob*flop(j*(L//8))
                direction+=z*prob*np.mean(1.-(grad@mu)/np.maximum(mag*np.sqrt(m),1.e-30))
        assert abs(mass-1)<1.e-10
        variance=second-mean@mean
        bias2=(mean-mu)@(mean-mu)
        batch=law['batch']
        mse=variance/batch+bias2
        r=dict(bias_norm=np.sqrt(bias2),relative_bias=np.sqrt(bias2/m),variance=variance,
            mse_per_update=mse,directional_error=direction,cosine_of_mean=mean@mu/np.sqrt((mean@mean)*m),
            relative_work_mse=cost*batch*mse/((P@flop(G*(L//8)))*(P@S-m)),
            flops_per_draw=cost,residual=residual,normalized_residual=residual/S[:,None])
        if name not in ('fixed','flat'):
            extra=np.array([np.diff(1/q[g,:k])@residual[g,:k-1] for g,k in enumerate(G)])
            predicted=P@((S+extra)/w)-m
            r.update(formula=predicted,formula_error=abs(predicted-variance))
            assert np.isclose(predicted,variance,rtol=1.e-8,atol=1.e-12) and bias2<1.e-16*(1+m)
        rec[name]=r
    w,q=[np.array(policies['joint'][v]) for v in ('w','q')]
    return dict(methods=rec,S=S,mean_norm2=m,prefix_ls=ls,min_residual=R,normalized_min_residual=R/S[:,None],
       half_price=[flop(int(k)*(L//16))/flop(int(k)*(L//8)) for k in G],
       complete_cost=P@flop(G*(L//8)),joint_w=w,joint_q=q)
def run(job,lock):
    import model as m
    torch=m.torch
    _,domain,L,seed=job
    policies={}
    for arm in ARMS:
        cell=lock['pick'][domain][arm]
        key=('test',domain,L,arm,cell,seed)
        v=meta(path(key))
        policies[arm]={**v['rule'],'batch':config(arm,cell)[0]}
        if arm=='joint':
            with np.load(path(key),allow_pickle=False) as z:params=z['params']
    net=m.model(L,seed,'cuda')
    with torch.no_grad():
        k=0
        for par in net.parameters():
            par.copy_(torch.from_numpy(params[k:k+par.numel()]).view_as(par));k+=par.numel()
        assert k==len(params)
    inputs,meta_data=m.data(domain,L,'diagnostic')
    gradients=np.zeros((2,BINS['diagnostic'],8,k),dtype='f4')
    offsets=np.zeros((2,BINS['diagnostic'],8,m.VOCAB),dtype='f4')
    for g,bank in enumerate(inputs):
        t=int(G[g])*(L//8)
        for i,row in enumerate(bank):
            b=row[None].to(device='cuda',dtype=torch.long)
            ce,lp=m.loss(net,b)
            offsets[g,i]=m.proxy(lp,b[:,1:],int(G[g]),L//8)
            vals=ce.reshape(int(G[g]),L//8).sum(-1)/t
            for j,val in enumerate(vals):
                net.zero_grad(set_to_none=True)
                val.backward(retain_graph=j+1<len(vals))
                gradients[g,i,j]=m.grads(net).cpu().numpy()
    result=dict(job=job,weights='joint F100',data=meta_data,policies=policies,
       exact=calc(gradients,policies,L),proxy=calc(offsets,policies,L))
    return result,dict(gradients=gradients,offsets=offsets)
