"""Exploratory finite-directory sufficient statistics. Output is used exclusively to score policies."""
from engine import model,torch,F,COUNT,RUN,serialize,load_state
from causal_data import Segments,M,SEQ,W
from causal_grad import flatten
from pathlib import Path
import numpy as np,time
DIR=SEQ/'catalog'
def grouping(d,scheme):
    w=d.targ*d.N
    if scheme=='K': tag=d.K
    if scheme=='mass': tag=2*d.K+(w>=.999999)
    if scheme=='fine':
        # Known segment length and fraction of story. Never inspect outcomes for grouping.
        tag=10*d.K+2*np.digitize(w,[.25,.5,.75,.999999])+((d.L-1)%64>=32)
    return np.unique(tag,return_inverse=True)[1]
SCHEMES=('K','mass','fine')
def measure(d,st):
    out=DIR/f'scatter_{st}.npz'
    if out.exists():return
    _,net=model.models()
    if st:load_state(net,RUN/'snapshots'/f'full-04-800-{st}.npz')
    net.eval()
    with np.load(SEQ/'grad'/f'extra_{st}.npz') as f:z=dict(f)
    axis,scale=map(torch.from_numpy,[z['axis'],z['scale']])
    h=[grouping(d,scheme) for scheme in SCHEMES]
    assert np.allclose(z['p'],d.targ)
    total=[np.zeros((4,np.max(v)+1,M,M)) for v in h]
    sums=[np.zeros_like(x) for x in total]
    start=time.perf_counter()
    # Accumulate centered matrices by combining fine groups, processing one K at a time.
    err=0.
    for k in range(1,9):
        sub=np.flatnonzero(d.K==k)
        agg=[{int(j):[torch.zeros((k,COUNT),dtype=torch.float64),torch.zeros((k,512),dtype=torch.float64)]
             for j in np.unique(v[sub])} for v in h]
        for i in sub:
            t=int(d.L[i])
            x=net(d.x[i:i+1,:t])[0]
            y=d.y[i,:t]
            loss=F.cross_entropy(x,y,reduction='none')/t
            s=F.pad(loss,(0,k*W-t)).reshape(k,W).sum(1)
            g=torch.stack([flatten(s[j],net,j+1<k) for j in range(k)]).double()
            b=x.detach().softmax(-1)
            b[torch.arange(t),y]-=1
            f=F.pad(b,(0,0,0,k*W-t)).reshape(k,W,512).sum(1).double()/t
            err=max(err,np.max(abs((g@g.T).numpy()-z['dot'][0,i,:k,:k])))
            rho=d.targ[i]*d.N
            for a,v in enumerate(h):
                idx=v[i]
                agg[a][idx][0]+=g*rho
                agg[a][idx][1]+=f*rho
                total[a][:,idx]+=rho**2*z['dot'][:,i]
        for a,v in enumerate(h):
            for j,(g,f) in agg[a].items():
                for m,tensor in enumerate((g,g*scale,(g@axis).view(-1,1),f)):
                    sums[a][m,j,:k,:k]=(tensor@tensor.T).numpy()
        print('K',st,k,len(sub),time.perf_counter()-start,'err',err,flush=True)
    assert err<1.e-5
    data={}
    for scheme,v,t,u in zip(SCHEMES,h,total,sums):
        count=np.bincount(v)
        for j in range(len(count)):
            ids=np.flatnonzero(v==j)
            rho=d.targ[ids]*d.N
            exact=rho@z['cross'][:,ids][:,:,ids]@rho
            assert np.allclose(exact,u[:,j].sum((1,2)),rtol=1.e-5,atol=1.e-9)
        centered=t-u/count[None,:,None,None]
        centered[:,count==1]=0.
        assert np.min(np.linalg.eigvalsh(centered))>=-2.e-9
        data[scheme+'_centered']=centered
        data[scheme+'_sumgram']=u
        data[scheme+'_total']=t
        data[scheme+'_group']=v
    serialize(out,metrics=z['metrics'],L=d.L,p=d.targ,K=d.K,sec=time.perf_counter()-start,error=err,**data)
def main():
    DIR.mkdir(exist_ok=True)
    d=Segments('extra').attach()
    for st in [0,4096]:measure(d,st)
if __name__=='__main__':main()
