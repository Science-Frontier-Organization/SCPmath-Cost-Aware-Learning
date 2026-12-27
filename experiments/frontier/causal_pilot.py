"""Paid forward-only pilots on the training set; never needs a test outcome."""
import time
from engine import torch,F,model,load_state,RUN,serialize
from causal_data import Segments,SEQ,W,M
from chain import UNIT
from online import Moments
from causal_policy import costs
from utils import hash_of,write_json
import numpy as np

SEEDS=tuple(range(2901,2925))
STATES=(0,4096)
CASES=tuple((k,a) for k in ('history','raw','residual','joint') for a in (.6,1.))
N=128
def tag(kind,a):return kind+('_60' if a<1 else '_100')

@torch.inference_mode()
def pilot(net,tr,seed):
    t0=time.perf_counter()
    u=np.random.default_rng(seed)
    ix=u.choice(tr.n,N,p=tr.targ)
    model_secs=0.
    gradients=np.zeros((len(ix),M,512),dtype=np.float32)
    for row,i in enumerate(ix):
        L=tr.L[i]
        s=time.perf_counter()
        y=net(tr.x[i:i+1,:L])[0]
        model_secs+=time.perf_counter()-s
        p=y.softmax(-1)
        p[torch.arange(L),tr.y[i,:L]]-=1
        z=F.pad(p,(0,0,0,int(-L%W))).reshape(-1,W,512).sum(1)/int(L)
        gradients[row,:len(z)]=z.numpy()
    m=Moments()
    m.add(tr.K[ix],np.ones(N),gradients.astype(float))
    cp=costs(tr)
    sec=time.perf_counter()-t0
    fits=[]
    for k,a in CASES:
        t0=time.perf_counter()
        w,q,b,S,D,E=m.decide(tr.P,k,a,costs=cp)
        fits.append((w,q,b,S,D,E,time.perf_counter()-t0))
    packed=np.r_[tr.actual[ix].sum()/UNIT/3,model_secs,sec]
    return ix,gradients,packed,*[np.asarray(a) for a in zip(*fits)]
def main():
    tr=Segments('train').attach()
    paths=[]
    for st in STATES:
        file=SEQ/'grad'/f'pilotfit_{st}.npz'
        paths.append(file)
        if file.exists():continue
        _,net=model.models()
        if st:load_state(net,RUN/'snapshots'/f'full-04-800-{st}.npz')
        net.eval()
        results=[]
        for seed in SEEDS:
            obs=pilot(net,tr,seed)
            results.append(obs)
            print('pilot',st,seed,np.round(obs[2],3),flush=True)
        items=['ids','proxy','bills','w','q','beta','S','d','m','fit_sec']
        data={k:np.stack(a) for k,a in zip(items,zip(*results))}
        serialize(file,**data,seeds=SEEDS,cases=[tag(*z) for z in CASES])
    write_json(SEQ/'grad'/'pilot_lock.json',dict(seeds=SEEDS,n=N,cases=CASES,
           files={f.name:hash_of(f) for f in paths},record='No gradients on extra used for fitting or picking a policy'))
if __name__=='__main__':main()
