"""Secondary analysis on saved gradients. No model import or fitting."""
from archive import path,meta
from design import DOMAINS,G,flop,PAIRED
import numpy as np
def boundaries(lengths):
    rows=[]
    for L in lengths:
        for dom in DOMAINS:
            for seed in PAIRED[:2]:
                f=path(('grad',dom,L,seed))
                d=meta(f)
                with np.load(f,allow_pickle=False) as z:
                    for kind,name in [('exact','gradients'),('proxy','offsets')]:
                        b=z[name].astype('f8')
                        x=d[kind]
                        for a,k in enumerate(G):
                            v=b[a,:,:k].sum(1)
                            H=b[a,:,:k//2].sum(1)
                            S=np.mean((v*v).sum(1));V=S-np.linalg.norm(v.mean(0))**2
                            gain=1.-flop(int(k*L//16))/flop(int(k*L//8))
                            beta_ls=np.sum(H*v)/np.sum(H**2)
                            beta_hist=d['policies']['joint']['beta'][a][k//2-1]
                            for family,beta in [('diagnostic_oracle',beta_ls),('history',beta_hist)]:
                                R=np.mean(((v-beta*H)**2).sum(1))
                                r=R/V
                                q=(np.clip(np.sqrt((1-gain)*r/(gain*(1-r))),.25,1) if r<1 else 1.)
                                fopt=(1.-gain+gain*q)*(1.+r*(1./q-1.))
                                assert (fopt<1.-1.e-10)==(r<gain) or abs(r-gain)<1.e-4
                                rows.append(dict(domain=dom,L=L,t=int(k*L//8),kind=kind,seed=seed,
                                 prediction=family,prefix=int(k*L//16),price_ratio=1.-gain,threshold=gain,
                                 S=S,V=V,beta=beta,R=R,R_over_V=r,possible=bool(r<gain),
                                 q_diagnostic=q,work_saving_if_optimized=1.-fopt))
    return rows
