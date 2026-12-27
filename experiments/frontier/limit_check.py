"""Independent numeric checks of complete, signed and nonnegative free-batch decompositions."""
import numpy as np
from utils import table,OUT,write_table,write_json,hash_of
from causal_data import Segments
from chain import UNIT,flops
ROOT=OUT/'causal'/'effects'/'real_marginal'
DEST=ROOT/'limit'
def verify():
    docs=table(DEST/'prices.csv')
    with np.load(DEST/'solutions.npz') as a:
        mats=list(zip(*(a[k] for k in ['labels','L','G','c','signed','positive','signed_f','positive_f','positive_witness'])))
    tags={(r['metric'],int(r['L'])):r for r in docs}
    assert len(tags)==len(docs) and len({(x[0],x[1]) for x in mats})==len(mats)
    with np.load(ROOT/'gram.npz') as f:
        lookup={(k,int(l)):g for k,X in zip(f['names'],f['second']-f['means']) for l,g in zip(f['L'],X)}
    for key,val in tags.items():
        if key[0].startswith('model_') or int(val['count'])>1:continue
        assert float(val['full'])==0. and abs(lookup[key]).max()<1.e-8
    counts={}
    for part in ('train','test'):
        d=Segments(part)
        counts[part]=np.bincount(d.L,d.targ)
    rx=[]
    for name,L,G,c,A,X,fs,fp,U in mats:
        data=tags[name,L]
        k=(L+63)//64
        assert k==int(data['plans']) and np.all(c[k:]==0.)
        ix=slice(None,k)
        t=np.minimum(np.arange(1,k+1)*64,L)
        assert np.array_equal(c[ix],flops(t)/UNIT)
        G,c,A,X,fs,fp,U=G[ix,ix],c[ix],A[ix,ix],X[ix,ix],fs[ix],fp[ix],U[ix,ix]
        if name.startswith('model_'):
            w=np.diff(np.r_[0,t])/L
            assert np.max(abs(G-np.outer(w,w)-np.diag(w*int(name[6:])/L)))<1.e-11
            part='train'
        else:
            assert np.array_equal(G,lookup[name,L][ix,ix])
            part='test'
        assert abs(counts[part][L]-float(data['mass']))<1.e-12
        base=np.sqrt(G.sum()*c[-1])
        assert abs(base-float(data['full']))<1.e-10
        # Eigenspace coordinate convention for the saved unit vectors in U.
        w,v=np.linalg.eigh(((G/G.sum())+(G/G.sum()).T)*.5)
        B=v*np.sqrt(np.where(w>1.e-12*w[-1],w,0.))
        unit=np.sqrt(c/c[-1])
        price=lambda T:unit@np.linalg.norm(T@B,axis=1)
        err=lambda a:float(np.max(abs(a)))
        feasibility=max(err(A.sum(0)-1.),err(X.sum(0)-1.),err(np.triu(A,1)),err(np.triu(X,1)),-X.min())
        signed_error=norm_violation=nonnegative_error=0.
        for j in range(k):
            z=B[:j+1]
            y=np.linalg.pinv(z,rcond=1.e-12)@fs[:j+1]
            signed_error=max(signed_error,err(z@y-fs[:j+1]))
            norm_violation=max(norm_violation,np.linalg.norm(y)-unit[j],np.linalg.norm(U[j])-1.)
            nonnegative_error=max(nonnegative_error,np.max(fp[:j+1]-z@U[j]*unit[j]))
        lo=max(fs.sum(),fp.sum())
        hi=min(1.,price(X),price(A) if A.min()>=0. else 1.)
        matches=max(abs(hi-float(data['positive'])/base),abs(lo-float(data['lower'])/base),
                        abs(price(A)-float(data['signed'])/base))
        # Estimate the effect of the chosen rank threshold on a fixed, feasible primal.
        raw=lambda T:unit@np.sqrt(np.maximum(0.,np.einsum('ij,jk,ik->i',T,G/G.sum(),T)))
        drift=max(abs(raw(A)-price(A)),abs(raw(X)-price(X)))
        r=dict(name=name,L=L,k=k,feasibility=feasibility,signed=signed_error,nonnegative=nonnegative_error,
            norm=norm_violation,matches=matches,drift=drift,gap=max(abs(hi-lo),abs(price(A)-fs.sum())),
            max_coef=np.max(abs(A)))
        assert max(feasibility,signed_error,nonnegative_error,norm_violation,matches)<1.e-6 and r['gap']<1.e-5,r
        rx.append(r)
    assert len(mats)==len(tags)-sum(int(r['count'])==1 and not r['metric'].startswith('model_') for r in docs)
    note=dict(rows=len(rx),worst={k:max(r[k] for r in rx) for k in list(rx[0])[3:]},
              input=hash_of(DEST/'solutions.npz'),program=hash_of(__file__))
    print(note,flush=True)
    write_table(DEST/'verify.csv',rx)
    write_json(DEST/'verified.json',note)
if __name__=='__main__':verify()
