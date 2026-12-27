"""Exploratory population menus on the probe set. Cross-fit policies on disjoint calibration stories."""
import numpy as np
from causal_data import SEQ,Segments,M
from chain import evaluate,solver
from online import Moments
from utils import write_table,write_json,weighted_corr
def energy(A):
    return np.diagonal(A.cumsum(1).cumsum(2),axis1=1,axis2=2)
def ratios(dot):
    m=dot.cumsum(1).cumsum(2)
    return m[:,-1,-1],np.diagonal(m,axis1=1,axis2=2),m[:,:,-1]
def residual(s,ff,gf,b):
    return np.maximum(0.,s[:,None]+b*b*ff-2*b*gf)
def grouped(K,wt,arr):
    v=arr.reshape(len(K),-1)
    p=np.bincount(K-1,wt,minlength=M)
    h=np.zeros((M,v.shape[1]))
    np.add.at(h,K-1,v*wt[:,None])
    return (h/p[:,None]).reshape((M,)+arr.shape[1:])
def analysis(z,d,st):
    K=d.K
    assert np.allclose(z['p'],d.targ) and np.all(K==z['K']) and np.all(z['L']==d.L)
    n=len(K)
    k=np.arange(1,M+1)
    done=(np.arange(M)[None,:]+1>=k[:,None])
    steps=k[None,:]
    p=d.P
    mass=d.targ
    mat,ct=[],[]
    lag=np.arange(1,M+1)[None,:]<k[:,None]
    dgrid=mass@z['cross'][3]@mass
    est=Moments()
    est.add_gram(K,mass*len(mass),z['dot'][3],dgrid)
    fitted={t:est.decide(p,t)[:3] for t in ('history','raw','residual','joint')}
    for cwork in ('padded','exact'):
        c=grouped(K,mass,d.increments(cwork=='padded'))
        for idx,label in enumerate(z['metrics']):
            G=z['dot'][idx]
            g=grouped(K,mass,G)
            S,ff,gf=ratios(g)
            m=mass@z['cross'][idx]@mass
            beta=np.where(done,1.,np.clip(gf/np.maximum(ff,1.e-20),0,3))
            raw=np.where(done,0.,residual(S,ff,gf,np.ones_like(ff)))
            best=np.where(done,0.,residual(S,ff,gf,beta))
            ones=np.ones(M)
            one=np.ones_like(c)
            base=(p@S-m)*(p@c.sum(1))
            wf,qf,_,ref=solver(p,S,raw,c,m,mode='full_only')
            def add(name,w=ones,q=one,b=one,bias=0.,obs=None,kind='feasible'):
                D=np.where(done,0.,residual(S,ff,gf,b))
                if obs is None:
                    unit,var,prod=evaluate(p,S,D,c,m,w,q)
                else:unit,var,prod=obs
                budget=4096.
                rounds=int(np.floor(budget/unit))
                mset=(var/rounds+bias)
                mat.append(dict(state=st,metric=label,cost=cwork,method=name,kind=kind,unit=unit,variance=var,
                        bias_sq=bias,kappa=prod,save_full=1-prod/base if not bias else None,
                        save_fullIS=1-prod/ref if not bias else None,
                        rounds=rounds,mse=mset,mse_ratio=mset/((p@S-m)/np.floor(budget/(p@c.sum(1))))))
            add('full')
            add('opt_full',wf,kind='oracle')
            for a in [.25,.5,.75,1.]:
                w=c.sum(1)**(-a)
                add(f'power{a}',w/(p@w))
            for a in [1,2,3]:
                q=np.minimum(1.,np.sqrt(a/k))[None,:]*one
                add(f'rr{a}',ones,q)
            for a in [.7,.85,.95]:
                q=one*a**(k[None,:]-1)
                add(f'geo{a}',ones,q)
            for idx0,h in enumerate([1,2,4],1):
                gram=z['fixed_gram'][idx]
                frac=d.L/np.minimum(d.L,64*h)
                sfix=mass@(G[:,:h,:h].sum((1,2))*frac**2)
                bs=gram[0,0]-2*gram[0,idx0]+gram[idx0,idx0]
                assert bs>=0
                cost0=p@c[:,:h].sum(1)
                for a in [0.,.5]:
                    cov=a*a*gram[0,0]+2*a*(1-a)*gram[0,idx0]+(1-a)**2*gram[idx0,idx0]
                    var=a*(p@S)+(1-a)*sfix-cov
                    bill=cost0*(1-a)+a*(p@c.sum(1))
                    add(f'fixed{h}' if a==0 else f'flat{h}',bias=bs*(1-a)**2,obs=(bill,var,bill*var))
                for q1 in [.4,.6,.8]:
                    q=np.where(steps<=h,1.,q1)*one
                    add(f'ipw{h}q{q1}',ones,q)
            for v,(w,q,t) in fitted.items():add('offset_'+v,w,q,t,kind='same_sample_proxy')
            for D,b,key in [(raw,one,'raw'),(best,beta,'fit')]:
                for mode in ('continue_only','joint'):
                    for floor in [.125,.25,.5]:
                        w,q,_,opt=solver(p,S,D,c,m,floor,mode)
                        add(f'{mode}_{key}_{floor}',w,q,b,kind='oracle')
                        assert opt<=(ref if mode=='joint' else base)+1.e-6
                        if mode=='joint' and floor==.25:
                            for j in range(M):
                                for h in range(j+1):
                                    ct.append(dict(state=st,cost=cwork,metric=label,policy=key,group=j+1,stage=h+1,
                                               mass=p[j],increment=c[j,h],S=S[j],residual=D[j,h],
                                               beta=b[j,h],w0=wf[j],w=w[j],q=q[j,h]))
    return mat,ct
def crossfit(z,d,st,design):
    # A fully honest split for proxy development, within the already explored probe set.
    # Evaluation of this table is exploratory. Slots with no train stories are handled by shrinkage.
    mass=d.targ
    K=d.K
    folds=np.random.default_rng(568).permutation(d.N)%4
    records=[]
    for fold in range(4):
        select=folds[d.owner]==fold
        u=mass*(~select)
        u/=u.sum()
        v=mass*select
        v/=v.sum()
        model=Moments()
        model.add_gram(K[~select],u[~select]*(~select).sum(),z['dot'][3,~select],u@z['cross'][3]@u)
        p=design.P
        ones=np.ones((M,M))
        # The target measure for the holdout may have different lengths. Re-normalize
        # the forecast proposal using holdout metadata only; no outcome information.
        fit={'full':(np.ones(M),ones,ones)}
        for kind in ('history','raw','joint','residual'):
            fit[kind]=model.decide(p,kind)[:3]
        for power in [.25,.5,.75,1.]:
            fit[f'length{power}']=(np.arange(1,M+1)**(-power),ones,ones)
        for idx,name in enumerate(z['metrics']):
            S,F,H=ratios(z['dot'][idx])
            m=v@z['cross'][idx]@v
            for padded in [True,False]:
                c=d.increments(padded)
                for mode,(w,q,b) in fit.items():
                    u0=w[K-1]
                    u0/=v@u0
                    rem=residual(S,F,H,b[K-1])
                    bill,var,val=evaluate(v,S,rem,c,m,u0,q[K-1])
                    base=(v@S-m)*(v@c.sum(1))
                    records.append(dict(state=st,metric=name,cost='padded' if padded else 'exact',method=mode,
                             fold=fold,unit=bill,variance=var,kappa=val,relative=val/base))
    return records
def main():
    d=Segments('probe')
    tr=Segments('train')
    allm=[];allc=[];test=[]
    for st in [0,4096]:
        with np.load(SEQ/'grad'/f'probe_{st}.npz') as z:z=dict(z)
        mat,ct=analysis(z,d,st)
        allm+=mat
        allc+=ct
        test+=crossfit(z,d,st,tr)
    for st in [0,4096]:
        for m in ('identity','diagonal','direction'):
            for padding in ('padded','exact'):
                sel=[a for a in test if a['state']==st and a['metric']==m and a['cost']==padding]
                print(st,m,padding,{t:round(1-np.mean([a['relative'] for a in sel if a['method']==t]),4)
                          for t in ['history','joint','raw','residual','length0.5','length1.0']})
    write_table(SEQ/'grad'/'menus.csv',allm)
    write_table(SEQ/'grad'/'policy.csv',allc)
    write_table(SEQ/'grad'/'crossfit.csv',test)
if __name__=='__main__':main()
