"""Exact finite-batch gradient risk as one-dimensional moment integrals.
The design uses only lengths. All gradient second moments in this file serve scoring only.
"""
from token_calibration import Law,laplace
from token_bounds import Problem
from marginal_policy import ARMS,multiplier
from marginal_gram import OUT,ADAM
from utils import read_json,write_json,write_table,table,hash_of
import numpy as np,time,argparse,itertools,math
def features(law,v,n,widths):
    """Return n-scaled coefficients for the segment block mean contributions B + s C.
    v may be translated by a constant. The final observation coefficients are invariant.
    """
    p=law.p;r=law.r;g=law.group;lam=law.lam
    v=v+(1.-p@(r*v))/(p@r)
    a=1.-r*v
    assert abs(p@a)<1.e-10
    field=law.fields(v)
    L=widths.sum(1)
    end=np.cumsum(widths,axis=1)
    f=np.zeros_like(widths,dtype=float)
    for k in range(widths.shape[1]):
        live=widths[:,k]>0
        active=live[g]&(law.t>=end[g,k])
        i,j=np.unique(g[active],return_index=True)
        f[i,k]=field[active][j]
    inside=(end[g]<=law.t[:,None])&(widths[g]>0)
    assert np.all((inside*widths[g]).sum(1)==law.t)
    assert np.max(abs((inside*widths[g]*f[g]).sum(1)-law.t*v))<1.e-8
    C=inside*(L[g]/(lam+law.t))[:,None]
    B=inside*(L[g]/lam)[:,None]*(f[g]-v[:,None])+v[:,None]*C
    assert np.max(abs((B*widths[g]).sum(1)/L[g]-r*v))<1.e-10
    return a,B,C
def poly(p,k):
    x,y,z=p;d=np.ones_like(x) if k==0 else x**k
    f=np.zeros_like(y);g=np.zeros_like(z)
    if k>0:
        f=k*y*x**(k-1)
        g=k*z*x**(k-1)
    if k>1:g+=k*(k-1)*y*y*x**(k-2)
    return d,f,g
def solve(law,n,v,widths,gram,second,means,k=14,lowrank=True):
    """H_l = E[G G^T|l]; K stores inner products of all conditional mean block vectors.
    Works for several squared seminorms simultaneously, including singular ones.
    """
    assert n>=2
    a,B,C=features(law,v,n,widths)
    g=law.group;r=law.r;p=law.p
    active=widths>0
    dims=len(gram)
    assert gram.shape==(dims,int(active.sum()),int(active.sum())) and second.shape==means.shape
    times,w=laplace(n,r,k)
    length,code=np.unique(law.t,return_inverse=True)
    X=np.exp(-np.outer(np.r_[0.,times],length/(law.lam+length)))
    if lowrank:
        V,s,H=np.linalg.svd(X,full_matrices=False)
        mask=s>s[0]*3.e-15
        R=H[mask]
        U=V[:,mask]*s[mask]
        err=float(np.max(abs(U@R-X)))
        assert err<1.e-12
    else:
        R=np.eye(len(length))
        U=X.copy()
        err=0.
    exp=X[:,code]*p
    # Scalar derivatives are raw derivatives, not divided by factorial.
    phi0,phi1,phi2=(exp@np.column_stack((np.ones_like(p),a,a*a))).T
    t0,t1,t2=poly((phi0,phi1,phi2),n-1)
    h0,h1,h2=poly((phi0,phi1,phi2),n-2)
    J=exp[1:].T@(w*t0[1:])
    T=exp[1:].T@(w*t1[1:])
    avg=(p[:,None]*B+(a*J+T)[:,None]*C)
    goal=law.mu[:,None]*active
    test=np.add.reduceat(avg,law.start,axis=0)
    calibration=float(np.max(abs(test-goal)/law.mu[:,None]))
    assert calibration<1.e-6,calibration
    # For a given root group, aggregate arbitrary conditional means in a fixed global basis.
    def compact(co):
        out=np.add.reduceat((R[:,code]*p)[...,None]*co[None],law.start,1)
        return out[:,active]
    coefs=[B,C,B*a[:,None],C*a[:,None],C*(a*a)[:,None]]
    Q=np.stack([compact(x) for x in coefs])
    approx=U@Q[0]
    target=goal[active]
    assert np.max(abs(approx[0]-np.add.reduceat(p[:,None]*B,law.start,axis=0)[active]))<1.e-11
    # Working model uses zero means and the segment-specific block covariance.
    width=widths.astype(float)
    S=(np.einsum('gh,gj->ghj',width,width)+law.lam*width[:,:,None]*np.eye(widths.shape[1]))/width.sum(1)[:,None,None]**2
    data=np.concatenate([second,second-means,S[None]],axis=0)[:,g]
    def value(x,y):
        return np.einsum('gi,dgij,gj->gd',x,data,y,optimize=True)
    bb=value(B,B);bc=value(B,C);cc=value(C,C)
    # E ||sum B||^2 + 2 E [sum a (sum B . sum C) / R] + E [(sum a)^2 ||sum C||^2 / R^2]
    cross=np.column_stack([bc,bc*a[:,None],cc,cc*a[:,None],cc*a[:,None]**2])
    Mbc0,Mbc1,Mcc0,Mcc1,Mcc2=np.split(exp@cross,5,axis=1)
    one=(p@bb)+2.*w@(t0[:,None]*Mbc1+t1[:,None]*Mbc0)[1:]
    one+=(w*times)@(t0[:,None]*Mcc2+2*t1[:,None]*Mcc1+t2[:,None]*Mcc0)[1:]
    intra=one[dims:2*dims]
    work=one[-1]
    # Off-diagonal products. Use compressed basis, with a direct uncompressed check on small examples.
    two=[]
    flat=Q.reshape(-1,len(target))
    for index,K in enumerate(gram):
        matrix=(flat@K@flat.T).reshape(5,len(R),5,len(R))
        def prod(i,j):return np.sum((U@matrix[i,:,j,:])*U,1)
        b0=prod(0,0)[0]
        bc0=prod(0,1)
        bc1=prod(2,1)+prod(0,3)
        cc0=prod(1,1)
        cc1=2*prod(1,3)
        cc2=2*(prod(3,3)+prod(1,4))
        cross=b0+2.*w@(h0*bc1+h1*bc0)[1:]+(w*times)@(h0*cc2+2*h1*cc1+h2*cc0)[1:]
        two.append((n-1)*cross-n*(target@K@target))
    total=one[:dims]+np.array(two)
    assert intra.min()>-1.e-7 and (total-intra).min()>-1.e-7
    return total,intra,work,calibration,err,len(R)
def tiny():
    # Enumerate both the endpoint choices and segment realizations; no grouping formula used to score.
    seed=923432
    rng=np.random.default_rng(seed)
    worst=0.;balance=0.;number=0;cases=0
    for step in range(10):
        L=np.array([2,3]);mu=rng.dirichlet([3,4])
        width=(np.arange(3)<L[:,None]).astype(int)
        p=rng.dirichlet(np.full(5,2.))
        lam=float(rng.uniform(.6,20.))
        law=Law(p,np.array([1,2,1,2,3]),np.array([0,1,0,0,1],bool),mu,lam)
        # Two equally likely segment types within each root.
        Y=rng.normal(size=(2,2,3,5))*width[:,None,:,None]/L[:,None,None,None]
        avg=Y.mean(1)
        H=np.einsum('agip,agjp->aij',Y,Y)/2
        D=np.einsum('aip,ajp->aij',avg,avg)
        vec=avg[width>0]
        K=vec@vec.T
        target=mu@avg.sum(1)
        for n in (2,3,4):
            v,work,*_=law.solve(n,np.inf)
            ids=np.array(list(itertools.product(range(5),repeat=n)))
            q=np.prod(p[ids],axis=1)
            number+=len(ids)*2**n
            slopes,_,_=law.weights(v,ids,n,np.inf)
            conditional=0.;risk=0.;test=0.
            for labels in itertools.product(range(2),repeat=n):
                # Y is already divided by complete segment length. law.weights acts
                # on unnormalized position gradients, so restore the factor here.
                per=Y[law.group[ids],np.array(labels)[None,:]]*L[law.group[ids]][:,:,None,None]
                y=np.einsum('bij,bijh->bh',slopes,per)/n
                conditional+=y/2**n
                risk+=n*(q@((y-target)**2).sum(1))/2**n
                test+=q@y/2**n
            within=risk-n*q@((conditional-target)**2).sum(1)
            for opt in [False,True]:
                got=solve(law,n,v,width,K[None],H[None],D[None],18,opt)
                worst=max(worst,abs(float(got[0][0])-risk),abs(float(got[1][0])-within),abs(float(got[2])-work))
                balance=max(balance,np.max(abs(test-target)),got[3])
                cases+=1
    print(cases,number,worst,balance)
    assert worst<1.e-8 and balance<1.e-9
    write_json(OUT/'test.json',dict(seed=seed,cases=cases,ordered=number,err=worst,calibration=balance))
def benchmark():
    inv=read_json(OUT/'source.json')
    assert hash_of(OUT/'gram.npz')==inv['gram']
    with np.load(OUT/'gram.npz') as data:
        widths,gram,second,means,L,mu,names=[data[s] for s in ('widths','gram','second','means','L','mu','names')]
    original=table(ADAM/'marginal'/'estimates.csv')
    matches={(r['family'],int(r['method']),int(r['n'])):r for r in original if r['family'] in ARMS}
    results=[];logs=[];start=time.perf_counter()
    for key in ARMS:
        for lam in (512,1024):
            pr=Problem(L,mu,lam,'full' if key=='marginal_full' else 'stop')
            for n in (range(2,33) if key=='marginal_full' else [2,3,4,5,6,7,8,10,12,16,24,32]):
                now=time.perf_counter()
                rho=multiplier(key,n,lam)*(1.+lam/512)/(n-1)
                z=pr.optimal_relaxation(rho)[0]
                law,fee=pr.rule(z)
                v,work,solerr,*_=law.solve(n,np.inf)
                stats=solve(law,n,v,widths,gram,second,means,16)
                total,intra,est,balance,svderr,rank=stats
                difference=abs(est-work)
                assert difference<1.e-7
                if n in (2,4,8,16,32):
                    second_run=solve(law,n,v,widths,gram,second,means,25)
                    difference=max(difference,np.max(abs(total-second_run[0])),np.max(abs(intra-second_run[1])))
                    assert difference<1.e-7
                old=matches.get((key,lam,n))
                if old is not None:assert abs(n*fee-float(old['expected']))<1.e-8
                for j,m in enumerate(names):
                    row=dict(family=key,lam=lam,n=n,metric=m,price=fee*n,mse=total[j]/n,within=intra[j]/n,
                      between=(total[j]-intra[j])/n,product=total[j]*fee,model=work*fee,sim=None,sim_se=None,sim_z=None)
                    if j==0 and old is not None:
                        sim,se=float(old['grad']),float(old['grad_se'])
                        row.update(sim=sim,sim_se=se,sim_z=(sim-row['mse'])/se)
                    results.append(row)
                logs.append(dict(family=key,lam=lam,n=n,states=len(law.p),rank=rank,solve=solerr,calibration=balance,
                                 svd=svderr,difference=difference,sec=time.perf_counter()-now))
                print(key,lam,n,np.round(total*fee,4),round(time.perf_counter()-start,1),flush=True)
    print('comparisons',len(results),max(abs(r['sim_z']) for r in results if r['sim_z'] is not None))
    write_table(OUT/'prices.csv',results)
    write_table(OUT/'accuracy.csv',logs)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['tiny','benchmark'])
    globals()[p.parse_args().stage]()
