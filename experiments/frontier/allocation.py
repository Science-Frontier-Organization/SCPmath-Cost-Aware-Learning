"""Joint optimal iid group proposal and conditional continuation.
All samples keep their target mass. Inputs are second moments in a fixed PSD metric.
"""
import numpy as np

def criterion(p,m,S,a,c,d,w,q):
    work=p@(w*(a+c*q))
    variance=p@((S+(1/q-1)*d)/w)-m
    return work,variance,work*variance

def joint(p,m,S,a,c,d,floor=.125):
    # m=||target mean||^2. p=target stratum probabilities. S=conditional E||G||^2.
    # Proposal probabilities p*w; decide to audit at probability q after paying a.
    p,S,a,c,d=(np.asarray(x,dtype=float) for x in (p,S,a,c,d))
    assert 0<floor<=1 and (p>0).all() and abs(p.sum()-1)<1.e-7 and m>=0
    assert (S>0).all() and (d>=0).all() and (a>0).all() and (c>=0).all()
    assert (p@np.sqrt(S))**2 > m, 'zero-variance equality handled separately'
    def alloc(lam):
        u=m+lam*a
        z=lam*c
        # In the free range q²=d*u/((S-d)*z).
        q=np.ones(len(p))
        free=(z>0)&(d<S)
        q[free]=np.clip(np.sqrt(d[free]*u[free]/((S[free]-d[free])*z[free])),floor,1.)
        w=np.sqrt((S+(1/q-1)*d)/(u+z*q))
        return w,q
    lo,hi=0.,(p@S)/(p@a)
    while p@alloc(hi)[0]>1:hi*=2
    for _ in range(70):
        mid=(lo+hi)/2
        if p@alloc(mid)[0]>1:lo=mid
        else:hi=mid
    w,q=alloc(hi)
    work,var,eff=criterion(p,m,S,a,c,d,w,q)
    assert abs(p@w-1)<1e-8
    assert abs(var-hi*work)<1.e-7*max(1.,var)
    return w,q,hi,eff

def full(p,m,S,a,c):
    return joint(p,m,S,a,c,np.zeros_like(S),1.)

def test():
    from utils import write_json
    rg=np.random.default_rng(8792378)
    worst=0.
    positive=0
    records=[]
    for r in range(600):
        n=rg.integers(2,10)
        p=rg.dirichlet(np.ones(n))
        S=np.exp(rg.normal(size=n))
        d=rg.uniform(0,1.6,n)*S
        d[0]=0. if r%11==0 else d[0]
        a=np.exp(rg.normal(size=n))
        c=np.exp(rg.normal(size=n))
        if r%2==0:c[-1]=0
        m=(p@np.sqrt(S))**2*(0. if r%10==0 else rg.random()*.97)
        floor=rg.uniform(.01,.8)
        w0,_,price0,reference=full(p,m,S,a,c)
        w,q,price,opt=joint(p,m,S,a,c,d,floor)
        should=np.any(d<price0*c*w0**2-1.e-11)
        if reference-opt>1e-10:assert should
        if should:assert reference+1e-12>=opt
        if not should:assert np.allclose(reference,opt)
        positive+=int(should)
        # 512 feasible perturbations in each system including both probability boundaries.
        mult=np.exp(rg.normal(size=(512,n))*rg.uniform(.002,1))
        cand=w[None,:]*mult
        cand/=(cand@p)[:,None]
        aud=np.clip(q[None,:]+rg.normal(size=(512,n))*rg.uniform(.001,1),floor,1)
        val=(((S+(1/aud-1)*d)/cand)@p-m)*((cand*(a+aud*c))@p)
        err=(opt-val.min())/opt
        worst=max(worst,err)
        assert err<1e-9
        # Validate termwise domination plus Cauchy for a random feasible allocation.
        dstar=price*c*(q*w)**2
        alpha=(m+price*a)*w**2
        lhs=(S+(1/aud-1)*d)/cand
        rhs=alpha/cand+dstar/(aud*cand)
        assert (lhs+1.e-10>=rhs).all()
        records.append(float(1-opt/reference))
    out=dict(cases=600,points=600*512,predicted_possible=positive,worst_relative_violation=worst,
             maximum_gain=max(records),seed=8792378)
    print(out)
    write_json('allocation_checks.json',out)
if __name__=='__main__':test()
