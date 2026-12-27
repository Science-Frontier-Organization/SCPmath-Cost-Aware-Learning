"""Efficient decision risk on a finite pay-per-transition tree.
Inputs c and d already include full-law node reach probabilities. No package dependencies beyond NumPy.
"""
import numpy as np,itertools,math
from utils import write_json,write_table,hash_of,OUT
DEST=OUT/'quality'

def total(parent,a):
    z=np.asarray(a,float).copy()
    for i in range(len(z)-1,-1,-1):
        if parent[i]>=0:z[parent[i]]+=z[i]
    return z

def pool(parent,c,d):
    """Maximal-average rooted blocks, popping a boundary block with largest slope."""
    parent=np.asarray(parent,int);c=np.asarray(c,float);d=np.asarray(d,float)
    k=len(c)
    assert np.all(parent<np.arange(k)) and np.min(c)>0 and np.min(d)>=0 and d.sum()>0.
    kids=[[] for _ in c]
    for i,p in enumerate(parent):
        if p>=0:kids[p].append(i)
    nodes={};boundary={};rates={};cost={};gain={}
    for i in range(k-1,-1,-1):
        f=kids[i].copy();g=d[i];u=c[i];x=[i]
        while f:
            j=max(f,key=lambda a:rates[a])
            if rates[j]<=g/u:break
            g+=gain[j];u+=cost[j]
            f.remove(j);f+=boundary.pop(j)
            x+=nodes.pop(j)
        gain[i]=g;cost[i]=u;rates[i]=g/u
        nodes[i]=x;boundary[i]=f
    ratio=np.empty(k)
    for i,m in nodes.items():ratio[m]=rates[i]
    lead=np.sqrt(ratio)
    scale=c@lead
    t=lead/scale
    # Optimality certificate including zero-information trailing subtrees.
    q=total(parent,d-c*ratio)
    use=np.where(parent>=0)[0];root=np.where(parent<0)[0]
    assert np.max(ratio[use]-ratio[parent[use]],initial=0.)<1.e-9
    assert max(-q.min(),np.max(abs(q[root])))<1.e-8*(1.+d.sum())
    assert np.max(abs(q[use]*(ratio[use]-ratio[parent[use]])),initial=0.)<1.e-8*(1.+d.sum()*ratio.max())
    v=np.sum(np.divide(d,t,out=np.zeros_like(d),where=t>0))
    assert (d[t==0.]==0.).all() and abs(v-scale**2)<1.e-9*(1.+v) and abs(c@t-1.)<1.e-10
    return t,scale**2,ratio,q

def brute(parent,c,d):
    roots=np.where(parent<0)[0];edges=np.where(parent>=0)[0]
    k=len(c);best=math.inf
    for mask in range(2**len(edges)):
        grp=np.arange(k)
        for j,i in enumerate(edges):
            if mask>>j&1:grp[i]=grp[parent[i]]
        r=np.bincount(grp,d)[grp]/np.bincount(grp,c)[grp]
        if np.any(r[edges]>r[parent[edges]]+1.e-12):continue
        best=min(best,float((c@np.sqrt(r))**2))
    return best,2**len(edges)
def allocation_check(rng):
    records=[]
    for trial in range(380):
        k=int(rng.integers(2,11))
        parent=np.array([-1]+[int(rng.integers(-1,j)) for j in range(1,k)])
        roots=np.where(parent<0)[0]
        c=np.exp(rng.normal(size=k))
        d=np.exp(rng.normal(size=k))
        if trial%3==0:
            d[rng.random(k)<.35]=0.
            d[roots]=.4
        if trial%4==0:d=c*(np.arange(1,k+1) if trial%8 else 1.)
        t,cost,r,q=pool(parent,c,d)
        opt,n=brute(parent,c,d)
        c0=total(parent,c);d0=total(parent,d)
        owner=np.arange(k)
        for i,v in enumerate(parent):
            if v>=0:owner[i]=owner[v]
        ref=np.sum(np.sqrt(c0[roots]*d0[roots]))**2
        flip=np.min(d0/c0-d0[owner]/c0[owner])<-1.e-9
        err=abs(opt-cost)/max(1.,abs(opt))
        assert err<1.e-11
        assert flip==(cost<ref*(1.-1.e-11)),(trial,flip,cost,ref)
        records.append(dict(index=trial,nodes=k,roots=len(roots),partitions=n,optimal=opt,solution=cost,
                      complete=ref,reversal=bool(flip),relative_error=err,min_dual=q.min(),
                      proposal=' '.join(map(str,t)),parent=' '.join(map(str,parent)),
                      cost=' '.join(map(str,c)),variance=' '.join(map(str,d))))
    return records

def fisher_check(rng):
    # Binary trees of depth three. Leaf-dependent soft-label multinomial prediction:
    # the minimizer under target mixture law is the mean probability vector.
    # The evaluation is multinomial KL. Verify logit-coordinate Fisher chain rule.
    rows=[]
    for seed in range(160):
        num=int(rng.integers(1,5));K=int(rng.integers(2,7))
        base=rng.dirichlet(np.ones(num)*1.5)
        parent=np.concatenate([np.array([-1,0,0,1,1,2,2])+np.array([0]+[7*j]*6) for j in range(num)])
        leaves=rng.dirichlet(np.full(K,.8),size=(num,8))
        t=rng.uniform(.08,.92,7*num)
        costs=rng.uniform(.25,4.,7*num)
        def model(z):
            at=leaves.copy()
            for u,w in ((3,4),(1,2),(0,1)):
                v=z.reshape(num,7)[:,u:u+w,None]
                at=at[:,::2]*(1.-v)+at[:,1::2]*v
            return base@at[:,0]
        probs=model(t)
        # Last class is reference. The dual formulation uses logits relative to this class.
        def logits(z):
            p=model(z);return np.log(p[:-1]/p[-1])
        H=np.diag(probs[:-1])-np.outer(probs[:-1],probs[:-1])
        inv=np.linalg.inv(H)
        influence=(leaves[:,:,:-1]-probs[:-1])@inv
        means=np.zeros((num,15,K-1));means[:,7:]=influence
        tab=t.reshape(num,7)
        q=np.ones((num,15));q[:,0]=base
        for j in range(7):
            q[:,2*j+1]=q[:,j]*(1-tab[:,j]);q[:,2*j+2]=q[:,j]*tab[:,j]
        for j in range(6,-1,-1):
            means[:,j]=(1.-tab[:,j,None])*means[:,2*j+1]+tab[:,j,None]*means[:,2*j+2]
        p=q[:,:7].ravel()
        D=(means[:,2::2]-means[:,1::2]).reshape(7*num,-1)
        v=np.sum((D@H)*D,axis=1)*t*(1.-t)
        c=costs*p;d=v*p
        z,value,_,_=pool(parent,c,d)
        visits=p*z
        analytic=(D*p[:,None]).T
        J=np.stack([(logits(t+a)-logits(t-a))/2.e-6 for a in np.eye(len(t))*1.e-6],1)
        assert max(abs(J-analytic).ravel())<1.e-6
        FI=visits/(t*(1.-t))
        lower=np.trace(H@(J/FI)@J.T)
        err=abs(value-lower)/max(1.,value)
        assert err<1.e-6
        rows.append(dict(index=seed,groups=num,classes=K,derivative=np.max(abs(J-analytic)),
                     objective=value,direct=lower,relative_error=err))
    return rows
if __name__=='__main__':
    rng=np.random.default_rng(911231)
    a=allocation_check(rng);b=fisher_check(rng)
    doc=dict(seed=911231,trees=len(a),partitions=sum(r['partitions'] for r in a),
          allocation_error=max(r['relative_error'] for r in a),flips=sum(r['reversal'] for r in a),
          derivatives=max(r['derivative'] for r in b),information_error=max(r['relative_error'] for r in b),
          problems=len(b),source=hash_of(__file__))
    print(doc)
    write_table(DEST/'trees.csv',a);write_table(DEST/'fisher.csv',b);write_json(DEST/'verified.json',doc)
