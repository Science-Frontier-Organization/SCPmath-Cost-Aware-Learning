"""Asymptotic price-risk limit of IID plans with exact calibration and finite plan support.
A primal / dual check is completed for each nonnegative solution. No ML library required.
"""
import numpy as np
from utils import pava,write_json,write_table,hash_of,OUT,table
from chain import UNIT,flops
from causal_data import Segments
import argparse,time,math
from functools import lru_cache
HOME=OUT/'causal'/'effects'/'real_marginal'
DEST=HOME/'limit'

def price(X,G,c):
    return np.sum(np.sqrt(np.maximum(0.,np.sum(X*(X@G),axis=1))*c))
def support(v,G,c,positive):
    # For k<=8, evaluate a dual cone norm by enumerating active faces.
    # This routine is only used for small PD checks. The solver provides its own lower certificates.
    out=[]
    for t,cost in enumerate(c,1):
        best=0.
        for mask in (range(1,2**t) if positive else [2**t-1]):
            ix=np.flatnonzero(mask & (1<<np.arange(t)))
            s=np.linalg.solve(G[ix[:,None],ix],v[ix])
            if positive and s.min()<-1.e-9:continue
            best=max(best,s@v[ix])
        out.append(np.sqrt(best/cost))
    return np.array(out)

def signed(B,c):
    """B B^T is the PSD covariance. The rows of B are observation vectors.
    Return a decomposition, dual and sensitivity scores even for rank deficiency.
    """
    k=len(c);h=B.sum(0)
    H=np.zeros((k,len(h)))
    prev=np.zeros_like(h)
    for j in range(k):
        mat=B[:j+1].T
        proj=mat@np.linalg.lstsq(mat,h,rcond=5.e-13)[0] if j<k-1 else h
        H[j]=proj-prev
        prev=proj
    d=np.square(H).sum(1);dc=np.diff(np.r_[0,c])
    assert abs(d.sum()-h@h)<2.e-7*max(1.,h@h)
    d[d<1.e-24*max(1.,d.max())]=0.
    rates=np.zeros(k)
    for a,b,x,y in pava(d,dc):rates[a:b]=np.sqrt(x/y)
    F=H/np.where(rates>0,rates,1.)[:,None]
    residual=np.cumsum(F,axis=0)
    drop=rates-np.r_[rates[1:],0.]
    X=np.zeros((k,k))
    for j in range(k-1):
        if drop[j]>0.:
            X[j,:j+1]=np.linalg.lstsq(B[:j+1].T,drop[j]*residual[j],rcond=5.e-13)[0]
    # Supplement zero-variance components for singular covariance.
    X[-1]=1.-X.sum(0)
    vals=B@residual[-1]
    other=B@residual.T
    # At prefix t the dual vector has a representation of norm <= sqrt(c_t).
    violation=max(max(abs(other[:j+1,j]-vals[:j+1])) for j in range(k))
    norm=max(np.linalg.norm(residual,axis=1)/np.sqrt(c))
    true=np.linalg.norm(X@B,axis=1)@np.sqrt(c)
    exact=rates@dc
    assert norm<1.+1.e-6 and violation<1.e-6 and abs(true-exact)<1.e-6 and abs(exact-vals.sum())<1.e-6,(norm,violation,true,exact,vals)
    return dict(X=X,primal=true,dual=vals.sum(),f=vals,innovation=d,rate=rates,
          violation=violation,norm=norm,local=np.sqrt(np.cumsum(d)/c)/max(1.e-16,np.linalg.norm(h)))

@lru_cache(None)
def geometry(k):
    i,j=np.tril_indices(k)
    num=len(i)
    # Each earlier plan can borrow from the terminal plan in the same column.
    v=np.zeros((num,num-k))
    if num>k:
        v[np.arange(num-k),np.arange(num-k)]=1.
        v[num-k+j[:num-k],np.arange(num-k)]=-1.
    first=1./(k-j)
    return i,j,num,v,first

def positive(B,c,goal=2.e-8,trace=False):
    """Barrier solution in the cone with an independently feasible dual at every iterate.
    All columns sum to one. Input costs normalized to a terminal price of one.
    """
    k=len(c);G=B@B.T
    i,j,num,V,x0=geometry(k)
    X=np.zeros((k,k));X[i,j]=x0
    x=x0.copy()
    # c_t times G_t. Block diagonal in exposed variables.
    A=np.where(i[:,None]==i,G[j[:,None],j]*c[i,None],0.)
    def val(u,tau,deriv):
        X[i,j]=u
        a=np.sqrt(c[:,None])*(X@B)
        d=np.square(a).sum(1)
        z=np.sqrt(tau*tau+d)
        y=tau+z
        obj=y.sum()-tau*(np.log(y).sum()+np.log(u).sum())
        if not deriv:return obj
        # Form the unit certificate before multiplying by B.T. Multiplying by
        # the Gram first loses relative accuracy on near-null rank-one directions.
        w=np.sqrt(c[:,None])*((a/y[:,None])@B.T)
        r=w[i,j]
        # Every row of w/y supplies a dual upper envelope on that prefix.
        f=np.min(np.where(np.arange(k)[:,None]>=np.arange(k),w,np.inf),axis=0)
        top=np.sqrt(d).sum()
        bottom=f.sum()
        gap=top-bottom
        assert gap>=-1.e-9,(gap,tau,steps)
        grad=V.T@(r-tau/u)
        hess=A/y[i,None]-np.where(i[:,None]==i,r[:,None]*r/z[i,None],0.)
        hess.flat[::num+1]+=tau/u**2
        return obj,grad,V.T@hess@V,top,bottom,f,y
    if k==1:
        q=float(np.linalg.norm(B))
        return dict(X=X,primal=q,dual=q,f=np.array([q]),steps=0,y=np.array([q]))
    tau=.04
    best=math.inf;lower=-math.inf
    steps=0
    for a in range(21):
        for b in range(60):
            steps+=1
            obj,g,H,u,l,f,y=val(x,tau,True)
            if l>lower:lower=l;potential=f.copy();raw=X.copy();ys=y.copy()
            if u<best:best=u;z=X.copy()
            if best-lower<goal:break
            try:dx=np.linalg.solve(H,-g)
            except np.linalg.LinAlgError:
                dx=np.linalg.lstsq(H,-g,rcond=1.e-14)[0]
            p=V@dx
            delta=g@dx
            if delta>=-max(1.e-23,1.e-7*tau*tau):break
            alpha=min(1.,.97/np.max(-p/x)) if np.any(p<0) else 1.
            while alpha>1.e-18 and val(x+alpha*p,tau,False)>obj+.035*alpha*delta+2.e-16:
                alpha*=.5
            if alpha<1.e-18:break
            x=x+alpha*p
            if np.any(x<=0.):raise ValueError('lost positivity')
        if trace:print(a,b,tau,best,lower,best-lower)
        if best-lower<goal:break
        tau*=.17
    assert np.max(abs(z.sum(0)-1.))<2.e-10 and z.min()>=0.
    cert=np.sqrt(c[:,None])*(raw@B)/ys[:,None]
    assert np.linalg.norm(cert,axis=1).max()<1.+1.e-8
    for t in range(1,k+1):
        assert np.min(np.sqrt(c[t-1])*(B[:t]@cert[t-1])-potential[:t])>=-1.e-6
    return dict(X=z,primal=best,dual=lower,f=potential,steps=steps,y=ys,dual_witness=cert)

def cov_factor(G):
    w,v=np.linalg.eigh((G+G.T)/2)
    top=max(w[-1],1.e-30)
    assert min(w)>-1.e-9*top
    w=np.where(w>1.e-12*top,w,0.)
    return v*np.sqrt(w)
def row(G,c,goal=2.e-8):
    size=G.sum()
    assert size>0. and (np.diff(c)>0.).all()
    scale=np.sqrt(c[-1]*size)
    B=cov_factor(G/size)
    c=c/c[-1]
    p=signed(B,c)
    a=positive(B,c,goal)
    assert a['primal']>p['dual']-5.e-7 and a['dual']<1.+1.e-6
    low=max(0.,a['dual'],p['dual'])
    hi=min(1.,a['primal'])
    if p['X'].min()>=0.:hi=min(hi,p['primal'])
    return dict(full=scale,signed=p['primal']*scale,positive=hi*scale,lower=low*scale,
        gap=hi-low,signed_gap=abs(p['primal']-p['dual']),
        min_coefficient=p['X'].min(),check=p['violation'],steps=a['steps'],
        direction_max=max(p['local'][:-1],default=0.)),p,a

def example(lam,length,step):
    t=np.arange(0,length,step)
    u=np.r_[t[1:],length]
    w=(u-t)/length
    return np.outer(w,w)+np.diag(w*lam/length),flops(u)/UNIT

def test():
    rng=np.random.default_rng(911223)
    records=[]
    for t in range(82):
        k=int(rng.integers(1,9))
        q=rng.normal(size=(k,k+2))
        G=q@q.T+np.eye(k)*.1
        c=rng.uniform(.3,2.,k).cumsum()
        if t==0:G=np.array([[1.,-2.],[-2.,4.1]]);c=np.array([1.,2.]);k=2
        if t==1:G=np.eye(4);c=np.arange(1,5,dtype=float);k=4
        r,p,a=row(G,c)
        for cls,ans in [(True,a),(False,p)]:
            X=ans['X']
            assert np.max(abs(X.sum(0)-1.))<1.e-9 and np.max(abs(np.triu(X,1)))<1.e-10
            assert abs(price(X,G,c)-ans['primal']*r['full'])<1.e-7
            dual=max(support(ans['f'],G/G.sum(),c/c[-1],cls))
            assert dual<1.+1.e-7
            if cls:
                assert X.min()>=0.
                f=(G@np.ones(k))/G.sum()
                crit=max(support(f,G/G.sum(),c/c[-1],True)[:-1],default=0.)
                if crit<1.:assert abs(r['positive']/r['full']-1.)<1.e-6
                if r['positive']/r['full']<1.-1.e-6:assert crit>1.
                if t==0:
                    print('signed-only inversion',r,'crit+',crit)
                    assert r['signed']<r['positive']-.01 and crit==0.
        records.append(dict(test=t,k=k,**r))
    print('random cases',len(records),'worst gap',max(r['gap'] for r in records))
    for lam in (64,512,1024):
        for length in (8,128,255,512):
            G,c=example(lam,length,64)
            r,p,a=row(G,c)
            k=len(c)
            T=np.minimum(length,64*np.arange(1,k+1))
            t=np.r_[0,T[:-1]]
            delta=lam*(1.+lam/length)**2*(T-t)/((lam+t)*(lam+T))
            q=np.sqrt(delta*np.diff(np.r_[0,c])).sum()
            assert abs(r['signed']-q)<1.e-9
            records.append(dict(test=len(records),k=k,**r))
    for k in range(2,9):
        for d in range(1,k):
            B=rng.normal(size=(k,d))
            c=np.arange(1.,k+1)
            r,p,a=row(B@B.T,c)
            records.append(dict(test=len(records),k=k,**r))
    print('all cases',len(records),'worst gap',max(r['gap'] for r in records),'worst steps',max(r['steps'] for r in records))
    assert max(r['gap'] for r in records)<1.e-5
    if not (DEST/'checks.csv').exists():write_table(DEST/'checks.csv',records)
    else:write_table(DEST/'checks_retest.csv',records)

def catalog():
    lengths,counts=np.unique(Segments('test').L,return_counts=True)
    with np.load(HOME/'gram.npz') as z:
        assert np.array_equal(lengths,z['L'])
        mu=z['mu'];G=z['second']-z['means'];w=z['widths'];names=z['names']
    assert np.max(abs(G[:,counts==1]))<1.e-8
    for j,name in enumerate(names):
        yield str(name),[(int(l),int(n),p,g[:k,:k],flops(np.minimum(l,np.arange(1,k+1)*64))/UNIT) for
            l,n,p,g,k in zip(lengths,counts,mu,G[j],(w>0).sum(1))],0
    d=Segments('train')
    p=np.bincount(d.L,d.targ)
    for lam in (64,128,256,512,1024,2048,4096):
        yield 'model_'+str(lam),[(int(l),int((d.L==l).sum()),p[l],*example(lam,int(l),64)) for l in np.flatnonzero(p)],lam

def run():
    log=[];summary=[];arrays=[]
    start=time.perf_counter()
    for name,data,lam in catalog():
        rows=[]
        for l,n,p,G,c in data:
            if not lam and n==1:
                rows.append(dict(metric=name,L=l,count=n,mass=p,plans=len(c),full=0.,signed=0.,positive=0.,
                      lower=0.,gap=0.,signed_gap=0.,min_coefficient=0.,check=0.,steps=0,direction_max=0.))
                continue
            r,t,z=row(G,c)
            rows.append(dict(metric=name,L=l,count=n,mass=p,plans=len(c),**r))
            k=len(c)
            pad=lambda x:np.pad(x,[(0,8-k)]*2)
            pad1=lambda x:np.pad(x,(0,8-k))
            arrays.append((name,l,pad(G),pad1(c),pad(t['X']),pad(z['X']),pad1(t['f']),pad1(z['f']),
                      pad(z.get('dual_witness',np.ones((1,1))))))
        log.extend(rows)
        root=lambda k:sum(r[k]*r['mass'] for r in rows)**2
        full=root('full');free=root('signed');pos=root('positive');low=root('lower')
        record=dict(metric=name,lengths=len(rows),singletons=sum(n==1 for _,n,*_ in data),
            mass_single=sum(p for _,n,p,*_ in data if n==1),full=full,signed=free,positive=pos,positive_lower=low,
            gain_signed=1.-free/full,gain_positive=1.-pos/full,gain_positive_hi=1.-low/full,
            neg_mass=sum(r['mass'] for r in rows if r['min_coefficient']< -1.e-8),
            active_mass=sum(r['mass'] for r in rows if r['positive']<r['full']*(1.-1.e-6)),
            max_gap=max(r['gap'] for r in rows),max_signed_gap=max(r['signed_gap'] for r in rows),
            steps=sum(r['steps'] for r in rows),elapsed=time.perf_counter()-start)
        print(record,flush=True)
        summary.append(record)
        assert record['max_gap']<1.e-5 and record['max_signed_gap']<1.e-6
    write_table(DEST/'prices.csv',log);write_table(DEST/'summary.csv',summary)
    with (DEST/'solutions.npz').open('xb') as h:
        np.savez_compressed(h,**dict(zip(('labels','L','G','c','signed','positive','signed_f','positive_f','positive_witness'),
                                map(np.stack,zip(*arrays)))))
    write_json(DEST/'provenance.json',dict(program=hash_of(__file__),source=hash_of(HOME/'gram.npz'),
           count=len(arrays),summary=len(summary),records=len(log),checks=hash_of(DEST/'checks.csv'),
           retest=hash_of(DEST/'checks_retest.csv') if (DEST/'checks_retest.csv').exists() else None))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['test','run'])
    globals()[a.parse_args().action]()
