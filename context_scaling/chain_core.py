"""Verbatim general solver from frontier/chain.py and pava from frontier/utils.py."""
import numpy as np
def pava(v,c):
    """Nonincreasing ratios, pooled with cost weights."""
    stack=[]
    for i,(a,b) in enumerate(zip(v,c)):
        stack.append([i,i+1,a,b])
        while len(stack)>=2 and stack[-2][2]*stack[-1][3]<stack[-1][2]*stack[-2][3]:
            _,j,a,b=stack.pop()
            stack[-1][1]=j
            stack[-1][2]+=a
            stack[-1][3]+=b
    return stack

def solver(p,S,d,c,m,floor=.2,mode='joint'):
    """d[i,j] residual after paying j+1 stages; zero at and after terminal.
    S[i] second moment given group. c[i,j] expected cost increment j+1 (zero beyond end).
    Optimize proposal w and cumulative q>=floor; modes full_only and continue_only allowed.
    Coefficients can be negative. Matrix dimensions [groups, max_stages].
    """
    p,S,d,c=map(lambda x:np.asarray(x,float),(p,S,d,c))
    n,k=c.shape
    assert (min(p)>0 and np.isclose(p.sum(),1) and min(S)>0 and m>=0 and
        (p@np.sqrt(S))**2>m and np.min(d)>=0 and .0<floor<=1.)
    assert (c>=0).all() and np.min(c[:,0])>0
    assert mode in ('joint','continue_only','full_only')
    D=np.concatenate([S[:,None],d[:,:-1]],1)-d
    start=c[:,0].copy()
    S0=D[:,0].copy()
    tails=[]
    for i in range(n):
        length=int((c[i]>0).sum())
        assert np.all(c[i,:length]>0) and d[i,length-1:].sum()==0
        if mode=='full_only':
            start[i]=c[i].sum()
            S0[i]=S[i]
            tails.append([])
        else:
            groups=pava(D[i,1:length],c[i,1:length])
            tails.append([(a+1,b+1,max(0.,float(u)),float(v)) for a,b,u,v in groups])
    # The scalar root y=t1*sqrt(lambda). Unconstrained tail values z=sqrt(D_pool/c_pool).
    # Solution for a fixed y clips every z to [floor*y,y].
    # Root stationarity: alpha*y^2 - S0 plus contributions from the clipped tails.
    # On each interval this is affine in y^2 and has positive slope.
    T=max([len(s) for s in tails]+[1])
    E=np.zeros((n,T))
    C=np.zeros((n,T))
    for i,ls in enumerate(tails):
        for j,(_,_,a,b) in enumerate(ls):E[i,j]=a;C[i,j]=b
    z=np.sqrt(E/np.where(C>0,C,1.))
    def ystar(eta):
        # Newton on the continuous, piecewise linear increasing derivative in y^2.
        low=np.zeros(n)
        high=2*S/start+1.
        y2=S/(c.sum(1)+eta)
        for _ in range(2*T+3):
            upper=E>C*y2[:,None]
            lower=E<C*(floor**2*y2[:,None])
            a=start+eta+(C*(upper+floor*lower)).sum(1)
            b=S0+(E*(upper+lower/floor)).sum(1)
            val=y2*a-b
            if np.all(np.abs(val)<1.e-12*S):return np.sqrt(y2)
            low=np.where(val<0,y2,low)
            high=np.where(val>0,y2,high)
            new=b/a
            y2=np.where((new<low)|(new>high),(high+low)*.5,new)
        # Handle exact ties near knots without relying on a numerical choice of active set.
        for _ in range(55):
            y2=(low+high)*.5
            val=(start+eta)*y2-S0+(
                 np.minimum(0,C*y2[:,None]-E)+np.maximum(0,C*y2[:,None]*floor-E/floor)).sum(1)
            low=np.where(val<0,y2,low)
            high=np.where(val>=0,y2,high)
        return np.sqrt((low+high)*.5)
    def fill(y):
        q=np.ones_like(c)
        for i,ls in enumerate(tails):
            for j,(first,last,_,_) in enumerate(ls):q[i,first:last]=max(floor,min(1.,z[i,j]/y[i]))
            if ls:q[i,ls[-1][1]:]=q[i,ls[-1][1]-1]
        return q
    if mode=='continue_only':
        # root proposals fixed. y=sqrt(lambda) same across groups.
        w=np.ones(n)
        lo=0.
        hi=np.sqrt((p@S-m)/(p@c.sum(1)))*4.
        def der(b):
            return b*b*(p@start)-(p@S0-m)+p@(
             np.minimum(0,C*b*b-E)+np.maximum(0,C*b*b*floor-E/floor)).sum(1)
        while der(hi)<0:hi*=2
        for _ in range(48):
            b=(lo+hi)*.5
            if der(b)<0:lo=b
            else:hi=b
        y=np.full(n,hi)
        q=fill(y)
        lam=hi**2
    else:
        # eta=m/lambda solves eta*(sum p*y(eta))^2=m. Strict monotonicity follows from (18).
        if m>0:
            lo=0.
            hi=1.
            def test(e):return e*(p@ystar(e))**2>=m
            while not test(hi):hi*=2
            for _ in range(44):
                a=(lo+hi)*.5
                if test(a):hi=a
                else:lo=a
            eta=(lo+hi)*.5
        else:eta=0.
        y=ystar(eta)
        lam=(p@y)**2
        w=y/(p@y)
        q=fill(y)
    bill,sig,val=evaluate(p,S,d,c,m,w,q)
    assert abs(sig-lam*bill)<1.e-6*max(sig,1.e-12), (sig,lam*bill)
    return w,q,lam,val

def evaluate(p,S,d,c,m,w,q):
    extra=np.diff(1/q,axis=1)*d[:,:-1]
    bill=p@(w*(c*q).sum(1))
    sig=p@((S+extra.sum(1))/w)-m
    return bill,sig,bill*sig

