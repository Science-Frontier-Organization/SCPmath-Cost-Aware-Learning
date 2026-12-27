"""Finite prediction study on a pay-per-transition tree. See docs/二元预测约定.md.
Full conditional counts are sufficient. No individual unseen labels are ever provided to an estimator.
"""
from pathlib import Path
import itertools,math,sys,time
import numpy as np
from utils import OUT,ROOT,write_json,write_table,read_json,hash_of
from task_tree import pool
from synthetic import P,SHAPES,PROFILES,normed
SEED=911233
M=40960
HALF=2.
PAID=.10
ARMS=('prop','full','full_pilot','fixed','flat','ipw','post','residual','active','shared','oracle')
PILOT=(2,7,8,9)
STRAT=(6,8,9,10)
HYPER=tuple((a,0) for a in (.5,1.,2.,8.,32.,128.))+tuple((.5,a) for a in (4,16,64,256,1024,65536))
GRID=(40,60,75,85,90,95,97,99,100,110,125)
CASES=tuple(itertools.product(SHAPES,PROFILES,(0.,.3,.6,.8,.9)))
HERE=OUT/'quality'/'binary'
CHUNK=1024
VALID=10**6
def allowance(t):
    return M*t/100.
def reps(t):
    return 32768 if t==100 else 4096
def setting(case):
    cost,signal,r=CASES[case]
    c=8*normed(SHAPES[cost])
    v=np.array(PROFILES[signal],float)
    theta=.5+.4*v/max(v)
    Delta=np.array([.2,-.2,.2,-.2,.2])
    z=1./(1.+(1.-theta)/theta*np.exp(-Delta))
    u=conditional(theta,z,r)
    assert np.all((u>0)&(u<1))
    return c,theta,z,u

def conditional(theta,z,r):
    b=r*np.sqrt(theta*(1.-theta)/(z*(1.-z)))
    b=np.clip(b,-.999999*np.minimum((1.-theta)/z,theta/(1.-z)),
                 .999999*np.minimum(theta/z,(1.-theta)/(1.-z)))
    return np.stack([theta-z*b,theta+(1.-z)*b],-1)
def moment(z,u):
    theta=u[...,0]*(1.-z)+u[...,1]*z
    b=u[...,1]-u[...,0]
    r=b*np.sqrt(z*(1.-z)/(theta*(1.-theta)))
    return theta,b,r
def info(z,u):
    theta,b,r=moment(z,u)
    w=theta*(1.-theta)
    pi=np.stack([1.-z,z],-1)
    delta=u*(1.-u)/w[...,None]
    return r*r,pi,delta
def full(c):
    return np.sqrt(P/(HALF+c))
def rates(c,z,u,branch=True):
    r2,pi,D=info(z,u)
    # Weighted isotonic pooling with one root and two children per group.
    ref=1./(HALF+c)
    if branch:
        R=np.maximum(r2/HALF,ref)
        for k in range(2):
            R=np.maximum(R,(r2+pi[...,k]*D[...,k])/(HALF+c*pi[...,k]))
        n=np.sqrt(P*R)
        detail=pi*np.sqrt(P[:,None]*np.minimum(R[...,None],D/c[:,None]))
        m=detail.sum(-1)
    else:
        n=np.sqrt(P*np.maximum(r2/HALF,ref))
        m=np.sqrt(P*np.minimum((1.-r2)/c,ref))
        detail=pi*m[...,None]
    assert (m<=n+1.e-12).all()
    return n,m,detail
def theory(i):
    cost,signal,r=CASES[i]
    c,theta,z,u=setting(i)
    a,pi,de=info(z,u)
    assert np.max(abs(a-r*r))<1.e-12
    nf=full(c)
    val=(nf@(c+HALF))**2
    d=np.column_stack([a,pi*de]).ravel()
    price=np.column_stack([P*HALF,(P*c)[:,None]*pi]).ravel()
    parent=np.array([[-1,3*j,3*j] for j in range(5)]).ravel()
    t,v,_,_=pool(parent,price,d)
    ns,ms,ds=rates(c,z,u)
    cost_s=ns.sum()*HALF+ms@c
    v1=cost_s**2
    prop=t.reshape(5,3)*P[:,None]*np.column_stack([np.ones(5),pi])
    assert abs(v1-v)<1.e-9 and np.max(abs(prop-np.column_stack([ns,ds])/cost_s))<1.e-9
    nb,mb,_=rates(c,z,u,False)
    vb=(HALF*nb.sum()+c@mb)**2
    assert v<=vb+1.e-10 and vb<=val+1.e-10
    gap=de-(c/(c+HALF))[:,None]
    assert (gap.min()<-1.e-10)==(v<val-1.e-10)
    assert (np.min(HALF/(c+HALF))<r*r-1.e-10)==(vb<val-1.e-10)
    def vec(x):return ' '.join(map(str,x.ravel()))
    return dict(case=i,cost=cost,signal=signal,r=r,complete=val/2,nonselective=vb/2,selective=v/2,
       sav_non=1-vb/val,sav_sel=1-v/val,min_gap=gap.min(),pre_share=(P*(theta-.5))[-1]/(P@(theta-.5)),
       theta=vec(theta),z=vec(z),u=vec(u),price=vec(c),optimized=vec(prop),delta=vec(de))
def allocate(c,n,m,left,minimum=2):
    scale=left/(HALF*n.sum(-1)+m@c)
    def counts(s):
        b=np.maximum(minimum,np.floor(m*s[...,None])).astype(np.int32)
        a=np.maximum(b,np.floor(n*s[...,None])).astype(np.int32)
        return a,b
    def over(a,b):return HALF*a.sum(-1)+b@c>left+1.e-8
    a,b=counts(scale)
    if np.any(over(a,b)):
        hi=scale.copy()
        lo=np.where(over(a,b),0.,scale)
        for _ in range(32):
            mid=.5*(hi+lo)
            mask=over(*counts(mid))
            lo=np.where(mask,lo,mid)
            hi=np.where(mask,mid,hi)
        a,b=counts(lo)
    assert not over(a,b).any() and np.min(a)>0
    return a,b
def pilot(c,x,u,lim,repeats,rng):
    k=np.floor(PAID*lim*full(c)/(full(c)@(HALF+c))).astype(np.int32)
    assert k.min()>=1
    n=np.broadcast_to(k,(repeats,len(c)))
    nx=rng.binomial(n,x)
    y0=rng.binomial(n-nx,u[:,0]);y1=rng.binomial(nx,u[:,1])
    return np.stack([n,nx,y0,y1],-1).astype(np.int32)
def fitpilot(pil):
    n,x,y0,y1=pil.astype(float).transpose(2,0,1)
    z=(x+1.)/(n+2.)
    u=np.stack([(y0+.5)/(n-x+1.),(y1+.5)/(x+1.)],-1)
    theta,b,r=moment(z,u)
    reg=(r*n).sum(-1,keepdims=True)/n.sum(-1,keepdims=True)
    us=conditional(theta,z,reg)
    return z,u,b,us

def prefix(c,pil,lim,ztrue,utrue):
    n0=pil[...,0]
    k=n0[0]
    left=lim-k@(HALF+c)
    z,u,b,us=fitpilot(pil)
    n=np.empty((len(pil),len(ARMS),5),np.int32)
    m=np.empty_like(n)
    def setcounts(i,amount,a,q,minimum=2):
        n[:,i],m[:,i]=allocate(c,a,q,amount,minimum)
    f=full(c)
    setcounts(0,lim,P,P);setcounts(1,lim,f,f);setcounts(2,left,f,f)
    setcounts(3,lim,np.sqrt(P),np.zeros_like(P),0)
    s=np.sqrt(P/(HALF+c*.5))
    for i in (4,5,6):setcounts(i,lim,s,.5*s)
    setcounts(7,left,*rates(c,z,u,False)[:2])
    setcounts(8,left,*rates(c,z,u)[:2])
    setcounts(9,left,*rates(c,z,us)[:2])
    setcounts(10,lim,*rates(c,ztrue,utrue)[:2])
    return n,m,{6:np.full_like(utrue,.5),8:u,9:us,10:utrue}
def stream(rng,ns,p):
    # Conditional cumulative counts for nested samples. No skipped population values used by the policy.
    order=np.argsort(ns,axis=1,kind='stable')
    val=np.take_along_axis(ns,order,axis=1)
    delta=val.copy();delta[:,1:]-=val[:,:-1]
    y=np.cumsum(rng.binomial(delta,p),axis=1,dtype=np.int32)
    ans=np.empty_like(val)
    np.put_along_axis(ans,order,y,axis=1)
    return ans
def neyman(n,x,m,u):
    s=np.sqrt(u*(1.-u))
    w1=x*s[...,1]
    w0=(n-x)*s[...,0]
    ideal=m*w1/(w1+w0)
    lower=np.maximum(x>0,m-(n-x))
    upper=np.minimum(x,m-(n>x).astype(np.int32))
    assert (lower<=upper).all()
    return np.clip(np.rint(ideal),lower,upper).astype(np.int32)
def generate(case,level,R,rng):
    c,theta,z,u=setting(case)
    lim=allowance(level)
    pil=pilot(c,z,u,lim,R,rng)
    n,m,profiles=prefix(c,pil,lim,z,u)
    x,y=np.split(stream(rng,np.concatenate([n,m],1),z),2,axis=1)
    for i in STRAT:
        y[:,i]=neyman(n[:,i],x[:,i],m[:,i],profiles[i])
    m1=y;m0=m-y
    y0=stream(rng,m0,u[:,0]);y1=stream(rng,m1,u[:,1])
    batch=np.stack([n,x,m0,m1,y0,y1],-1)
    work=bill(c,pil,batch)
    assert np.max(work-lim)<1.e-7
    assert batch.max()<65536 and batch.min()>=0 and pil.max()<65536
    assert np.all((m0<=n-x)&(m1<=x)&(y0<=m0)&(y1<=m1))
    assert ((n[:,STRAT]-x[:,STRAT]>0)==(m0[:,STRAT]>0)).all()
    assert ((x[:,STRAT]>0)==(m1[:,STRAT]>0)).all()
    return pil.astype(np.uint16),batch.astype(np.uint16)
def bill(c,pil,raw):
    n,x,m0,m1,y0,y1=np.moveaxis(raw,-1,0)
    value=n.sum(-1)*HALF+(m0+m1)@c
    value[:,PILOT]+=(pil[...,0]@(c+HALF))[:,None]
    return value
def estimate(pil,raw):
    n,x,m0,m1,y0,y1=np.moveaxis(raw.astype(np.float64),-1,0)
    m=m0+m1
    q=(y0+y1)/np.maximum(1.,m)
    q[:,3]=x[:,3]/n[:,3]
    q[:,4]=(y0[:,4]+y1[:,4]+x[:,4]-m1[:,4])/n[:,4]
    extra=x/n-m1/np.maximum(1.,m)
    q[:,5]+=extra[:,5]
    q[:,7]+=fitpilot(pil)[2]*extra[:,7]
    for i in STRAT:
        q[:,i]=((n[:,i]-x[:,i])*y0[:,i]/np.maximum(1.,m0[:,i])+
                  x[:,i]*y1[:,i]/np.maximum(1.,m1[:,i]))/n[:,i]
    npil=pil[...,0].astype(float)
    qp=(pil[...,2]+pil[...,3])/npil
    q[:,PILOT]=(1.-PAID)*q[:,PILOT]+PAID*qp[:,None]
    m[:,PILOT]+=npil[:,None]
    m[:,3]=n[:,3]
    return q,m
def smooth(q,m,pick):
    menu=np.array(HYPER,dtype=float)
    a,b=menu[np.asarray(pick)].T
    shared=np.clip((q*m).sum(-1)/m.sum(-1),0.,1.)
    return np.clip((q*m+a[:,None]+b[:,None]*shared[...,None])/(m+2*a[:,None]+b[:,None]),1.e-7,1.-1.e-7)
def nll(theta,fit):
    return -theta*np.log(fit)-(1.-theta)*np.log1p(-fit)
def inputs():
    files=('binary_lab.py','docs/二元预测约定.md','task_tree.py','synthetic.py','utils.py')
    return {f:hash_of(ROOT/f) for f in files}
def save_npz(dst,**kwargs):
    dst.parent.mkdir(exist_ok=True,parents=True)
    with dst.open('xb') as f:np.savez(f,**kwargs)
def develop():
    picks=[];trials=[];alltheory=[]
    for case in range(len(CASES)):
        alltheory.append(theory(case))
        c,theta,z,u=setting(case)
        rng=np.random.default_rng([SEED,1,case])
        pil,raw=generate(case,100,256,rng)
        y=np.random.default_rng([SEED,2,case]).binomial(np.rint(P*VALID).astype(int),theta,size=(len(pil),5))
        valid=(y/(P*VALID))[:,None,:]
        q,m=estimate(pil,raw)
        a=np.stack([(nll(valid,smooth(q,m,[k]*len(ARMS)))@P).mean(0) for k in range(len(HYPER))],1)
        picks.append(np.argmin(a,1).tolist())
        work=bill(c,pil,raw).sum(0)
        for i,name in enumerate(ARMS):
            for j,(x,t) in enumerate(HYPER):
                trials.append(dict(case=case,method=name,menu=j,pseudo=x,share=t,
                  chosen=int(picks[-1][i]==j),nll=a[i,j],training_cost_reusable=work[i],
                  validation_cost_shared=VALID*(P@(HALF+c))*len(pil)))
        save_npz(HERE/'develop'/f'{case:03d}.npz',pil=pil,raw=raw,valid=y)
    write_table(HERE/'limits.csv',alltheory)
    write_table(HERE/'hyper.csv',trials)
    write_json(HERE/'lock.json',dict(seed=SEED,methods=ARMS,cases=CASES,picks=picks,inputs=inputs(),grid=GRID,
               chunk=CHUNK,main=M,menu=HYPER,confirm=[reps(k) for k in GRID]))
def block(case,t,it):
    return generate(case,t,CHUNK,np.random.default_rng([SEED,3,case,t,it]))
def confirm():
    doc=read_json(HERE/'lock.json')
    assert doc['inputs']==inputs()
    tick=time.perf_counter()
    for i in range(len(CASES)):
        dst=HERE/'confirm'/f'{i:03d}.npz'
        if dst.exists():
            with np.load(dst) as a:
                assert a['raw'].shape==(sum(doc['confirm']),len(ARMS),5,6)
            continue
        total=sum(reps(t) for t in GRID)
        raw=np.empty((total,len(ARMS),5,6),np.uint16)
        pil=np.empty((total,5,4),np.uint16)
        start=0
        for t in GRID:
            assert reps(t)%CHUNK==0
            for it in range(reps(t)//CHUNK):
                sl=slice(start,start+CHUNK)
                pil[sl],raw[sl]=block(i,t,it)
                start+=CHUNK
        assert start==total
        save_npz(dst,pil=pil,raw=raw)
        print(i,CASES[i],round(time.perf_counter()-tick,2),flush=True)
def test():
    worst=0.;stats=[]
    for i in range(len(CASES)):
        c,theta,z,u=setting(i)
        assert np.max(abs(moment(z,u)[0]-theta))<1.e-12
        theory(i)
        for j,t in enumerate((40,100,125)):
            rng=np.random.default_rng([SEED,0,i,t])
            pil,raw=generate(i,t,32,rng)
            q,m=estimate(pil,raw)
            assert np.array_equal(raw[:,4],raw[:,5])
            assert np.array_equal(raw[:,4,:,:2],raw[:,6,:,:2])
            assert np.max(abs(q[:,1]-(raw[:,1,:,4]+raw[:,1,:,5])/raw[:,1,:,0]))<1.e-15
            assert np.array_equal(raw[:,:3,:,0],raw[:,:3,:,2]+raw[:,:3,:,3])
            assert (m>0).all()
            for menu in range(len(HYPER)):
                test=smooth(q,m,[menu]*len(ARMS))
                assert ((test>0)&(test<1)).all()
            stats.append(bill(c,pil,raw)/allowance(t))
    print('test',len(stats),'cells',np.min(stats),np.max(stats))
if __name__=='__main__':
    {'test':test,'develop':develop,'confirm':confirm}[sys.argv[1]]()
