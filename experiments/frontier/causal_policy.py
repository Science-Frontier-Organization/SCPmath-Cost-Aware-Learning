"""Training distributions for 512-token causal segments. Exact-length pricing in training."""
import numpy as np
import math
from chain import flops,COSTS,UNIT
from causal_data import M,W
from online import Moments,coefficients
from policy import rate
FAMILIES=('uniform','length','history','fixed','flat','ipw','rr','anchor','raw','residual','joint')
EXTRAS=('thin','full','few')
PREDICT=('history','raw','residual','joint')
PROPOSALS=('joint','residual','ipw')
PRACTICAL=tuple(f for f in FAMILIES if f not in PROPOSALS)
FULL_ONLY=('uniform','length','history')
SEED_DEV=(1801,1802,1803)
SEED_TEST=tuple(range(1901,1925))
SEED_TIME=tuple(range(2101,2113))
GRID=(1024,2048,3072,3584,3840,3904,3968,4000,4032,4064,4096,4224,4352,4608,5120)
MAIN=4096
CELLS=48
RATES=(.001,.0025,.005)
def config(fam,cell):
    assert 0<=cell<CELLS
    ix=cell%2
    group=(cell//2)%4
    peak=RATES[(cell//8)%3]
    schedule=('flat','cosine')[cell//24]
    if fam in EXTRAS+('uniform',):batch=(1,2,3,4,6,8,12,16)[cell%8]
    else:batch=(1,2,4,8)[group]
    param={'length':(.5,.85),'fixed':(2,4),'flat':(.5,.75),'ipw':(.5,.75),
           'rr':(1,3),'anchor':(1,2)}.get(fam,(.6,1.) if fam in PREDICT else (0.,0.))[ix]
    return batch,peak,schedule,param

def costs(d):
    a=d.increments(pad=False)
    b=np.zeros((M,M))
    np.add.at(b,d.K-1,a*d.targ[:,None])
    b/=d.P[:,None]
    return b

def cdf(d,w):
    a=np.cumsum(d.targ*w)
    assert abs(a[-1]-1)<1.e-9
    a[-1]=1.
    return a

class Plan:
    def __init__(self,d,fam,cell,seed):
        self.d=d
        self.name=fam
        self.cell=cell
        self.batch,self.lr,self.schedule,self.a=config(fam,cell)
        self.rng=np.random.default_rng(seed)
        self.cost=costs(d)
        self.num=0
        self.used=0
        self.steps=0
        self.adaptive=fam in PREDICT
        self.hist=[]
        self.adapt=Moments()
        self.last=0
        self.pr=np.ones(d.n)
        self.beta=np.ones((M,M))
        self.q=np.ones((M,M))
        self.maxcost=flops(int(self.a)*W) if fam=='fixed' else int(COSTS[-1])
        if fam=='length':
            w=(d.actual/UNIT)**(-self.a)
            self.pr=w/(d.targ@w)
        self.cdf=cdf(d,self.pr)
        positions=np.arange(M)
        if fam=='fixed':self.q[:,int(self.a):]=0.
        if fam in ('flat','ipw'):self.q[:,2:]=self.a
        if fam=='rr':self.q[:]=np.minimum(1.,np.sqrt(self.a/(positions+1)))
        if fam=='anchor':self.q[:]=1.-(positions//self.a)*self.a/M
        # Screen only at an unobserved block; costs are known before the update.
    def refresh(self):
        if not self.adaptive or self.adapt.completed<64 or self.used-self.last<64:return
        self.last=self.used
        w,q,b,S,D,m=self.adapt.decide(self.d.P,self.name,self.a,costs=self.cost)
        self.beta=b
        self.q=q
        self.pr=w[self.d.K-1]
        self.cdf=cdf(self.d,self.pr)
        self.hist.append(np.r_[self.steps,self.used,self.adapt.completed,m,w,q.ravel(),b.ravel(),S,D.ravel()])
    def sample(self,remain):
        self.refresh()
        d=self.d
        r=self.rng.random((self.batch,2))
        self.num+=self.batch
        i=np.searchsorted(self.cdf,r[:,0],side='right')
        k=d.K[i]
        # Anchor control follows the blockwise uniform stopping law after paid warmup.
        warm=(self.name=='anchor' and self.used<64)
        q=self.q if not warm else np.ones_like(self.q)
        s=(r[:,1,None]<q[k-1]).sum(1)
        h=np.minimum(k,s)
        t=np.minimum(d.L[i],h*W)
        charge=flops(t)
        n=np.searchsorted(np.cumsum(charge),remain,side='right')
        assert n>0 and remain>=self.maxcost
        i,k,h,t,charge=i[:n],k[:n],h[:n],t[:n],charge[:n]
        if self.name in ('flat','fixed'):
            gamma=(np.arange(M)[None,:]<h[:,None])/t[:,None]
        elif self.name in FULL_ONLY+EXTRAS:
            gamma=(np.arange(M)[None,:]<h[:,None])/d.L[i,None]
        else:gamma=coefficients(self.beta,q,k,h)/d.L[i,None]
        coef=gamma/self.pr[i,None]/n
        self.used+=n
        self.steps+=1
        return i,k,h,t,charge,self.pr[i],q[k-1,k-1],coef
    def observe(self,info,gradients):
        i,k,h,t,charge,w,qend,_=info
        complete=(h==k)
        if complete.any():
            y=gradients[complete]
            assert np.isfinite(y).all()
            self.adapt.add(k[complete],1./(w*qend)[complete],y)
def selftest():
    from causal_data import Segments
    d=Segments('train')
    for fam in FAMILIES:
        for cell in [0,1,17,22,30,41,46,47]:
            p=Plan(d,fam,cell,188)
            paid=0
            for k in range(200):
                remaining=8000*UNIT-paid
                info=p.sample(remaining)
                i,g,h,t,c,w,q,b=info
                assert np.allclose(c,flops(t))
                if p.adaptive:
                    p.observe(info,np.ones((len(i),M,512))*.0001)
                if fam in FULL_ONLY or fam in ('flat','fixed'):
                    assert np.allclose((b*d.valid[i]).sum(1)*len(i)*w,1.)
                paid+=c.sum()
                if 8000*UNIT-paid<p.maxcost:break
        print('checked',fam)
if __name__=='__main__':selftest()
