"""Length-only sampling plans with fixed padded prices. True first moments are isolated diagnostics."""
from cal_features import *
from quotas import Planner,risk
from utils import table
FAMILIES=('proportional','full','fixed','flat','ipw','rr','residual')
ORACLES=('known_full','known_prefix')
BASIC=FAMILIES[:-1]
EXPS=(0.,.25,.5,.75,1.,1.25)
TUNE=tuple((a,b) for a in (.5,1.) for b in (128,512,2048))
def groups(d):
    w=d.targ*d.N
    tag=10*d.K+2*np.digitize(w,[.25,.5,.75,.999999])+((d.L-1)%64>=32)
    return np.unique(tag,return_inverse=True)[1]
def weights(beta,n):
    # One coefficient per observed position group and stopping endpoint.
    x=(beta-np.c_[np.zeros(len(n)),beta[:,:-1]])/n
    c=np.cumsum(x,1)
    return np.tril(c[:,:,None]-c[:,None,:]+(beta/n)[:,None,:])
def guard(beta,n):
    a=weights(beta,n);b=weights(np.ones_like(beta),n)
    ratio=np.divide(b,b-a,out=np.ones_like(a),where=a<0)
    alpha=ratio.min((1,2)).clip(0,1)
    adjusted=1.+(beta-1.)*alpha[:,None]
    w=weights(adjusted,n)
    assert np.min(w)>-2.e-12
    counts=n-np.c_[n[:,1:],np.zeros(len(n))]
    assert np.max(abs((counts[:,:,None]*w).sum(1)-1.))<1.e-10
    return adjusted,w,alpha

class Catalog:
    def __init__(self,d):
        self.d=d
        self.g=groups(d)
        self.N=np.bincount(self.g)
        self.id=[np.flatnonzero(self.g==j) for j in range(len(self.N))]
        self.K=np.array([d.K[v[0]] for v in self.id])
        self.live=np.arange(M)<self.K[:,None]
        dc=d.increments()
        self.c=np.array([dc[v[0]] for v in self.id])
        self.cost=d.cost.sum()/UNIT
        assert abs(self.cost-self.N@self.c.sum(1))<1.e-9
        self.rho=d.targ*d.N
        self.powers=(self.N/d.N)**2*(self.N>1)
        self.ones=np.ones_like(self.c)
        self.pos=np.arange(M)[None,:]
        self.block=(np.arange(M)<d.K[:,None])
        self.owner,self.j=np.where(self.block)
        self.lengths=d.L
        self.base=self.N[self.g]*d.targ
        self.begin=np.r_[0,np.cumsum(d.K)[:-1]]
        self.profile={}
    def mean(self,x):
        return np.array([x[ix].mean(0) for ix in self.id])
    def predicted(self,a,r):
        key=a,r
        if key not in self.profile:
            L=self.d.L[:,None];t=np.minimum(L,(self.pos+1)*W)
            s=self.rho[:,None]**2/L**a
            var=self.mean(s)
            cov=self.mean(s*t/L)
            prefix=self.mean(s*t*(r+t)/(L*(r+L)))
            beta=cov/prefix
            err=np.maximum(0.,var-cov*beta)*(self.pos+1<self.K[:,None])
            V=np.column_stack([var,err])*self.powers[:,None]
            self.profile[key]=(V,beta)
        return self.profile[key]
    def ranks(self,phase,S):
        out=np.empty((S,self.d.n),np.uint16)
        for i in range(S):
            rng=np.random.default_rng([SEED,phase,i])
            for loc in self.id:out[i,loc]=rng.permutation(len(loc))
        return out
    def validate_ranks(self,ranks):
        for loc in self.id:assert np.all(np.sort(ranks[:,loc],axis=1)==np.arange(len(loc)))
def scale_N(c,d,units,total):
    # Fixed shape, minimal positive count at every required level and no schedule cost overrun.
    upper=c.N[:,None]
    def count(t):return np.where(units>0,np.clip(t*d,1,upper),0.)
    prices=lambda n:np.sum(n*units)
    assert prices(count(0))<=total+1.e-10
    hi=np.max(c.N)/d[d>0].min()+1.;lo=0.
    for _ in range(64):
        v=(hi+lo)*.5
        if prices(count(v))>total:hi=v
        else:lo=v
    a=count(lo)
    # Each schedule in this function has integer plateaux, cover affordable cells in descending remainder.
    v=np.floor(a+1.e-10).astype(int)
    bill=prices(v)
    for j in np.argsort(-(a-v).ravel(),kind='stable'):
        i,k=np.unravel_index(j,v.shape)
        if v[i,k]==0 or v[i,k]==c.N[i] or (k>0 and v[i,k]>=v[i,k-1]):continue
        if bill+units[i,k]<=total+1.e-10:
            bill+=units[i,k];v[i,k]+=1
    return v
def props(c,family,index,budget):
    level=1+index
    base=c.rho
    if family=='rr':
        target=c.N*c.mean(base)
        rate=target[:,None]*np.sqrt(np.minimum(1.,level/(1.+c.pos)))
        x=scale_N(c,rate,c.c,budget)
        x=x[np.arange(len(x))[:,None],np.minimum(c.pos,c.K[:,None]-1)]
        return x,c.ones,False
    k=np.minimum(c.K,level) if family=='fixed' else c.K
    score=(base*(c.d.L/W)**(-.1*index) if family=='proportional' else base)
    goal=(c.N*c.mean(score))[:,None]
    units=np.sum(c.c*(c.pos<k[:,None]),1,keepdims=True)
    x=scale_N(c,goal,units,budget)
    v=x*(c.pos<k[:,None]) if family=='fixed' else x*np.ones_like(c.c,dtype=int)
    return v,c.ones,family=='fixed'
class Plan:
    def __init__(self,c,family,index,level,truth=None):
        tic=time.perf_counter()
        self.c=c;self.family=family;self.index=index;self.level=level
        B=c.cost*level/1000
        if family in ('rr','fixed','proportional'):
            n,beta,naive=props(c,family,index,B)
        else:
            naive=family=='flat'
            if family in ORACLES:
                assert truth is not None
                v,beta=truth
            else:
                assert truth is None
                v,beta=c.predicted(*((EXPS[index],0.) if family in ('full','ipw') else TUNE[index]))
            full=family in ('full','known_full')
            plan=Planner(c.N,c.c,v,full)
            n=plan.integer(B)
            if full:beta=c.ones
        self.naive=naive
        self.n=n
        self.stop=stop=n*c.live
        self.starts=int(stop[:,0].sum())
        self.h=np.zeros((len(n),c.N.max()),np.uint8)
        for j,r in enumerate(stop):
            for a in r:
                if a:self.h[j,:a]+=1
        self.cost=float(np.sum(stop*c.c))
        assert self.cost<=B+1.e-7 and np.all(stop[:,0]>0)
        assert np.all(np.diff(stop,axis=1)<=0)
        assert not np.any(n>c.N[:,None])
        if naive:
            self.beta=c.ones;self.alpha=np.ones(len(n))
            self.weight=np.tril(np.ones((len(n),M,M)))/n[:,:1,None]
        else:
            assert n.min()>=1
            self.beta,self.weight,self.alpha=guard(beta,n)
        self.seconds=time.perf_counter()-tic
    def draw(self,ranks,verify=False):
        c=self.c
        h=self.h[c.g,ranks]
        t=np.minimum(h.astype('i4')*W,c.lengths)
        # Only positions actually read have a nonzero multiplier.
        q=self.weight[c.g[c.owner][None,:],np.maximum(h[:,c.owner].astype(int)-1,0),c.j[None,:]]
        q*=c.base[c.owner]
        q[h[:,c.owner]==0]=0.
        if self.naive:q*=c.lengths[c.owner]/np.maximum(1,t[:,c.owner])
        if verify:
            assert np.max(abs(flops(h.astype('i8')*W).sum(1)/UNIT-self.cost))<1.e-7
            assert np.max(abs(q[c.j[None,:]>=h[:,c.owner]]),initial=0.)<1.e-12
            for g,ids in enumerate(c.id):
                assert np.all((h[:,ids,None]>c.pos).sum(1)==self.stop[g])
        def vec(fl):return fl.sum(1)/UNIT
        padded=h.astype('i8')*W
        dense=flops(padded)+3*3*2*64*padded*(padded-1)
        fees=np.column_stack([vec(flops(t.astype('i8'))),t.sum(1),padded.sum(1),vec(dense)])
        return q,fees,h
    def meta(self):
        return dict(family=self.family,config=self.index,level=self.level,cap=self.c.cost*self.level/1000,
                paid=self.cost,forward_GF=self.cost*UNIT/3.e9,starts=self.starts,
                complete=int(self.stop[np.arange(len(self.n)),self.c.K-1].sum()),
                naive=int(self.naive),setup_sec=self.seconds,clamps=int((self.alpha<1.).sum()))
def sufficient(c):
    gr=read('grad')['blocks']
    agg=np.zeros((c.d.n,M,G))
    agg[c.block]=gr
    return agg.cumsum(1)
def truth_plan(c,grad,full=False):
    # Only for labelled ideal-reference and risk calculations.
    v=[];beta=[]
    for ids in c.id:
        a=grad[ids]*c.base[ids,None,None]
        x=a-a.mean(0)
        y=x[:,-1:]
        var=np.sum(x*x,(0,2))
        b=np.divide(np.sum(x*y,(0,2)),var,out=np.ones(M),where=var>1.e-20)
        b=np.maximum(1.,np.minimum.accumulate(np.minimum(b,8.)))
        b[c.pos[0]+1>=c.d.K[ids[0]]]=1.
        if full:b[:]=1.
        diff=y-x*b[None,:,None]
        z=np.r_[np.sum(y*y),np.sum(diff**2,(0,2))]/max(1,len(ids)-1)
        z[c.K[c.g[ids[0]]]+1:]=0.
        z[c.K[c.g[ids[0]]]]=0.
        v.append(z);beta.append(b)
    return np.array(v),np.array(beta)
def moments(plan,grad):
    c=plan.c
    base=c.base
    mu=np.zeros(G)
    var=0.
    # Each permutation assigns a fixed number of items to each terminal length, including stop=0.
    # Within each stratum, decompose the total into centered positions and the between-slot correction.
    increments=np.diff(grad,axis=1,prepend=0.)
    for j,ids in enumerate(c.id):
        count=plan.stop[j]-np.r_[plan.stop[j,1:],0]
        assert count.min()>=0 and count.sum()==plan.stop[j,0]
        vals=(plan.weight[j]@increments[ids])*base[ids,None,None]
        if plan.naive:
            d=c.lengths[ids,None]
            vals*= (d/np.minimum(d,W*(c.pos+1)))[:,:,None]
        mean=vals.mean(0);mu+=count@mean
        if len(ids)>1:
            a=vals-mean
            dot=a.transpose(1,0,2).reshape(M,-1)
            V=(dot@dot.T)/(len(ids)-1)
            var+=count@np.diag(V)-(count@V@count)/len(ids)
    ref=c.d.targ@grad[:,-1]
    bias=np.sum((mu-ref)**2)
    if not plan.naive:assert bias<1.e-20,(plan.family,bias)
    assert var>=-1.e-14
    return mu,bias,max(0.,var)
def test():
    c=Catalog(Segments('train'))
    r=c.ranks(0,4);c.validate_ranks(r)
    total=0
    for family in FAMILIES:
        for idx in range(6):
            for level in (5,MAIN,640):
                plan=Plan(c,family,idx,level)
                w,fees,h=plan.draw(r,True)
                total+=1
                if family!='fixed':assert plan.cost<=c.cost*level/1000+1.e-7
                if family in ('full','proportional','ipw','rr'):
                    v=np.sum(w*c.d.valid[c.block][None,:]/c.lengths[c.owner],axis=1)
                    assert (v>0).all()
    print('checked',total,'plans','full price',c.cost)
if __name__=='__main__':test()
