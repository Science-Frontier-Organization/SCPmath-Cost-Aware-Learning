"""Real-corpus plans. Only lengths, ex ante draws and past observations enter selection.
All units are IID *stories*. A block is one independent W-token causal context.
"""
from dataclasses import dataclass
from corpus import W
import numpy as np
import math

# 3 choices per family. Cross with two schedules and three learning rates.
GRID={'full':[10,12,14], 'thin':[4,6,8], 'few':[16,20,24],
      'fixed':[2,4,6], 'flat':[.35,.55,.75], 'ipw':[.35,.55,.75],
      'rr':[1,2,4], 'lazy':[.35,.55,.75], 'resid':[.35,.55,.75],
      'auto':[1,2,3], 'is':[.25,.5,1.], 'crop':[1,2,4],'iid':[8,24,48]}
LR=(.001,.003,.006)
SCHEDULE=('flat','cosine')
FAMILIES=tuple(GRID)
ADAPTIVE=('resid','lazy','auto')
CANDIDATES=('ipw','resid','auto')
SIMPLE=('full','thin','few','fixed','flat','crop','iid','is')
TUNE_SEEDS=(801,802,803)
CONFIRM_SEEDS=tuple(range(901,925))
MILESTONES=(1024,2048,3072,3584,3840,3968,4032,4096,4160,4224,4352,4608,5120)
SELECT=4096
DEV=(2048,4096,5120)
FLOOR=.125

def config(family,cell):
    return GRID[family][cell%3],LR[(cell//3)%3],SCHEDULE[cell//9]

def rate(peak,kind,blocks):
    if kind=='flat':return peak
    s=blocks/SELECT
    if s<.06:return peak*(.2+.8*s/.06)
    return peak*(.10+.90*(1+math.cos(math.pi*min(1,(s-.06)/.94)))/2)

def fixed_tail(c,d,mass,frac,floor=FLOOR):
    # Minimize sum mass*d/q s.t. weighted tail work. c_i>0 on every active cell.
    a=np.sqrt(np.maximum(d,1e-16)/c)
    left=0.
    right=1/a.min()
    target=(mass@c)*frac
    for _ in range(52):
        mid=(left+right)/2
        val=(mass*c)@np.clip(a*mid,floor,1.)
        if val<target:left=mid
        else:right=mid
    return np.clip(a*right,floor,1.)

def free_product(c,d,mass,base,var,floor=FLOOR):
    """Global optimum, including clipping, using the cost-vs-variance envelope."""
    a=np.sqrt(np.maximum(d,1e-16)/c)
    def terms(z):
        q=np.clip(z*a,floor,1.)
        v=var+(mass*d)@(1/q-1)
        bill=base+(mass*c)@q
        return z*z*v-bill,q
    left=0.
    right=max(math.sqrt((base+mass@c)/max(var,1e-20))*1.001,1/a.min())
    for _ in range(58):
        mid=(left+right)/2
        if terms(mid)[0]<0:left=mid
        else:right=mid
    return terms(right)[1]

def bucket(k):
    return np.searchsorted([4,6,8,12],k,side='left')

class Plan:
    """Plan with exact pathwise charge for all materialized blocks.
    Candidate costs known before tensor work. Rejected draws do not enter the update.
    """
    def __init__(self,data,family,cell,seed):
        self.data=data
        self.name=family
        self.cell=cell
        self.rng=np.random.default_rng(seed)
        self.choice,self.lr,self.schedule=config(family,cell)
        self.n=int(self.choice) if family in ('full','thin','few','iid') else 12
        self.h=int(self.choice) if family=='auto' else 2
        self.adapt=family in ADAPTIVE
        self.maxcost={'fixed':int(self.choice),'crop':int(self.choice),'iid':1}.get(family,data.max_cost)
        self.uses=0
        self.steps=0
        self.drawn=0
        self.stat=np.zeros((5,4),float)  # sum W, W||F||², W<F,G>, W||G||²
        self.mu=np.zeros(512)
        self.obs=0.
        self.grid_beta=np.ones(5)
        self.grid_q=np.ones(data.max_cost+1)
        self.freq=np.bincount(data.counts,minlength=data.max_cost+1)/data.N
        self.hist=[]
        self.last_fit=-1
        if family=='is':
            w=data.counts.astype(float)**(-self.choice)
            self.pweights=w/w.mean()
            self.cdf=np.cumsum(w)/w.sum()
            self.cdf[-1]=1.
    def refresh(self):
        # Up to the first refresh, every observation is used in an ordinary full update.
        if self.obs<96 or (self.last_fit>=0 and self.steps-self.last_fit<8):return
        self.last_fit=self.steps
        s=self.stat
        avg=s[:,1:].sum(0)/s[:,0].sum()
        ff,gf,gg=((s[:,1:]+12*avg)/(s[:,:1]+12)).T
        b=np.clip(gf/np.maximum(ff,1e-16),0,4)
        if self.name=='lazy':b[:]=1.
        r=np.maximum(gg-2*b*gf+b*b*ff,.01*avg[2])
        v=max(avg[2]-np.dot(self.mu,self.mu)/self.obs**2,.05*avg[2],1e-14)
        k=np.arange(len(self.freq))
        ok=(k>self.h)&(self.freq>0)
        c=k[ok]-self.h
        d=r[bucket(k[ok])]
        mass=self.freq[ok]
        if self.name=='auto':
            base=self.freq@np.minimum(k,self.h)
            q=free_product(c,d,mass,base,v)
        else:
            q=fixed_tail(c,d,mass,self.choice)
        self.grid_q[ok]=q
        self.grid_beta=b
        self.hist.append([self.steps,self.obs,v,*b,*r,*self.grid_q[1:]])
    def sample(self,remaining):
        if self.adapt:self.refresh()
        # Four independent uniforms per proposed story. No random draw depends on a target.
        d=self.data
        n=self.n
        name=self.name
        u=self.rng.random((n,4))
        self.drawn+=n
        if name=='is':ix=np.searchsorted(self.cdf,u[:,0])
        else:ix=(u[:,0]*d.N).astype(np.int64)
        k=d.counts[ix]
        h=self.h
        q=np.ones(n)
        b=np.ones(n)
        if name=='fixed' or name=='crop':
            cost=np.minimum(k,self.choice)
        elif name in ('flat','ipw') or self.adapt:
            if self.adapt:
                q=self.grid_q[k]
                b=self.grid_beta[bucket(k)]
            else:q=np.where(k>h,self.choice,1.)
            cost=np.where(u[:,1]<q,k,np.minimum(h,k))
        elif name=='iid':
            cost=np.ones(n,dtype=int)
        elif name=='rr':
            cost=np.minimum(k,self.choice/np.maximum(u[:,1]**2,1.e-10)).astype(np.int64)
        else:cost=k
        use=np.searchsorted(np.cumsum(cost),remaining,side='right')
        assert use>0 and remaining>=self.maxcost
        ix,k,cost,q,b=ix[:use],k[:use],cost[:use],q[:use],b[:use]
        who=np.repeat(np.arange(use),cost)
        first=np.cumsum(cost)-cost
        j=np.arange(len(who))-np.repeat(first,cost)
        lengths=d.lengths[ix]
        gamma=np.ones(len(who))/lengths[who]
        if name in ('fixed','flat'):
            gamma=1./np.minimum(lengths,W*cost)[who]
        elif name=='crop':
            # Random cyclic start in each story; marginal inclusion m/K for every block.
            offset=(u[:use,2]*k).astype(int)
            j=(j+offset[who])%k[who]
            gamma*=(k/cost)[who]
        elif name=='iid':
            # One uniformly sampled real token selects its block. Use that block's mean.
            j=(u[:use,2]*lengths).astype(int)//W
            gamma=1./d.valid[d.starts[ix]+j]
        elif name=='is':
            gamma/=self.pweights[ix][who]
        elif name=='rr':
            gamma*=np.maximum(1.,np.sqrt((j+1)/self.choice))
        elif name=='ipw' or self.adapt:
            # Predict whole-story sum as beta times the prefix sum.
            # On an audited story use beta*prefix + (full-beta*prefix)/q.
            alpha=b+(cost==k)*(1.-b)/q
            gamma*=np.where(j<h,alpha[who],1./q[who])
        rows=d.starts[ix][who]+j
        assert len(rows)<=remaining and np.all(j<k[who]) and np.all(j>=0)
        self.uses+=use
        self.steps+=1
        return rows,gamma/use,(ix,k,cost,q,b,who,j,first)
    def observe(self,summed,info):
        # summed = sum over valid positions of (softmax - y_onehot) per sampled block.
        # A 512-d logit-offset proxy. No new teacher, loss, or backwards pass is used.
        ix,k,cost,q,b,who,j,first=info
        keep=cost==k
        if not keep.any():return
        lengths=self.data.lengths[ix[keep],None]
        f=np.add.reduceat(summed*(j[:,None]<self.h),first,axis=0)[keep]/lengths
        g=np.add.reduceat(summed,first,axis=0)[keep]/lengths
        w=1./q[keep]
        a=np.column_stack([np.ones(len(w)),(f*f).sum(1),(f*g).sum(1),(g*g).sum(1)])
        np.add.at(self.stat,bucket(k[keep]),a*w[:,None])
        self.mu+=(w[:,None]*g).sum(0)
        self.obs+=w.sum()
