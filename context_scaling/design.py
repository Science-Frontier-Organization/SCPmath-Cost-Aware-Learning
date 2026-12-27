"""Context Length Scaling. No dependency on a mutable external training tree."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from chain_core import solver,evaluate
from books import sha,extract,D,load
WIDTH=48
HEADS=2
LAYERS=2
VOCAB=256
LENGTHS=(512,1024,2048,4096,8192,16384)
DOMAINS=('book','keys')
ARMS=('full','thin','uniform','fixed','length','flat','ipw','rr','effects','residual','joint')
DEVELOP=(46101,46102)
PAIRED=tuple(range(47201,47225))
CELLS=range(4)
MARGINS=(0.,.01,.03,.05)
G=np.array([4,8])
P=np.array([.5,.5])
BLOCKS=np.arange(8)
BINS={'train':1024,'dev':8,'test':16,'diagnostic':4}
def config(arm,cell):
    assert arm in ARMS and cell in CELLS
    if arm in ('full','uniform','thin'):
        return {'full':4,'uniform':2,'thin':1}[arm],(.00125,.0025,.005,.01)[cell],0.
    param={'fixed':(2,4),'length':(.50,.85),'flat':(.5,.75),'ipw':(.5,.75),
           'rr':(1,3),'effects':(1.,2.),'residual':(.6,1.),'joint':(.6,1.)}
    return 1,(.0025,.005)[cell//2],param[arm][cell%2]
def flop(t,dense=True):
    # GEMMs only: qkv, output, two feed-forward projections, QK and AV, logits.
    d=WIDTH
    area=t*t if dense else t*(t+1)//2
    return 6*(LAYERS*(8*t*d*d+2*area*d)+VOCAB*d*t)
def thresholds(L,K):
    base=K*(flop(L)+flop(L//2))//2
    return {**{f'F{n}':('flops',base*n//100) for n in [50,75,90,95,100,105,110,125]},
            'T100':('tokens',K*3*L//4),'Tshared':('tokens',K*3*512//4)}
@lru_cache(maxsize=3)
def text_bank(source):
    return {r['n']:np.frombuffer(extract((D/r['path']).read_bytes()),np.uint8) for r in load(source)}
def books_batch(which,group,t):
    source='train' if which=='diagnostic' else which
    data=text_bank(source)
    rows=list(data)
    arr=[];ids=[];n=BINS[which]
    # Train and diagnostic are disjoint portions. No overlap across evaluation anchors.
    for a in range(n):
        b=list(data)[a%len(rows)]
        buf=data[b]
        if which=='train':
            end=int(np.random.default_rng([541,group,a]).integers(36000,len(buf)-86000))
        elif which=='diagnostic':end=len(buf)-16000-17000*(group*2+a//len(rows))
        else:
            end=36000+int((len(buf)-50000)*(group*(n//len(rows))+a//len(rows))/(n*2//len(rows)))
        assert end>t and end<len(buf)
        arr.append(buf[end-t-1:end]);ids.append([b,end])
    return np.stack(arr),ids
def key_batch(which,group,t):
    # Each random payload occurs in exactly one addressed write and one target.
    # Query order is independent. Matching address is the only information about that payload.
    N=BINS[which];m=t//16
    seed=[8301,list(BINS).index(which),group,t]
    rng=np.random.default_rng(seed)
    def permutation():return rng.random((N,m)).argsort(1)
    first,last=permutation(),permutation()
    values=rng.integers(0,16,(N,m),dtype=np.uint8)
    def segment(idx,start):
        return np.stack([np.full_like(idx,start),32+idx//32,64+idx%32,
           96+np.take_along_axis(values,idx,1).astype(np.int32)],axis=-1).reshape(N,-1)
    # A stochastic local process, independent of the map, fills the middle.
    inc=rng.integers(0,32,(N,t//2+1),dtype=np.int32)
    inc=np.where(inc<16,1,inc-16)
    fill=(inc.cumsum(1)%16)+128
    data=np.concatenate([segment(first,201),fill,segment(last,202)],1).astype('u1')
    lo=int(3*t//4+1+4*(np.arange(m)-np.take_along_axis(first.argsort(1),last,1)).min())
    hi=int(3*t//4+1+4*(np.arange(m)-np.take_along_axis(first.argsort(1),last,1)).max())
    assert lo>=t//2 and hi<=t
    return data,dict(seed=seed,distance=[lo,hi],queries=m)
def build(domain,L,which):
    assert domain in DOMAINS and L in LENGTHS and which in BINS
    out=[];meta=[]
    for g,t in enumerate([L//2,L]):
        arr,ids=(books_batch if domain=='book' else key_batch)(which,g,t)
        assert arr.shape==(BINS[which],t+1) and arr.dtype==np.uint8
        out.append(arr);meta.append(dict(t=t,n=len(arr),sha256=sha(arr.tobytes()),source=ids))
    return out,meta
def gammas(beta,q,g,h):
    inv=(BLOCKS<h)/q[g]
    return np.cumsum((beta[g]*(inv-np.r_[inv[1:],0.]))[::-1])[::-1]
class Plan:
    def __init__(self,arm,L,cell,seed):
        self.arm,self.L,self.cell,self.s=arm,L,cell,L//8
        self.batch,self.lr,self.a=config(arm,cell)
        self.rng=np.random.default_rng([seed,174])
        self.n=self.complete=self.recent=0
        self.w=np.ones(2);self.q=np.ones((2,8));self.beta=np.ones((2,8))
        self.adapt=arm in ('residual','joint')
        self.stat=np.zeros((2,19));self.mu=np.zeros(VOCAB)
        self.hist=[]
        t=np.minimum(G[:,None],np.arange(9))*self.s
        self.c=np.diff(flop(t),axis=1)/flop(L)
        if arm=='fixed':self.q[:,int(self.a):]=0.
        if arm in ('flat','ipw'):self.q[:,2:]=self.a
        if arm=='length':
            a=flop(G*self.s).astype(float)**(-self.a)
            self.w=a/(P@a)
        if arm=='rr':self.q[:]=np.minimum(1.,np.sqrt(self.a/(1+BLOCKS)))
        if arm=='effects':
            lam=self.a*L
            size=G[:,None]*self.s
            self.beta=(lam+size)/(lam+t[:,1:])
            residual=(1+lam/size)*(lam/(lam+t))*(1.-t/size)
            raw=np.sqrt(-np.diff(residual,axis=1)/np.where(self.c>0,self.c,1.))
            a=raw[:,0]
            self.w=a/(P@a)
            self.q=np.where(self.c>0,np.maximum(.25,raw/a[:,None]),.25)
        self.validate()
    def validate(self):
        assert np.all(self.w>0) and abs(P@self.w-1)<1.e-10
        for g,k in enumerate(G):
            q=self.q[g,:k]
            assert q[0]==1 and np.max(np.diff(q))<=1.e-10 and q.min()>=0
            if self.arm not in ('flat','fixed'):
                assert q.min()>=.25-1.e-10
                avg=sum((r-z)*self.gamma(g,h) for h,(r,z) in enumerate(zip(q,np.r_[q[1:],0]),1))
                assert np.max(np.abs(avg[:k]*self.w[g]*(k*self.s)-1))<1.e-9
    def gamma(self,g,h):
        if self.arm in ('flat','fixed'):return (BLOCKS<h)/(h*self.s)
        return gammas(self.beta,self.q,g,h)/(G[g]*self.s*self.w[g])
    def observe(self,g,proxy):
        # Proxy is the derivative with respect to a shared logit offset, without a model update.
        w=1./(self.w[g]*self.q[g,G[g]-1])
        a=proxy.astype(float).cumsum(0)
        ff=np.einsum('ij,ij->i',a,a)
        gf=a@a[-1]
        self.stat[g]+=w*np.r_[1.,w,ff[-1],ff,gf]
        self.mu+=w*a[-1]
        self.complete+=1
    def refresh(self):
        if not self.adapt or self.complete<12 or self.n-self.recent<12:return False
        self.recent=self.n
        acc=self.stat;total=acc[:,0].sum()
        neff=total**2/acc[:,1].sum()
        bar=acc[:,2].sum()/total
        pseudo=4.
        denom=acc[:,0]+pseudo
        S=(acc[:,2]+pseudo*bar)/denom
        m=np.clip(self.mu@self.mu/total**2-bar/max(1.,neff),0,.85*(P@np.sqrt(S))**2)
        ramp=np.minimum(1.,(BLOCKS+1)/G[:,None])
        ff=(acc[:,3:11]+pseudo*bar*ramp)/denom[:,None]
        gf=(acc[:,11:]+pseudo*bar*ramp)/denom[:,None]
        lag=(BLOCKS+1)<G[:,None]
        b=np.where(lag,np.clip(gf/np.maximum(ff,1.e-14),0,3),1.)
        d=np.where(lag,np.maximum(.002*S[:,None],S[:,None]+b*b*ff-2*b*gf),0.)
        mode='joint' if self.arm=='joint' else 'continue_only'
        w,q,_,_=solver(P,S,d,self.c,m,.25,mode)
        self.beta=b;self.q=(1-self.a)+self.a*q;self.w=(1-self.a)+self.a*w
        self.validate()
        self.hist.append(dict(n=self.n,complete=self.complete,S=S,d=d,m=m,b=b,q=self.q,w=self.w,
                              proxy_work=evaluate(P,S,d,self.c,m,self.w,self.q)[-1]))
        return True
    def draw(self):
        rows=[]
        for a,z,v in self.rng.random((self.batch,3)):
            g=int(a>=P[0]*self.w[0])
            h=int((self.q[g,:G[g]]>z).sum())
            i=int(v*BINS['train'])
            rows.append((g,h,i,self.gamma(g,h)/self.batch))
        return rows
