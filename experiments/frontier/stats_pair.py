"""Paired crossed bootstrap, simultaneous risk bands and exact fixed-corpus sign checks.
Use one common bootstrap sketch for all checkpoints and arms. Inputs never select model weights.
"""
import math
import numpy as np
from functools import lru_cache
from utils import write_table,write_json,OUT
from pathlib import Path

METRICS=('ppl','accuracy','tail_ppl','long_ppl','hard_ppl')
CUTS=(0,.01,.03,.05)
class Cross:
    def __init__(self,nseed,long,hard,nboot=6000,seed=593711):
        rng=np.random.default_rng(seed)
        self.lb=np.asarray(long,bool)
        self.hb=np.asarray(hard,bool)
        n=len(long)
        self.sw=rng.multinomial(nseed,np.full(nseed,1/nseed),size=nboot)/nseed
        self.ew=rng.multinomial(n,np.full(n,1/n),size=nboot)/n
        self.masks=[self.lb,self.hb]
        self.denoms=[self.ew@v for v in self.masks]
        assert min(map(np.min,self.denoms))>.001
        self.nboot=nboot
        self.seed=seed
    def estimate(self,Y):
        # scores [seed,story,columns]. Columns 0,1,2 are NLL, accuracy and tail NLL.
        y=Y.astype(float,copy=False)
        per=np.stack([y[:,:,0].mean(1),y[:,:,1].mean(1),y[:,:,2].mean(1),
                      y[:,self.lb,0].mean(1),y[:,self.hb,0].mean(1)],axis=-1)
        mean=per.mean(0)
        boot=np.empty((self.nboot,5))
        for col in range(3):
            z=np.ascontiguousarray(y[:,:,col])
            for k in range(0,self.nboot,640):
                s=slice(k,k+640)
                piece=self.sw[s]@z
                piece*=self.ew[s]
                boot[s,col]=piece.sum(1)
                if col==0:
                    for j in range(2):
                        boot[s,3+j]=(piece@self.masks[j])/self.denoms[j][s]
        return mean,per,boot

def risk(a,b):
    x=np.expm1(a-b)
    x[...,1]=1-a[...,1]/b[...,1]
    return x
def levels(a):
    z=np.exp(a)
    z[...,1]=a[...,1]
    return z
def critical(z,q=.95):return np.quantile(z,q,method='higher')
def sup(row,bd):
    se=bd.std(axis=0,ddof=1)
    use=se>1.e-13
    z=np.zeros(len(bd))
    if use.any():z=np.max(abs((bd[:,use]-row[use])/se[use]),axis=1)
    if (~use).any():assert np.max(abs(bd[:,~use]-row[~use]))<1.e-8
    return se,z
def holm(p):
    p=np.array(p)
    order=np.argsort(p,kind='stable')
    out=np.empty_like(p,float)
    out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out
@lru_cache(None)
def binom(n,k):
    return sum(math.comb(n,i) for i in range(k,n+1))/2**n

def inference(names,caps,estimate,benchmark,primary,contrasts,labels=METRICS):
    # All deterministic comparisons are excluded from random multiplicity counts.
    ctr=estimate[0]
    by=estimate[1]
    boots=estimate[2]
    D=ctr.shape[-1]
    assert len(labels)==D
    global_max=np.zeros(boots.shape[2])
    direct_max=np.zeros_like(global_max)
    primary_max=np.zeros_like(global_max)
    level_max=np.zeros_like(global_max)
    lv={}
    agg={}
    exact=[]
    N=by.shape[2]
    for i,f in enumerate(names):
        for j,cap in enumerate(caps):
            c,b=levels(ctr[i,j]),levels(boots[i,j])
            sigma,x=sup(c,b)
            level_max=np.maximum(level_max,x)
            lv[(f,cap)]=c,sigma
    for f,cap,g,target in contrasts:
        a=names.index(f),caps.index(cap)
        b=names.index(g),caps.index(target)
        m=risk(ctr[a],ctr[b])
        boot=risk(boots[a],boots[b])
        seedD=risk(by[a],by[b]).max(1)
        sigma,x=sup(m,boot)
        global_max=np.maximum(global_max,x)
        if cap==target==benchmark:
            direct_max=np.maximum(direct_max,x)
            if (f,g)==primary:primary_max=x
        meta=dict(method=f,cap=cap,reference=g,target=target)
        agg[f,cap,g,target]=meta,m,sigma
        if a!=b:
            for t in CUTS:
                for what,sel in [('below',seedD<t),('above',seedD>t)]:
                    count=int(np.sum(sel))
                    exact.append(dict(**meta,threshold=t,alternative=what,N=N,strict_count=count,
                                      median_D=float(np.median(seedD)),p=binom(N,count)))
    adj=holm([r['p'] for r in exact])
    for x,h in zip(exact,adj):x.update(holm=h)
    crit=dict(all=critical(global_max),same_main_all=critical(direct_max),
              primary=critical(primary_max),levels=critical(level_max),
              comparisons=len(agg),exact_hypotheses=len(exact),bootstrap=len(global_max))
    assert 1.<crit['primary']<=crit['all']
    rows=[]
    riskrows=[]
    values=[]
    def append(kind,meta,m,sigma,c):
        lo=m-c*sigma
        hi=m+c*sigma
        rows.append(dict(**meta,band=kind,D=m.max(),lo=lo.max(),hi=hi.max(),
            limiting=labels[np.argmax(m)],upper_driver=labels[np.argmax(hi)],
            **{k:v for k,v in zip(labels,m)}))
        for j,k in enumerate(labels):
            riskrows.append(dict(**meta,band=kind,metric=k,delta=m[j],se=sigma[j],lo=lo[j],hi=hi[j]))
    for (f,cap,g,target),(meta,m,se) in agg.items():
        append('simultaneous',meta,m,se,crit['all'])
        if cap==target==benchmark:
            append('same_main_all',meta,m,se,crit['same_main_all'])
            if (f,g)==primary:append('primary',meta,m,se,crit['primary'])
    for (f,cap),(c,se) in lv.items():
        for j,k in enumerate(labels):
            values.append(dict(method=f,cap=cap,metric=k,mean=c[j],se=se[j],
                        lo=c[j]-crit['levels']*se[j],hi=c[j]+crit['levels']*se[j]))
    return crit,rows,riskrows,values,exact

def contrasts_for(names,caps,refs,main):
    pairs={}
    for i in names:
        for j in caps:
            for z in refs:
                pairs[i,j,z,main]=1
                pairs[i,j,z,j]=1
        for k in names:pairs[i,main,k,main]=1
    return tuple(pairs.keys())
def grids(names,refs,rows,arms,main,pool,methods):
    flat={(r['method'],r['cap']):r for r in arms}
    thresholds=[]
    net=[]
    for g in refs:
        base=flat[g,main]
        selected=[r for r in rows if r['reference']==g and r['target']==main and r['band']=='simultaneous']
        for t in CUTS:
            candidates={}
            for f in names:
                ok=[]
                for x in ['lo','D','hi']:
                    eligible=[r for r in selected if r['method']==f and r[x]<=t]
                    eligible.sort(key=lambda a:a['cap'])
                    ok.append(eligible[0]['cap'] if eligible else None)
                candidates[f]=ok
                result=dict(method=f,reference=g,target=main,threshold=t)
                for label,z in zip(('possible','point','certified'),ok):
                    result[label]=z
                    for y,field in [('capacity','cap'),('work','paid'),('seconds','serial_sec')]:
                        result[label+'_save_'+y]=None if z is None else 1-flat[f,z][field]/base[field]
                thresholds.append(result)
            for fam in methods:
                # Compete against best eligible method, including the reference itself.
                opposite=[x for x in pool if x!=fam]
                def best(i):
                    use=[(candidates[f][i],f) for f in opposite if candidates[f][i] is not None]
                    return min(use) if use else (None,None)
                z=candidates[fam]
                a,b,c=[best(i) for i in range(3)]
                def div(num,den):return None if num is None or den is None else 1-num/den
                net.append(dict(method=fam,reference=g,target=main,threshold=t,
                    comp_possible_cap=a[0],comp_possible=a[1],comp_point_cap=b[0],comp_point=b[1],
                    comp_certified_cap=c[0],comp_certified=c[1],candidate_possible=z[0],candidate_point=z[1],
                    candidate_certified=z[2],lower_saving=div(z[2],a[0]),point_saving=div(z[1],b[0]),
                    upper_saving=div(z[0],c[0])))
    return thresholds,net
def save_cross(dest,cross,group,**kw):
    file=dest/'bootstrap.npz'
    with file.open('xb') as f:
        np.savez_compressed(f,sw=np.rint(cross.sw*cross.sw.shape[1]).astype('u2'),
             ew=np.rint(cross.ew*cross.ew.shape[1]).astype('u2'),
             long=cross.lb,hard=cross.hb,mean=group[0],by_seed=group[1],replicates=group[2],**kw)
def test():
    rng=np.random.default_rng(5151)
    n,m=14,81
    names=('one','two','three')
    caps=(10,20)
    Z=rng.normal(.0,.3,(3,2,n,m,3))
    Z[...,0]+=3
    Z[...,1]=rng.uniform(.2,.7,Z[...,1].shape)
    Z[...,2]+=2
    mask=np.arange(m)%2==0
    hard=np.arange(m)%3==0
    cross=Cross(n,mask,hard,nboot=400)
    est=np.empty((3,2,5)),np.empty((3,2,n,5)),np.empty((3,2,400,5))
    for i in range(3):
        for j in range(2):
            x=cross.estimate(Z[i,j])
            for a,t in zip(est,x):a[i,j]=t
    for k in [0,3,5,14,25,299,355,399]:
        ids=np.repeat(np.arange(n),np.rint(cross.sw[k]*n).astype(int))
        ix=np.repeat(np.arange(m),np.rint(cross.ew[k]*m).astype(int))
        y=Z[1,0,ids][:,ix]
        val=[*y.mean((0,1)),y[:,mask[ix],0].mean(),y[:,hard[ix],0].mean()]
        np.testing.assert_allclose(val,est[2][1,0,k],atol=1.e-12)
    pairs=contrasts_for(names,caps,names[:2],20)
    c,riskrows,cells,vals,exact=inference(names,caps,est,20,('one','two'),pairs)
    assert np.allclose(holm([.01,.01,.039,.041]),[.04,.04,.078,.078])
    assert binom(4,4)==.0625 and binom(4,3)==.3125
    print(c)
if __name__=='__main__':test()
