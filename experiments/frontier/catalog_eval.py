"""Finite catalogue audit. Mean and risk computed analytically over the entire random permutation law.
Results on 'extra' are exploratory fixed-directory sensitivity analyses; this data already informed other work.
Unknown segments contribute positively. Never feed gradients from the directory to a deployable design.
"""
import numpy as np, time,math
from utils import write_table,write_json,read_json,hash_of
from quotas import Planner,risk,certificate
from causal_data import Segments,SEQ,M
from causal_front import ratios
DIR=SEQ/'catalog'
BUDGET=(1024,2048,4096,5120)
SCHEMES=('K','mass','fine')
METRICS=('identity','diagonal','direction','offset')

class Directory:
    def __init__(self,d,g):
        self.g=g
        self.N=np.bincount(g)
        self.ix=[np.where(g==i)[0] for i in range(len(self.N))]
        self.K=np.array([d.K[i[0]] for i in self.ix])
        assert (self.K[g]==d.K).all()
        self.active=np.arange(M)<self.K[:,None]
        self.live=np.arange(1,M+1)<self.K[:,None]
        self.one=np.ones_like(self.active,float)
        self.mean=lambda a:np.array([a[i].mean(0) for i in self.ix])
        u=d.increments(False)
        self.prices={'expected':self.mean(u),'upper':np.array([u[i].max(0) for i in self.ix]),
                     'padded':self.mean(d.increments(True))}
        self.mult=(self.N/d.N)**2*(self.N>1)
        self.rho2=(d.targ*d.N)**2
        self.proxy=self.mult*self.mean(self.rho2)
        self.d=d
    def moments(self,ctr):
        # Multiply centered scatter of rho G by N_group^2 / (N_stories^2 (N_group-1)).
        self.G=ctr*self.mult[None,:,None,None]/np.maximum(1,self.N-1)[None,:,None,None]
        self.S,self.ff,self.gf=[],[],[]
        for t in self.G:
            S,ff,gf=ratios(t)
            self.S.append(S)
            self.ff.append(ff)
            self.gf.append(gf)
        self.S,self.ff,self.gf=map(np.array,(self.S,self.ff,self.gf))
        self.S=self.S.clip(min=0.)
        self.raw=self.residual(self.one)
    def residual(self,beta):
        d=np.maximum(0.,self.S[:,:,None]+self.ff*beta**2-2*self.gf*beta)*self.live
        return np.concatenate([self.S[:,:,None],d],axis=2)
    def best(self):
        q=np.divide(self.gf,self.ff,out=np.zeros_like(self.ff),where=self.ff>1.e-20)
        q=np.where(self.live,q,1.)
        scalar=self.residual(q)
        linear=scalar.copy()
        for m,A in enumerate(self.G):
            for s,k in enumerate(self.K):
                t=A[s]
                for j in range(1,k):
                    v=t[:j].sum(1)
                    a=t[:j,:j]
                    err=self.S[m,s]-v@np.linalg.pinv(a,hermitian=True,rcond=1.e-11)@v
                    assert -1.e-8<err<=scalar[m,s,j]+1.e-8
                    linear[m,s,j]=max(0.,err)
        assert np.max(scalar-self.raw)<1.e-8
        return scalar,linear,q
    def designs(self,fit):
        # Yield only metadata or train-pilot designs. No holdout gradients here.
        d=self.d
        sizes=d.valid
        for a in [0.,.5,1.]:
            inc=(self.rho2/d.L**(1.+a))[:,None]*sizes
            v=self.mult[:,None]*self.mean(inc)
            r=np.c_[np.cumsum(v[:,::-1],axis=1)[:,::-1],np.zeros(len(v))]
            for full in (True,False):
                name=('complete' if full else 'nested')+f'_length{a:g}'
                yield name,0,0.,full,r,self.one
        for z,name in enumerate(fit['cases'].tolist()):
            if name not in ('history_100','raw_100','joint_100'):continue
            label={'history_100':'complete_pilot','raw_100':'nested_raw','joint_100':'nested_joint'}[name]
            for i,seed in enumerate(fit['seeds']):
                S=fit['S'][i,z,self.K-1]
                tail=fit['d'][i,z,self.K-1]
                beta=fit['beta'][i,z,self.K-1]
                R=np.column_stack([S,tail])*self.proxy[:,None]
                yield label,int(seed),float(fit['bills'][i,0]),label=='complete_pilot',R,beta

def run(st,records,ideals,meta,raw):
    d=Segments('extra')
    root=SEQ/'grad'
    hs=read_json(root/'pilot_lock.json')
    f=root/f'pilotfit_{st}.npz'
    assert hash_of(f)==hs['files'][f.name]
    with np.load(f) as a:fit=dict(a)
    with np.load(DIR/f'scatter_{st}.npz') as a:z=dict(a)
    assert tuple(z['metrics'])==METRICS and np.allclose(z['p'],d.targ)
    for scheme in SCHEMES:
        p=Directory(d,z[scheme+'_group'])
        p.moments(z[scheme+'_centered'])
        scalar,linear,bopt=p.best()
        for policy,c in p.prices.items():
            keys=dict(state=st,scheme=scheme,cost=policy)
            tru=p.prices['expected'] if policy=='upper' else c
            meta.append(dict(**keys,groups=len(p.N),singletons=(p.N==1).sum(),N=int(p.N.sum()),minimum=c.sum(),
                      census=p.N@tru.sum(1),sum_upper=p.N@c.sum(1)))
            for m,metric in enumerate(METRICS):
                for label,V in [('raw',p.raw[m]),('scalar',scalar[m]),('linear',linear[m])]:
                    alg=Planner(p.N,c,V)
                    full=Planner(p.N,c,V,True)
                    for B in BUDGET:
                        v0,v1,gap,interior,x,y,lam=certificate(V,c,p.N,B)
                        n=alg.integer(B,y)
                        nf=full.integer(B,x)
                        v2,vf=risk(V,n,p.N),risk(V,nf,p.N)
                        assert v1<=min(v2,v0)+1.e-9 and v0<=vf+1.e-9
                        ideals.append(dict(**keys,metric=metric,policy=label,budget=B,full_lower=v0,nested_lower=v1,
                            full_integer=vf,nested_integer=v2,continuous_gain=1-v1/v0,
                            integer_vs_lower=1-v2/v0,interior=interior,gap=gap,price=lam,
                            integer_bill=(c*n).sum(),full_bill=(c*nf).sum()))
            layout=[]
            for name,seed,fee,isfull,plan,beta in p.designs(fit):
                a=Planner(p.N,c,plan,isfull)
                V=p.residual(beta)
                for B in BUDGET:
                    n=a.integer(B-fee)
                    risk_m=np.array([risk(v,n,p.N) for v in V])
                    assert risk_m.min()>=-1.e-12
                    # Conditioning on deployment directory and chosen pilot. No MC permutation error.
                    row=dict(**keys,method=name,pilot_seed=seed,budget=B,fee=fee,charge=a.price(n)+fee,
                             expected=(tru*n).sum()+fee,n_start=n[:,0].sum(),n_finish=n[:,-1].sum())
                    for j,metric in enumerate(METRICS):row[metric]=risk_m[j]
                    row['index']=len(layout)
                    records.append(row)
                    layout.append(n.astype('i2'))
            raw[f'{st}_{scheme}_{policy}']=np.asarray(layout)
            print(st,scheme,policy,len(layout),flush=True)

def summary(records,ideals):
    # Individual strata are held fixed. Direct comparisons to the best of all 3
    # full oracles favor the full comparator. 'upper' also grants it expected costs.
    best={}
    within={}
    for r in ideals:
        key=r['state'],r['cost'],r['budget'],r['metric']
        best[key]=min(best.get(key,math.inf),r['full_lower'])
        within[key,r['scheme']]=r['full_lower']
    groups={}
    for r in records:
        key=r['state'],r['cost'],r['budget'],r['scheme'],r['method']
        groups.setdefault(key,[]).append(r)
    data=[]
    for (st,cost,B,scheme,name),vals in groups.items():
        for metric in METRICS:
            key=st,cost,B,metric
            x=np.array([r[metric] for r in vals])
            r=x.mean()
            a=within[key,scheme]
            b=best[key]
            y=best[st,'expected' if cost=='upper' else cost,B,metric]
            data.append(dict(state=st,cost=cost,budget=B,scheme=scheme,method=name,metric=metric,mse=r,
                 charged=np.mean([u['charge'] for u in vals]),expected=np.mean([u['expected'] for u in vals]),
                 pilots=len(vals),se_pilot=x.std(ddof=1)/len(x)**.5 if len(x)>1 else 0.,
                 minimum=x.min(),maximum=x.max(),complete_lower=a,best_complete=b,best_relaxed=y,
                 same_scheme=1-r/a,vs_best=1-r/b,vs_relaxed=1-r/y))
    return data

def main():
    t=time.perf_counter()
    records,ideals,meta,raw=[],[],[],{}
    for st in [0,4096]:run(st,records,ideals,meta,raw)
    data=summary(records,ideals)
    for st in (0,4096):
        for c in ('expected','upper','padded'):
            for B in BUDGET:
                aa=[r for r in data if r['metric']=='identity' and r['state']==st and r['cost']==c and r['budget']==B]
                def pick(pref):
                    x=min([r for r in aa if r['method'].startswith(pref)],key=lambda r:r['mse'])
                    return x['method'],x['scheme'],round(x['vs_best'],4),round(x['vs_relaxed'],4)
                print(st,c,B,*[pick(s) for s in ['complete','nested_length','nested_joint']])
    for name,rows in [('meta',meta),('per_plan',records),('oracles',ideals),('summary',data)]:
        write_table(DIR/f'{name}.csv',rows)
    with (DIR/'plans.npz').open('xb') as f:np.savez_compressed(f,**raw)
    print('total sec',time.perf_counter()-t)
if __name__=='__main__':main()
