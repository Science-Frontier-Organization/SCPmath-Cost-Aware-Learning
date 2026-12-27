"""Directed cross-weighting of paid pilot data; no additional sampled observations.
All decisions use only prices, masses and previously paid pilot values. Oracle values appear only in evaluate().
"""
import numpy as np,itertools,time,math,json
from fractions import Fraction as F
from statistics import NormalDist
from synthetic import P,A,DIM,DELTA,params,PROFILES
from pilot_reuse import BILLS,CUTS,REP,fit,floor_counts,policy_all,exact_risk,synthesize
from utils import OUT,write_json,write_table
DIR=OUT/'synth'/'cross'
SEED=492110
N0=8
CASES=tuple(itertools.product(DELTA,BILLS,CUTS))
NZ=4*len(PROFILES)*len(CASES)*4
Z=NormalDist().inv_cdf(1.-.05/(2*NZ))

def graph_check():
    # All directed graphs without self-loops or reciprocated arcs on 4 labelled vertices.
    n=4
    p=[F(1,3),F(1,4),F(2,3),F(2,5)]
    support=[]
    for x in itertools.product([0,1],repeat=n):
        prob=math.prod(p[i] if v else 1-p[i] for i,v in enumerate(x))
        support.append((x,prob))
    checks=0
    for rules in itertools.product([-1,0,1],repeat=6):
        inputs=[[] for _ in p]
        for (i,j),r in zip(itertools.combinations(range(n),2),rules):
            if r<0:inputs[j].append(i)
            if r>0:inputs[i].append(j)
        mean=F(0);direct=F(0);formula=F(0)
        for x,prob in support:
            w=[F(1+sum(x[j] for j in uu),20) for uu in inputs]
            a=sum(w[i]*(x[i]-p[i]) for i in range(n))
            mean+=prob*a
            direct+=prob*a*a
            formula+=prob*sum(w[i]**2*p[i]*(1-p[i]) for i in range(n))
        assert mean==0 and direct==formula
        checks+=1
    # A reciprocal pair preserves zero bias but adds covariance; a loop adds bias.
    rec=F(0);base=F(0);bias=F(0)
    for x,y in itertools.product([-1,1],repeat=2):
        u,v=F(2+y,8),F(2+x,8)
        rec+=(u*x+v*y)**2/4;base+=(u**2+v**2)/4
        bias+=v*x/4
    assert rec-base==F(1,32) and bias==F(1,8)
    return dict(graphs=checks,states=len(support),reciprocal_error=str(rec-base),loop_bias=str(bias))

def directed_inputs(f,g):
    # Each of the 8 batches contains one independent observation per stratum.
    # Edges have circular distance 1,2 or 3. No pair can use one another.
    stats=[]
    for j in range(N0):
        ix=(j-np.arange(1,4))%N0
        assert j not in ix and all(j not in (h-np.arange(1,4))%N0 for h in ix)
        stats.append(fit(f[:,:,ix],g[:,:,ix])[3:])
    return tuple(np.stack(z,axis=1) for z in zip(*stats))

def fractions(c,x,M,full):
    vf,vr,s=x
    d=np.minimum(vr/s,c/(c+A)) if not full else np.broadcast_to(c/(c+A),s.shape)
    z1=P*np.sqrt((1-d)*s/A)
    z2=P*np.sqrt(d*s/c)
    price=z1@A+z2@c
    af=np.minimum(.98/N0,price[:,:,None]/(M*z1))
    ar=np.minimum(.98/N0,price[:,:,None]/(M*np.maximum(1.e-14,z2)))
    if full:
        assert np.max(abs(af-ar))<1.e-8
        ar=af
    return af,ar

def production(c,M,est,x,full):
    af,ar=fractions(c,x,M,full)
    beta=1.-af.sum(1)
    gamma=1.-ar.sum(1)
    assert min(beta.min(),gamma.min())>.01999
    vf,vr,s=est[3:]
    e,f=beta**2*vf,gamma**2*vr
    norm=np.maximum(e+f,1.e-12)
    k,m=floor_counts(c,M-N0*(A+c).sum(),P,e,f,norm,full)
    return af,ar,beta,gamma,k,m

def knowledge_floor(c,M,v,d,floor,full=False):
    # Lower bound for all allocation rules represented by the layerwise variance identity.
    # The iid Gaussian translation family gives a minimax interpretation too.
    L=A+c
    r=np.minimum(c/L,d) if not full else c/L
    k=P*np.sqrt(v*(1-r)/A)
    m=P*np.sqrt(v*r/c)
    def counts(t):return np.maximum(k*t,floor),np.maximum(m*t,floor)
    lo,hi=0.,M/(k@A+m@c)+1.
    for _ in range(58):
        mid=(lo+hi)*.5
        h,t=counts(mid)
        if h@A+t@c>M:hi=mid
        else:lo=mid
    h,t=counts(hi)
    assert np.min(h-t)>-1.e-7
    return (P**2*v)@((1-d)/h+d/t)

def evaluate(c,M,v,d,x):
    af,ar,beta,gamma,k,m=x
    w=P**2*v
    bill=N0*(A+c).sum()+k@A+m@c
    assert np.all(bill<=M+1.e-6)
    sf=(af**2).sum(1)+beta**2/k
    sr=(ar**2).sum(1)+gamma**2/m
    mse=((1.-d)*sf+d*sr)@w
    # Exact squared-weight decomposition including each pre-paid singleton.
    def excess(u,z,n):
        q=n+N0
        return ((u-1./q[:,None,:])**2).sum(1)+(z-n/q)**2/n
    imb=((1-d)*excess(af,beta,k)+d*excess(ar,gamma,m))@w
    count=((1-d)/(N0+k)+d/(N0+m))@w
    assert np.max(abs(mse-imb-count))<1.e-12
    return mse,bill,imb,count
def interval(row,key,x):
    z=x.mean()
    se=x.std(ddof=1)/np.sqrt(len(x))
    row.update({key:z,key+'_se':se,key+'_lo':z-Z*se,key+'_hi':z+Z*se})
def block(tag,noise,signs):
    timing=0.;data=[];risks=[];counts=[]
    old=None
    for d,B,cut in CASES:
        C,mu,v=params(tag,'G',noise,d)
        if d!=old:
            f,g=synthesize(noise,d,'G',signs)
            ts=time.perf_counter()
            est=fit(f,g)
            x=directed_inputs(f,g)
            timing+=time.perf_counter()-ts
            old=d
        M=B*(1.-cut/100.)
        t=time.perf_counter()
        a=production(C,M,est,x,False)
        z=production(C,M,est,x,True)
        timing+=time.perf_counter()-t
        N,bill,mis,fixed=evaluate(C,M,v,d,a)
        F0,b0,w0,r0=evaluate(C,M,v,d,z)
        lo=knowledge_floor(C,M,v,d,0)
        forced=knowledge_floor(C,M,v,d,N0)
        forced_next=knowledge_floor(C,M,v,d,N0+1)
        H=knowledge_floor(C,B,v,d,0,True)
        assert np.min(fixed)>=forced_next-1.e-10 and forced>=lo-1.e-10
        assert np.min(r0)>=H-1.e-10
        prev=policy_all(est,C,M,'predictable')
        earlier=exact_risk(C,M,v,d,prev)[0][:,1]
        row=dict(cost=tag,noise=noise,delta=d,baseline=B,cut=cut,budget=M,mean_charge=bill.mean(),
                  mean_complete=b0.mean(),target=H,mse=N.mean(),unconstrained=lo,forced=forced,forced_next=forced_next,
                  unrestricted_margin=1-lo/H,forced_margin=1-forced/H,forced_next_margin=1-forced_next/H,
                  weighting_loss=mis.mean()/H,allocation_loss=(fixed.mean()-forced_next)/H)
        interval(row,'margin',1-N/H)
        interval(row,'complete_margin',1-F0/H)
        interval(row,'vs_earlier',(earlier-N)/H)
        interval(row,'vs_matched',(F0-N)/H)
        data.append(row)
        counts.append(np.stack([a[-2],a[-1],z[-1]],1).astype('i4'))
        risks.append(np.stack([N,bill,mis,fixed,F0,b0,earlier],1))
    return data,np.stack(risks),np.stack(counts),timing

def main():
    DIR.mkdir(exist_ok=True,parents=True)
    test=graph_check()
    print('orthogonality check',test,flush=True)
    rng=np.random.default_rng(SEED)
    signs=rng.integers(0,2,(2,REP,5,N0,DIM),dtype='i1')
    file=DIR/'pilot.npz'
    if not file.exists():
        with file.open('xb') as h:np.savez_compressed(h,pilot=np.packbits(signs,axis=-1))
    with np.load(file) as f:assert np.array_equal(np.unpackbits(f['pilot'],axis=-1),signs)
    z=(2.*signs-1.)/np.sqrt(DIM)
    total=[];sec=0.
    for tag,noise in itertools.product('ABCD',PROFILES):
        path=DIR/f'{tag}_{noise}.npz'
        if path.exists():
            with np.load(path) as a:
                data=json.loads(str(a['summary']));t=float(a['sec'])
        else:
            data,risk,count,t=block(tag,noise,z)
            with path.open('xb') as h:
                np.savez_compressed(h,summary=json.dumps(data),raw=risk,counts=count,sec=t)
        print(tag,noise,round(t,2),flush=True)
        total.extend(data);sec+=t
    summaries=[]
    for tag,noise,d,B in itertools.product('ABCD',PROFILES,DELTA,BILLS):
        group=[a for a in total if (a['cost'],a['noise'],a['delta'],a['baseline'])==(tag,noise,d,B)]
        a=group[0]
        row={k:a[k] for k in ('cost','noise','delta','baseline','unrestricted_margin','forced_margin',
                'forced_next_margin','weighting_loss','allocation_loss','margin','margin_lo','margin_hi','vs_earlier','vs_matched')}
        for key in ('margin_lo','margin','margin_hi'):
            row[key+'_cut']=max((r['cut'] for r in group if r[key]>=0),default=None)
        summaries.append(row)
        if (tag,noise,d)==('D','H',.8):print(row)
    write_table(DIR/'all.csv',total)
    write_table(DIR/'matched.csv',summaries)
    write_json(DIR/'protocol.json',dict(seed=SEED,cases=CASES,graph=test,n=REP,intervals=NZ,z=Z,online_fit_pair_sec=sec,
           counts='case, replication, [nested k,m,complete k], group',
           raw='case, replication, [MSE contribution, bill, weight loss, count only, complete, complete bill, earlier]'))
if __name__=='__main__':main()
