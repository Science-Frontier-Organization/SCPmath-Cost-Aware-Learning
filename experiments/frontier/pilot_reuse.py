"""Independent, paid, predictable pilot recycling. The fitting code uses no population answers."""
import numpy as np, itertools, time, json,math
from statistics import NormalDist
from synthetic import P,A,DIM,DELTA,params,PROFILES,BUDGET
from utils import OUT,write_table,write_json
DIR=OUT/'synth'/'reuse'
SEED=492091
REP=2048
SIZES=(2,6)
BILLS=(BUDGET,BUDGET*4)
CUTS=(0,1,2,3,5,10,20,40)
LABELS=('predictable','metadata','discard')
MATRIX=tuple((d,b,s,c) for d in DELTA for b in BILLS for s in LABELS for c in (CUTS if s==LABELS[0] else (0,)))
CASES=4*5*len(MATRIX)
Z=NormalDist().inv_cdf(1-.05/(2*CASES*4))

def raw_signs():
    shape=(2,REP,5,sum(SIZES),DIM)
    s=np.random.default_rng(SEED).integers(0,2,shape,dtype=np.int8)
    return s
def synthesize(noise,delta,signal,signs):
    _,mu,v=params('A',signal,noise,delta)
    u=signs[0]*np.sqrt((1-delta)*v[None,:,None,None])
    y=signs[1]*np.sqrt(delta*v[None,:,None,None])
    f=.6*mu[None,:,None,:]+u
    g=mu[None,:,None,:]+u+y
    return f,g
def sample_variance(a):return np.var(a,axis=2,ddof=1).sum(-1)
def fit(f,g):
    out=[]
    for k in (SIZES[0],sum(SIZES)):
        vf=sample_variance(f[:,:,:k])
        vr=sample_variance(g[:,:,:k]-f[:,:,:k])
        s=vf+vr
        # Only a positive empirical floor for exceptional zero-variation pilots.
        v=np.maximum(s,np.maximum(1.e-14,.0001*(s@P))[:,None])
        out.extend([vf,vr,v])
    return out

def precommit(c,M,policy,early):
    # early is an estimate of the complete variance obtained only from the first 2.
    L=A+c
    ref=M*P/(np.sqrt(L)*(P@np.sqrt(L)))
    a0=np.broadcast_to(np.minimum(.95,SIZES[0]/ref),early.shape)
    if policy=='discard':return np.zeros_like(early),np.zeros_like(early)
    if policy=='metadata':
        tot=np.broadcast_to(np.minimum(.95,sum(SIZES)/ref),early.shape)
        return tot*SIZES[0]/sum(SIZES),tot*SIZES[1]/sum(SIZES)
    mass=P*(1.-a0)
    quota=mass*np.sqrt(early/L)
    n=(M-SIZES[0]*L.sum())*quota/(quota@L)[:,None]
    a1=(1.-a0)*np.minimum(.95,SIZES[1]/n)
    return a0,a1

def floor_counts(c,M,p,vf,vr,s,only_full=False):
    # Start at the estimated continuous solution. Round expensive groups first,
    # then reallocate the unused budget proportionally among the remaining groups.
    L=c+A
    rho=vr/np.maximum(s,1.e-15)
    if only_full:rho=np.ones_like(s)
    x=np.minimum(rho,c/L)
    u=p*np.sqrt((1-x)*s/A)
    v=p*np.sqrt(x*s/c)
    pooled=rho>=c/L
    u[pooled]=v[pooled]=(p*np.sqrt(s/L))[pooled]
    # Work from high prices to low. Positive observations in both phases for each stratum.
    k=np.zeros_like(v,dtype='i8');m=k.copy()
    cash=np.full(len(u),M)
    assert np.all(np.diff(c)>=0) and np.all(u>0.)
    for j in range(4,-1,-1):
        t=slice(None,j+1)
        first=u[:,t];last=v[:,t]
        prices1=A[t];prices2=c[t]
        level=cash/(first@prices1+last@prices2)
        for loop in range(2*(j+1)+1):
            a=first*level[:,None]<1
            b=last*level[:,None]<1
            if not (a.any() or b.any()):break
            left=cash-a@prices1-b@prices2
            z=left/((first*~a)@prices1+(last*~b)@prices2)
            if np.max(abs(z-level)/np.maximum(1.,level))<1.e-12:
                level=z;break
            level=z
        k[:,j]=np.maximum(1,np.floor(u[:,j]*level+1.e-10))
        m[:,j]=np.maximum(1,np.floor(v[:,j]*level+1.e-10))
        cash-=A[j]*k[:,j]+c[j]*m[:,j]
    assert np.all(k>=m) and m.min()>=1 and cash.min()>=-1.e-6 and cash.max()<=L[0]+1.e-6
    if only_full:assert np.array_equal(k,m)
    return k,m

def policy_all(est,c,M,name):
    # This allocation is valid for the independent-increment family specified ex ante.
    a0,a1=precommit(c,M,name,est[2])
    free=M-sum(SIZES)*(A+c).sum()
    beta=1.-a0-a1
    assert beta.min()>0 and (a0>=0).all() and (a1>=0).all()
    k0,_=floor_counts(c,free,beta*P,*est[3:],True)
    k,m=floor_counts(c,free,beta*P,*est[3:],False)
    return a0,a1,k0,k,m

def exact_risk(c,M,v,delta,x):
    a0,a1,k0,k,m=x
    b=1.-a0-a1
    L=A+c
    charge=sum(SIZES)*L.sum()
    actual0=charge+k0@L
    actual=charge+k@A+m@c
    assert max(actual.max(),actual0.max())<=M+1.e-6
    weight=P*P*v
    paid=(a0*a0/SIZES[0]+a1*a1/SIZES[1])@weight
    full=paid+(b*b/k0)@weight
    sub=paid+(b*b*((1-delta)/k+delta/m))@weight
    h=P@np.sqrt(v*L)
    d=np.minimum(delta,c/L)
    eta1=P*np.sqrt(v*(1-d)*A)
    eta2=P*np.sqrt(v*d*c)
    h1=(eta1+eta2).sum()
    H=h*h
    H1=h1*h1
    # Pearson decomposition with a separate atom of zero target for unused budget.
    chi=(M-actual)/M
    for a,i,j in [(a0,SIZES[0],SIZES[0]),(a1,SIZES[1],SIZES[1]),(b,k,m)]:
        for eta,price,n in [(eta1,A,i),(eta2,c,j)]:
            pi=price*n/M
            chi=chi+np.sum((eta*a/h1-pi)**2/pi,axis=1)
    regret=(b*b*(1/m-1/k))@(weight*(delta-d))
    slack=regret*M/H1
    err=abs(sub*M/H1-(1.+chi+slack)).max()
    assert err<1.e-10 and np.all(full>=H/M-1.e-12)
    return np.column_stack([full,sub,actual0,actual,chi,slack,paid]),H,H1,err
def interval(x):
    mean=x.mean()
    se=x.std(ddof=1)/np.sqrt(len(x))
    return float(mean),float(se),float(mean-Z*se),float(mean+Z*se)

def cases(signs,tag,noise):
    items=[];saved=[];actions=[]
    passed=0.
    old=None
    for d,B,name,cut in MATRIX:
        C,mu,v=params(tag,'G',noise,d)
        if old!=d:
            f,g=synthesize(noise,d,'G',signs)
            est=fit(f,g)
            old=d
        M=B*(1-cut/100.)
        x=policy_all(est,C,M,name)
        raw,H,H1,err=exact_risk(C,M,v,d,x)
        passed=max(passed,err)
        full,sub,bill0,bill,chi,slack,paid=raw.T
        x0=1.-full*B/H
        xt=1.-sub*B/H
        # Positive means that the cheaper design already meets the target.
        row=dict(cost=tag,noise=noise,delta=d,baseline=B,policy=name,cut=cut,
                 budget=M,pilot_cost=sum(SIZES)*(A+C).sum(),pilot_fraction=sum(SIZES)*(A+C).sum()/M,
                 mean_bill=bill.mean(),mean_complete_bill=bill0.mean(),MSE=sub.mean(),MSE_complete=full.mean(),
                 oracle_ratio=H1/H,oracle_target=H/B,mean_chisq=chi.mean(),mean_pool=slack.mean(),
                 pilot_MSE=paid.mean(),paired_save=1-sub.mean()/full.mean())
        for key,series in [('margin',xt),('complete_margin',x0),('paired_diff',(full-sub)*B/H),
                           ('chi',chi)]:
            for suffix,u in zip(['mean','se','lo','hi'],interval(series)):row[f'{key}_{suffix}']=u
        items.append(row)
        saved.append(raw)
        actions.append(np.stack(x[2:],1).astype('i4'))
    return items,np.stack(saved),np.stack(actions),passed
def diagnose(signs):
    err=0.
    for delta in DELTA:
        for noise in PROFILES:
            y=signs[:,:20]
            orig=fit(*synthesize(noise,delta,'G',y))
            for signal in PROFILES:
                val=fit(*synthesize(noise,delta,signal,y))
                err=max(err,float(np.max(abs(np.array(val)-orig))))
    assert err<1.e-9
    return err
def main():
    DIR.mkdir(exist_ok=True,parents=True)
    r=raw_signs()
    bits=DIR/'pilot_signs.npz'
    if not bits.exists():
        with bits.open('xb') as h:np.savez_compressed(h,signs=np.packbits(r,axis=-1),shape=r.shape)
    with np.load(bits) as a:assert np.array_equal(r,np.unpackbits(a['signs'],axis=-1))
    z=(2.*r-1)/np.sqrt(DIM)
    drift=diagnose(z)
    t=time.perf_counter()
    rows=[];err=0.
    for tag,noise in itertools.product('ABCD',PROFILES):
        f=DIR/f'{tag}_{noise}.npz'
        if f.exists():
            with np.load(f) as a:
                rows.extend(json.loads(str(a['summary'])))
                err=max(err,float(a['error']))
        else:
            items,raw,decisions,de=cases(z,tag,noise)
            with f.open('xb') as h:
                np.savez_compressed(h,summary=json.dumps(items),raw=raw,counts=decisions,error=de)
            rows.extend(items)
            err=max(err,de)
        print(tag,noise,len(rows),round(time.perf_counter()-t,2),flush=True)
    assert len(rows)==CASES
    write_table(DIR/'results.csv',rows)
    valid=[]
    for tag,noise,d,B in itertools.product('ABCD',PROFILES,DELTA,BILLS):
        q=[r for r in rows if (r['cost'],r['noise'],r['delta'],r['baseline'],r['policy'])==(tag,noise,d,B,LABELS[0])]
        center=q[0]
        r=dict(cost=tag,noise=noise,delta=d,baseline=B,oracle_limit=1-center['oracle_ratio'],
               nominal=center['margin_mean'],low=center['margin_lo'],high=center['margin_hi'])
        for mode in ['lo','mean','hi']:
            r[mode]=max([u['cut'] for u in q if u[f'margin_{mode}']>=0],default=None)
        valid.append(r)
        if noise=='G' and d==.8:print(r)
    write_table(DIR/'matched.csv',valid)
    write_json(DIR/'protocol.json',dict(n=REP,seed=SEED,stages=SIZES,matrix=MATRIX,intervals=4*CASES,
               z=Z,translation_error=drift,decomposition_error=err,mean_family='all translations, generated at G',
               raw='condition contributions for full,nested,charge_full,charge_nested,chisq,pooling_penalty,pilot_MSE',
               counts='case, rep, [complete k,nested k,nested m], group. Predictable weights reconstructed from signs.'))
if __name__=='__main__':main()
