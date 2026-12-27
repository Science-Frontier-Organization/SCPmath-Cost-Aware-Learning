"""Explain finite-budget departures from the tree decision bound. No new training or tuning."""
from binary_read import *
from utils import table
from binary_moments import exact
KEEP=('full','full_pilot','residual','active','shared','oracle')
LABELS=('limit','pilot','pilot_floor','start_finish','realized_x','integer','assigned','observed_quadratic','half_kl','tuned_kl')

def safe(a,x):
    y=np.divide(a,x,out=np.zeros_like(a,float),where=x>0)
    return np.where((x<=0)&(a>1.e-24),np.inf,y)
def conditional_opt(n,k,m,d,x1=None):
    # k known/predicted count of X=1; d[...,h] conditional variance normalized by marginal.
    x=n-k
    u=x*np.sqrt(d[:,0])
    v=k*np.sqrt(d[:,1])
    q1=v*m/(u+v)
    low=np.maximum(0.,m-x)
    high=np.minimum(m,k)
    a=(x/n)**2*d[:,0];b=(k/n)**2*d[:,1]
    def obj(z):return safe(a,m-z)+safe(b,z)
    best=np.clip(q1,low,high)
    cont=obj(best)
    if x1 is None:return cont
    lo=np.maximum(k>0,m-x)
    hi=np.minimum(m-(x>0),k)
    assert (x1>=lo).all() and (x1<=hi).all()
    point=np.clip(q1,lo,hi)
    val=np.minimum(obj(np.floor(point)),obj(np.ceil(point)))
    actual=obj(x1)
    assert np.all(cont<=val+1.e-12) and np.all(val<=actual+1.e-12)
    return cont,val,actual

def parts(case,pick,lookup):
    c,th,z,u=setting(case)
    a,pi,d=info(z,u)
    vx=z*(1.-z)
    vy=th*(1.-th)
    r=moment(z,u)[2]
    beta=u[:,1]-u[:,0]
    base=nll(th,th)
    vals=theory(case)
    J=vals['complete']
    with np.load(HERE/'confirm'/f'{case:03d}.npz') as data:
        a0=sum(reps(t) for t in GRID if t<100)
        s=slice(a0,a0+reps(100))
        pil,raw=data['pil'][s],data['raw'][s]
    q,m=estimate(pil,raw)
    head=smooth(q,m,pick)
    half=smooth(q,m,[0]*len(ARMS))
    cb=fitpilot(pil)[2]
    rows=[];contexts=[]
    for method in KEEP:
        j=ARMS.index(method)
        n,x,m0,m1,*_=np.moveaxis(raw[:,j].astype(float),-1,0)
        k=m0+m1
        f=PAID if j in PILOT else 0.
        h=pil[0,:,0].astype(float)
        lim=vals['selective' if j in STRAT else ('nonselective' if method=='residual' else 'complete')]
        mix=f*J+(1.-f)*lim
        remaining=M-float(h@(HALF+c))*(f>0)
        first=f**2/h
        c0=M*.5*(first@P)+M/remaining*(1.-f)**2*lim
        assert c0+1.e-10>=mix>=lim-1.e-10
        if j in STRAT:
            plan=a/n+conditional_opt(n,n*z,k,d)
            frac,integer,assigned=conditional_opt(n,x,k,d,m1)
            frac+=a/n;integer+=a/n;assigned+=a/n
        else:
            plan=a/n+(1.-a)/k
            frac=integer=plan
            assigned=plan if j!=7 else plan+(cb-beta)**2*(vx/vy)*(1./k-1./n)
        def val(w):return .5*M*(first+(1.-f)**2*w)
        actual=np.stack([val(plan),val(frac),val(integer),val(assigned),
           .5*M*(q[:,j]-th)**2/vy,M*(nll(th,half[:,j])-base),M*(nll(th,head[:,j])-base)],-1)
        assert np.isfinite(actual).all()
        unit=actual.mean(0)
        sums=np.einsum('ijk,j->ik',actual,P)
        assert sums[:,0].min()>=c0-1.e-9
        check=float(lookup[case,method]['kl'])*M
        ladder=np.r_[lim,mix,c0,P@unit]
        assert abs(check-ladder[-1])<1.e-8
        dif=sums[:,4]-sums[:,3]
        gap=sums[:,1]-sums[:,0]
        mb,s2,v4=exact(pil,raw,j,th,u,cb)
        scale=.5*M*P/vy
        conditional=(mb*mb+s2)@scale
        rv=conditional-sums[:,3]
        integrated_se=np.sqrt((np.mean(v4@(scale**2))+rv.var(ddof=1))/len(dif))
        conditional_se=rv.std(ddof=1)/np.sqrt(len(rv))
        assert abs(rv.mean())<8.*conditional_se+1.e-9,(case,method,rv.mean(),conditional_se)
        assert abs(dif.mean())<8.*integrated_se+1.e-9,(case,method,dif.mean(),integrated_se)
        assert gap.mean()>=-8.*gap.std(ddof=1)/np.sqrt(len(dif))-1.e-9
        row=dict(**rowkey(case,100,method),complete=J,**dict(zip(LABELS,ladder)))
        row.update({f'cost_{k}':v for k,v in zip(LABELS[1:],np.diff(ladder))})
        row.update(pilot_billed=M-remaining,gap_se=gap.std(ddof=1)/np.sqrt(len(gap)),quadratic_check_se=dif.std(ddof=1)/np.sqrt(len(dif)))
        row.update(conditional_quadratic=conditional.mean(),conditional_gap=rv.mean(),conditional_se=conditional_se,
                   integrated_se=integrated_se,empirical_failure=int(abs(dif.mean())>=8.*row['quadratic_check_se']+1.e-9))
        rows.append(row)
        for ix in range(5):
            contexts.append(dict(**rowkey(case,100,method),i=ix,p=P[ix],n=n[:,ix].mean(),m=k[:,ix].mean(),**dict(zip(LABELS[3:],unit[ix]))))
    return rows,contexts
def run():
    picks=read_json(HERE/'lock.json')['picks']
    lookup={(int(s['case']),s['method']):s for s in table(DIR/'summary.csv') if s['level']=='100'}
    stats=[];by=[]
    start=time.perf_counter()
    for i in range(100):
        a,b=parts(i,picks[i],lookup)
        stats+=a;by+=b
        if i%10==9:print(i,round(time.perf_counter()-start,2),flush=True)
    write_table(DIR/'ladder.csv',stats);write_table(DIR/'ladder_context.csv',by)
    r=[]
    for s,ids in SETS.items():
        if len(ids)==1:continue
        for m in KEEP:
            subset=[v for v in stats if v['method']==m and v['case'] in ids]
            assert len(subset)==len(ids)
            calc={k:np.mean([v[k] for v in subset]) for k in ('complete',*LABELS)}
            r.append(dict(panel=s,arm=m,**calc))
            if m=='active':print(s,np.round(list(calc.values()),3))
    write_table(DIR/'ladder_group.csv',r)
if __name__=='__main__':run()
