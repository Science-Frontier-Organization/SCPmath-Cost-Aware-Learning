"""Independent stress test of two low-overhead remedies for covariate-specific thin tails."""
import binary_lab as bl
from binary_lab import P,M,ARMS,PILOT,STRAT,HYPER,CASES,ROOT,OUT,nll,read_json,hash_of,write_json,write_table,save_npz,np,sys,time
from utils import table
GUARD=911243
BUDGETS=('base','heterogeneous','oneside')
SCENES=tuple((s,i) for s in BUDGETS for i,c in enumerate(CASES) if s!='heterogeneous' or c[-1]>0)
NAMES=(*ARMS,'guard','local')
NCONFIRM=8192
HERE=OUT/'quality'/'guard'
FORMAL=HERE/'confirm'
DEVELOP=HERE/'dev'
def setting(idx):
    scenario,case=SCENES[idx]
    c,t,z,u=bl.setting(case)
    r=CASES[case][-1]
    if scenario=='oneside':
        z=1./(1.+(1.-t)/t*np.exp(-.2))
        u=bl.conditional(t,z,r)
    elif scenario=='heterogeneous':
        r=r*np.array([1.,.35,1.,.35,0.])
        u=bl.conditional(t,z,r)
    th,b,rho=bl.moment(z,u)
    assert np.max(abs(t-th))<1.e-11 and np.max(abs(rho-r))<1.e-11
    return c,t,z,u
def scene(idx):
    s,i=SCENES[idx];c,sig,r=CASES[i]
    return dict(index=idx,scenario=s,case=i,price=c,signal=sig,r=r)
def defend(n,x,k,proposal):
    # integer-only bounds. Every present stratum gets at least one label.
    lo=np.maximum((x*k+2*n-1)//(2*n),k-(n-x))
    hi=np.minimum(k-((n-x)*k+2*n-1)//(2*n),x)
    assert (lo<=hi).all()
    return np.clip(proposal,lo,hi)
def generate(idx,R,rng):
    c,t,z,u=setting(idx)
    pil=bl.pilot(c,z,u,M,R,rng)
    n,m,profiles=bl.prefix(c,pil,M,z,u)
    n=n[:,[*range(11),9,9]]
    m=m[:,[*range(11),9,9]]
    x,y=np.split(bl.stream(rng,np.concatenate([n,m],1),z),2,axis=1)
    for j in STRAT:y[:,j]=bl.neyman(n[:,j],x[:,j],m[:,j],profiles[j])
    y[:,11]=defend(n[:,11],x[:,11],m[:,11],y[:,9])
    y[:,12]=bl.neyman(n[:,12],x[:,12],m[:,12],profiles[8])
    m0=m-y
    y0=bl.stream(rng,m0,u[:,0])
    y1=bl.stream(rng,y,u[:,1])
    assert np.all(m0<=n-x) and np.all(y<=x) and np.all((y0<=m0)&(y1<=y))
    raw=np.stack([n,x,m0,y,y0,y1],-1)
    assert min(raw.min(),pil.min())>=0 and max(raw.max(),pil.max())<65536
    return pil.astype(np.uint16),raw.astype(np.uint16)
def bridge(raw,j):
    if j<len(ARMS):return raw[:,:len(ARMS)],j
    # Adapter for the exact same estimator used by shared; only the observed label counts change.
    v=raw[:,:10].copy()
    v[:,9]=raw[:,j]
    return v,9
def verify_and_price(pil,raw,c):
    assert raw.shape[1:]==(13,5,6) and pil.shape[1:]==(5,4)
    n,x,b,a,y0,y1=np.moveaxis(raw.astype('i4'),-1,0)
    m=b+a
    assert np.all((b<=n-x)&(a<=x)&(y0<=b)&(y1<=a))
    assert np.array_equal(raw[:,4],raw[:,5])
    for j in (11,12):
        assert np.array_equal(raw[:,9,:,:2],raw[:,j,:,:2])
        assert np.array_equal(m[:,9],m[:,j])
    z,u,beta,us=bl.fitpilot(pil)
    for j,U in [(8,u),(9,us),(12,u)]:
        assert np.array_equal(a[:,j],bl.neyman(n[:,j],x[:,j],m[:,j],U))
    assert np.array_equal(a[:,11],defend(n[:,9],x[:,9],m[:,9],a[:,9]))
    for q,y in ((x[:,11],a[:,11]),(n[:,11]-x[:,11],b[:,11])):
        assert (2*n[:,11]*y>=m[:,11]*q).all()
    work=bl.bill(c,pil,raw[:,:11])
    assert np.max(work-M)<1.e-7
    return work[:,[*range(11),9,9]]
def estimate(pil,raw):
    q,m=bl.estimate(pil,raw[:,:11])
    qt=[q];mt=[m]
    for j in (11,12):
        n,x,m0,m1,y0,y1=np.moveaxis(raw[:,j].astype(float),-1,0)
        w=((n-x)*y0/np.maximum(1.,m0)+x*y1/np.maximum(1.,m1))/n
        w=.9*w+.1*((pil[...,2]+pil[...,3])/pil[...,0])
        qt.append(w[:,None]);mt.append((m0+m1+pil[...,0])[:,None])
    return np.concatenate(qt,1),np.concatenate(mt,1)
def inputs():
    paths=[ROOT/s for s in ('docs/保险名额约定.md','binary_guard.py','binary_guard_report.py','binary_lab.py',
               'binary_read.py','binary_tails.py','binary_integrate.py','binary_moments.py')]
    return {p.relative_to(ROOT).as_posix():hash_of(p) for p in paths}
def test():
    # exhaustive feasibility for all binary splits with 2 <= m <= n through n=200.
    count=0
    for n in range(2,201):
        k,x=np.mgrid[2:n+1,0:n+1]
        lo=defend(n,x,k,0);hi=defend(n,x,k,k)
        assert (2*n*lo>=x*k).all() and (2*n*(k-hi)>=(n-x)*k).all()
        assert (lo>=0).all() and (hi<=x).all() and (k-lo<=n-x).all()
        count+=lo.size
    for idx in range(len(SCENES)):
        rng=np.random.default_rng([GUARD,0,idx])
        pil,raw=generate(idx,32,rng)
        c=setting(idx)[0]
        verify_and_price(pil,raw,c)
        q,m=estimate(pil,raw)
        for j in (11,12):
            rr=raw[:,:11].copy();rr[:,9]=raw[:,j]
            a,b=bl.estimate(pil,rr)
            assert np.array_equal(a[:,9],q[:,j]) and np.array_equal(b[:,9],m[:,j])
    print('defence test',count,len(SCENES))
def develop():
    rows=[];picks=[];menus=[]
    for idx in range(len(SCENES)):
        c,t,z,u=setting(idx)
        rng=np.random.default_rng([GUARD,1,idx])
        pil,raw=generate(idx,256,rng)
        work=verify_and_price(pil,raw,c)
        y=np.random.default_rng([GUARD,2,idx]).binomial(np.rint(P*bl.VALID).astype(int),t,size=(len(pil),5))
        validation=(y/(P*bl.VALID))[:,None,:]
        q,m=estimate(pil,raw)
        d=np.stack([(nll(validation,bl.smooth(q,m,[h]*len(NAMES)))@P).mean(0) for h in range(len(HYPER))],1)
        choice=np.argmin(d,1)
        picks.append(choice.tolist())
        scores=d.min(1)
        sales={k:min(pool,key=lambda j:scores[j]) for k,pool in
              [('regular',range(7)),('prior',(7,8,9)),('hedged',(11,12)),('all_adaptive',(7,8,9,11,12))]}
        menus.append(sales)
        for j,name in enumerate(NAMES):
            for k,(a,b) in enumerate(HYPER):
                rows.append(dict(**scene(idx),arm=name,menu=k,a=a,b=b,loss=d[j,k],selected=int(choice[j]==k),
                        charge=work[:,j].sum(),valid_shared=bl.VALID*len(pil)*10))
        save_npz(DEVELOP/f'{idx:03d}.npz',pil=pil,raw=raw,valid=y)
        if idx%40==39:print('dev',idx,flush=True)
    write_table(HERE/'hyper.csv',rows)
    write_json(HERE/'lock.json',dict(scenarios=SCENES,seed=GUARD,n=NCONFIRM,inputs=inputs(),
               source=hash_of(HERE/'hyper.csv'),picks=picks,menus=menus,arms=NAMES))
def locked():
    doc=read_json(HERE/'lock.json')
    assert doc['inputs']==inputs() and doc['source']==hash_of(HERE/'hyper.csv')
    return doc
def draw(idx,b):
    return generate(idx,1024,np.random.default_rng([GUARD,3,idx,b]))
def confirm():
    locked()
    start=time.perf_counter()
    for idx in range(len(SCENES)):
        dest=FORMAL/f'{idx:03d}.npz'
        if dest.exists():
            with np.load(dest) as z:assert len(z['raw'])==NCONFIRM
            continue
        a,b=map(np.concatenate,zip(*(draw(idx,j) for j in range(NCONFIRM//1024))))
        verify_and_price(a,b,setting(idx)[0])
        save_npz(dest,pil=a,raw=b)
        if idx%5==4:print('confirm',idx,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    {'test':test,'develop':develop,'confirm':confirm}[sys.argv[1]]()
