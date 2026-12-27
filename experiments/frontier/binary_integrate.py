"""Evaluate the nonlinear losses after integrating rare, high-influence Y cells.
No data are returned to a learner. All choices are frozen at binary_lab.develop.
"""
from binary_read import *
from binary_tails import profiles,PLACE
from utils import table
from math import comb
THRESHOLD=1./32.
BLOCK=50000
ADJUST=PLACE/'report'
def pmf(u):
    a=np.zeros((10,32,32))
    v=u.ravel()
    for n in range(32):
        for k in range(n+1):a[:,n,k]=comb(n,k)*v**k*(1.-v)**(n-k)
    assert np.max(abs(a.sum(2)-1.))<2.e-14
    return a
def evaluate(theta,fit):
    entropy=nll(theta,theta)
    L=nll(theta,fit)-entropy
    return np.stack([L@P,L[...,-1],L@mask(theta),.5+np.sign(fit-.5)@((theta-.5)*P)],-1)
def head(theta,q,m,pick,half=False):
    a,b=HYPER[pick]
    shared=(q*m).sum(1)/m.sum(1)
    prob=(q*m+a+b*shared[:,None])/(m+2*a+b)
    assert prob.min()>1.e-7 and prob.max()<1.-1.e-7
    out=evaluate(theta,prob)
    if not half:return out
    return np.column_stack([out,(nll(theta,(q*m+.5)/(m+1.))-nll(theta,theta))@P])
def compute(pil,raw,arm,theta,u,pick,original,threshold=THRESHOLD):
    # flag depends only on paid allocations, never on Y.
    counts,infl=profiles(pil,raw,arm)
    flag=infl>threshold
    nc=counts*flag
    assert nc.max()<32
    terms=(nc+1).prod(1)
    ids=np.where(terms>1)[0]
    res=original.copy()
    stats=dict(affected=len(ids),transitions=int((terms-1).sum()),events=int(flag.sum()),max_error=0.)
    if not len(ids):return res,stats
    weights=pmf(u)
    n,x,m0,m1,y0,y1=np.moveaxis(raw[:,arm].astype(float),-1,0)
    old=np.stack([y0,y1],-1).reshape(len(n),10)
    keep=old*(~flag)
    den=m0+m1
    if arm in PILOT:
        ypil=(pil[...,2]+pil[...,3])/pil[...,0]
        den=den+pil[...,0]
    active=np.where(flag.any(0))[0]
    # Flatten heterogeneous mixed-radix enumeration. Split any one huge combination in subblocks.
    cs=np.cumsum(terms[ids],dtype=np.int64)
    offset=np.r_[0,cs[:-1]]
    total=np.zeros((len(ids),res.shape[1]))
    probs=np.zeros(len(ids))
    for beg in range(0,cs[-1],BLOCK):
        aa=np.arange(beg,min(beg+BLOCK,cs[-1]),dtype=np.int64)
        a=np.searchsorted(cs,aa,side='right')
        code=aa-offset[a]
        ii=ids[a]
        y=keep[ii]
        prob=np.ones(len(ii))
        for k in active:
            h=nc[ii,k]
            code,idx=np.divmod(code,h+1)
            y[:,k]+=idx
            prob*=weights[k,h,idx]
        assert not code.any()
        q=((n[ii]-x[ii])*y[:,0::2]/np.maximum(1.,m0[ii])+x[ii]*y[:,1::2]/np.maximum(1.,m1[ii]))/n[ii]
        if arm in PILOT:q=(1.-PAID)*q+PAID*ypil[ii]
        out=head(theta,q,den[ii],pick,True)
        cuts=np.r_[0,1+np.where(np.diff(a)!=0)[0]]
        total[a[cuts]]+=np.add.reduceat(prob[:,None]*out,cuts,axis=0)
        probs[a[cuts]]+=np.add.reduceat(prob,cuts)
    err=np.max(abs(probs-1.))
    assert err<5.e-12
    stats['max_error']=err
    res[ids]=total/probs[:,None]
    assert np.isfinite(res).all()
    return res,stats
def brute():
    # independent direct enumeration over 2x2x2 cells, including cross-head shrinkage
    import itertools
    rng=np.random.default_rng(911240)
    dif=0.
    for c in (0,24,49,55,82,94):
        price,th,z,u=setting(c)
        pil,raw=generate(c,100,3,rng)
        for j in STRAT:
            val=raw.copy()
            # Full support. Three cells with small label counts, arbitrary incumbents.
            for i in range(3):val[:,j,i]=[80,40,32,2,16,1]
            val[:,j,3:]=[80,40,32,32,16,16]
            q,n=estimate(pil,val)
            for pick in (0,8,11):
                old=head(th,q[:,j],n[:,j],pick,True)
                got,stats=compute(pil,val,j,th,u,pick,old)
                assert stats['transitions']==3*(27-1)
                true=np.zeros_like(old)
                for idx in itertools.product(range(3),repeat=3):
                    v=val.copy();prob=1.
                    for i,k in enumerate(idx):
                        v[:,j,i,5]=k
                        p=u[i,1]
                        prob*=comb(2,k)*p**k*(1-p)**(2-k)
                    a,b=estimate(pil,v)
                    true+=prob*head(th,a[:,j],b[:,j],pick,True)
                dif=max(dif,np.max(abs(got-true)))
    assert dif<1.e-12
    print('direct enumeration',dif)
def source():
    scripts=[ROOT/k for k in ('binary_integrate.py','binary_tails.py','binary_read.py','binary_lab.py','docs/稀有标签复核约定.md')]
    scripts.extend([HERE/'lock.json',DIR/'verified.json',PLACE/'precheck.csv'])
    return {k.relative_to(ROOT).as_posix():hash_of(k) for k in scripts}
def integrate():
    doc=read_json(HERE/'lock.json')
    assert doc['inputs']==inputs()
    audit=read_json(DIR/'verified.json')
    check={(int(r['case']),r['arm']):r for r in table(PLACE/'precheck.csv') if float(r['threshold'])==THRESHOLD}
    dest=PLACE/'conditional'
    dest.mkdir(exist_ok=True)
    lock=PLACE/'integration_inputs.json'
    if not lock.exists():write_json(lock,source())
    assert read_json(lock)==source()
    start=time.perf_counter()
    for c in range(len(CASES)):
        dst=dest/f'{c:03d}.npz'
        if dst.exists():
            with np.load(dst) as q:assert q['adjusted'].shape==(sum(map(reps,GRID)),len(STRAT),5)
            continue
        p=HERE/'confirm'/f'{c:03d}.npz'
        assert audit['inputs'][str(c)]==hash_of(p)
        with np.load(p) as data:pil,raw=data['pil'],data['raw']
        price,t,z,u=setting(c)
        q,n=estimate(pil,raw)
        picks=doc['picks'][c]
        adjusted=[];data_out=[];q0=[]
        for j in STRAT:
            orig=head(t,q[:,j],n[:,j],picks[j],True)
            adj,stats=compute(pil,raw,j,t,u,picks[j],orig)
            rr=check[c,ARMS[j]]
            assert stats['affected']==int(rr['flagged']) and stats['transitions']==int(rr['terms'])
            adjusted.append(adj)
            q0.append(orig.mean(0))
            data_out.append(list(stats.values()))
        save_npz(dst,adjusted=np.stack(adjusted,1),before=np.stack(q0),stats=np.array(data_out),keys=list(stats),arms=STRAT)
        print(c,'terms',int(np.sum(np.array(data_out)[:,1])),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    {'test':brute,'run':integrate}[sys.argv[1]]()
