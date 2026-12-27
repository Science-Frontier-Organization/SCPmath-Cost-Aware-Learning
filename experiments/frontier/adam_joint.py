"""Two constraints on one update. Enumerate first cuts and solve the second cut in the dual.
This script scores empirical choices and never supplies truth to the optimizer.
"""
import itertools,argparse,json
import numpy as np
from utils import hash_of,table,write_json,read_json,write_table,OUT,ROOT
from stats_pair import critical
HERE=OUT/'causal'/'effects'/'adam'/'full'/'corrected'
SPEC=ROOT/'docs'/'方向双约束约定.md'
DEST=HERE/'joint'
SEED=911226
B=6000

def solve(x,y,c):
    """min c @ p s.t. p in simplex, x @ p <=0, y @ p <=0.
    Return primal weights plus a numerical lower certificate from the price of y.
    """
    x,y,c=map(np.asarray,(x,y,c))
    ok=np.where(x<=0.)[0];bad=np.where(x>0.)[0]
    if not len(ok):return None
    early=np.repeat(np.where(x<0.)[0],len(bad))
    end=np.tile(bad,np.sum(x<0.))
    a=np.r_[ok,early];b=np.r_[ok,end]
    t=np.r_[np.ones(len(ok)),x[end]/(x[end]-x[early])]
    C=t*c[a]+(1-t)*c[b]
    H=t*y[a]+(1-t)*y[b]
    bh=H.min()
    if bh>0.:return None
    k=np.argmin(C)
    if H[k]<=0.:pairs=[(k,1.)];lam=0.
    else:
        v=np.argmin(H)
        lam=max(1.,float((C[v]-C[k])/H[k])+1.)
        lo=0.;hi=lam
        h=np.argmin(C+hi*H)
        while H[h]>0.:
            hi*=2.
            h=np.argmin(C+hi*H)
            assert hi<1.e24
        for _ in range(60):
            lam=.5*(lo+hi)
            q=np.argmin(C+lam*H)
            if H[q]>0.:lo=lam;k=q
            else:hi=lam;h=q
        assert H[h]<=0.<H[k]
        w=-H[h]/(H[k]-H[h])
        pairs=[(k,w),(h,1.-w)]
    p=np.zeros(len(c))
    for m,s in pairs:
        p[a[m]]+=s*t[m];p[b[m]]+=s*(1.-t[m])
    price=c@p
    dual=np.min(C+lam*H)
    gap=price-dual
    assert abs(p.sum()-1.)<1.e-10 and p.min()>=0. and x@p<1.e-9 and y@p<1.e-9
    assert abs(gap)<1.e-7*max(1.,price),(price,dual,lam)
    # Construct omitted x multiplier to give a certificate directly on input controls.
    q=c+lam*y
    lower=np.max((dual-q[bad])/x[bad],initial=0.)
    gap2=price-np.min(q+lower*x)
    assert lower>=0. and abs(gap2)<1.e-6*max(1.,price),(gap2,lower,lam,price)
    return dict(price=price,dual=dual,lp_gap=max(abs(gap),abs(gap2)),x=x@p,y=y@p,mult_x=lower,mult_y=lam,
        support=np.where(p>1.e-12)[0],weights=p[p>1.e-12])

def brute(x,y,c):
    best=np.inf;count=0
    for k in (1,2,3):
        for rows in itertools.combinations([x,y],k-1):
            for ids in itertools.combinations(range(len(c)),k):
                I=np.array(ids)
                v=np.vstack([np.ones(k)]+[a[I] for a in rows])
                if abs(np.linalg.det(v))<1.e-12:continue
                sol=np.linalg.solve(v,np.eye(k)[0])
                if min(sol)<-1.e-11 or max(sol@x[I],sol@y[I])>1.e-11:continue
                best=min(best,float(sol@c[I]));count+=1
    return best,count

def smoke():
    r=np.random.default_rng(911227);counts=0;err=0.;empty=0
    for j in range(660):
        u=int(r.integers(1,9))
        x,y=r.normal(size=(2,u)) if j%3 else r.integers(-2,3,(2,u)).astype(float)
        c=np.exp(r.normal(size=u))
        if j%4==0:c[0]=0.
        p=solve(x,y,c)
        chk,n=brute(x,y,c)
        counts+=n
        if p is None:
            assert not np.isfinite(chk)
            empty+=1
        else:
            assert abs(chk-p['price'])<1.e-8
            err=max(err,abs(chk-p['price']),p['lp_gap'])
    print('tests',j+1,'vertices',counts,'empty',empty,'worst',err)
    write_json(DEST/'smoke.json',dict(tests=j+1,vertices=counts,empty=empty,worst=err,seed=911227))

def report():
    p=read_json(HERE/'summary.json');z=table(HERE/'estimates.csv')
    with np.load(HERE/'summary.npz') as a:
        v=a['values'][:,:,[1,2]].copy()
    assert p['reps']==2048 and len(z)==320
    ext=p['bias_stress'][:2]
    y=np.concatenate([v,np.broadcast_to(np.array([[a['mse'],a['projection']] for a in ext]),(len(v),2,2))],1)
    y[:,:,0]/=1000.
    y[:,:,1]*=-1.
    jset=np.array([j for j,r in enumerate(z) if r['family'] in ('marginal','effects_512')])
    ctrl=np.setdiff1d(np.arange(len(z)+2),jset)
    assert len(ctrl)==296 and len(jset)==26
    cap=np.r_[[float(r['expected']) for r in z],0.,0.]
    mean=y.mean(0);n=len(y)
    eta=np.random.default_rng(SEED).standard_normal((B,n))
    sim=(eta@(y-mean).reshape(n,-1)).reshape(B,*mean.shape)/np.sqrt(n-1)
    top=np.zeros(B);book={};err=0.
    for j in jset:
        se=(y[:,ctrl]-y[:,j:j+1]).std(0,ddof=1)/np.sqrt(n)
        assert se.min()>1.e-14
        for k in range(0,len(ctrl),64):
            sl=slice(k,k+64)
            a=(sim[:,ctrl[sl]]-sim[:,j:j+1])/(se[sl]*np.sqrt(n))
            err=max(err,float(np.max(abs(a.std(0)-1.))))
            top=np.maximum(top,abs(a).max((1,2)))
        book[j]=(mean[ctrl]-mean[j],se)
    assert err<.1
    q=critical(top)
    rows=[];pairs=[];cert=[]
    for j in jset:
        r=z[j]
        meta=dict(index=j,family=r['family'],method=r['method'],n=r['n'],work=cap[j],step=mean[j,0]*1000,
                  projection=-mean[j,1])
        dif,se=book[j]
        for i,a,b in zip(ctrl,dif,se):
            pairs.append(dict(index=j,control=i,delta_step=1000*a[0],delta_proj=-a[1],step_se=1000*b[0],proj_se=b[1]))
        for label,used in [('complete',294),('with_history',296)]:
            row=dict(**meta,pool=label)
            for tag,s in [('mid',0.),('lo',-q),('hi',q)]:
                L=(dif+s*se)[:used]
                cost=cap[ctrl[:used]]
                c=solve(L[:,0],L[:,1],cost)
                row['reachable_'+tag]=c is not None
                row['price_'+tag]=c['price'] if c is not None else None
                row['gain_'+tag]=1.-cap[j]/c['price'] if c is not None and c['price']>1.e-10 else None
                if c is None:continue
                ix=ctrl[c.pop('support')];w=c.pop('weights')
                cert.append(dict(index=j,pool=label,tag=tag,**c,ids=' '.join(map(str,ix)),
                      mix=' '.join(str(float(v)) for v in w),null=float(w[ix>=320].sum())))
            lo,mid,hi=[row['price_'+k] for k in ['lo','mid','hi']]
            if hi is not None:assert lo is not None and mid is not None and lo-1.e-7<=mid<=hi+1.e-7
            if mid is not None:assert lo is not None and lo<=mid+1.e-6
            rows.append(row)
            if r['method'] in ('512','raw','positive'):
                print(j,label,r['n'],[round(100*row['gain_'+k],4) if row['gain_'+k]!=None else None
                                       for k in ('mid','lo','hi')],flush=True)
    assert 2*len(pairs)==15392
    write_table(DEST/'pairs.csv',pairs);write_table(DEST/'estimates.csv',rows);write_table(DEST/'witnesses.csv',cert)
    detail=dict(contrasts=2*len(pairs),critical=q,B=B,seed=SEED,draws=n,scale_error=err,
          controls=[r['name'] for r in ext],largest_gap=max(a['lp_gap'] for a in cert),
          program=hash_of(__file__),plan=hash_of(SPEC),source=hash_of(HERE/'summary.npz'))
    print(detail)
    write_json(DEST/'summary.json',detail)
    with (DEST/'bands.npz').open('xb') as f:np.savez_compressed(f,sup=top)
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['smoke','report'])
    globals()[a.parse_args().action]()
