"""Post-hoc completion of the entire frozen AdamW comparison.
Input artifacts stay immutable. Zero-gradient stability checks are separate diagnostics.
"""
import argparse
from adam_full import NREP,SEED,STEP,COUNT,HERE,SECOND,FIRST,verify,table,write_json,write_table,hash_of,exact_book,key
from adam_envelope import minimum
from stats_pair import critical
from causal_data import Segments
from chain import UNIT,flops
import numpy as np
BOOT_SEED=911212
B=6000
COUNT_BASE=294
RESULTS=HERE/'corrected'

def work_limit(lam,N,step=1024):
    """Return a numerical lower bound for every marginal_full proposal's per-draw
    expected work, given that n >= N. Not used to select algorithms.
    """
    d=Segments('test')
    w=np.bincount(d.L,d.targ)
    L=np.flatnonzero(w)
    p=w[L];p=p/p.sum()
    c=flops(L)/UNIT
    s=1.+lam/L
    grid=np.linspace(0.,1.4*3./(N-1),step+1)
    a=grid[:-1,None];b=grid[1:,None]
    # Upper root by cornering numerator and denominator on each interval.
    lo=a*0.
    hi=(np.sqrt((s+b)/c)@p)[:,None]**2*1.000001
    def total(g):
        return (np.sqrt((s+b)/(a+g*c))@p)[:,None]
    assert total(hi).max()<1.
    for _ in range(47):
        mid=(lo+hi)/2
        left=total(mid)>1.
        lo=np.where(left,mid,lo);hi=np.where(left,hi,mid)
    assert total(hi).max()<=1.+1.e-12
    lb=np.sqrt((s+a)/(b+hi*c))@(p*c)
    assert np.min(lb)>5.0
    return float(np.min(lb)-1.e-7)

def larger(N,rules):
    low={}
    for r in rules:
        if r['family'] in ('effects_512','marginal','marginal_full'):continue
        v=r['expected']/r['n']
        a=low.setdefault(r['family'],v)
        assert abs(a-v)<1.e-9
    assert len(low)==5
    for lam in (512,1024):low['marginal_full_'+str(lam)]=work_limit(lam,N)
    return dict(N=N,by_family=low,all=N*(min(low.values())-1.e-7))

def collect():
    verify()
    rr=table(SECOND/'estimates.csv')+table(HERE/'arms.csv')
    assert len(set(map(key,rr)))==len(rr)==320
    with np.load(SECOND/'summary.npz') as z:
        y=z['values'];b=z['bias']
    x=np.zeros((NREP,len(rr)-y.shape[1],4))
    a=np.zeros((x.shape[1],2))
    elapsed=0.;files=[]
    for t in range(0,COUNT,STEP):
        path=HERE/'tiles'/f'{t:06d}.npz'
        with np.load(path) as z:
            assert int(z['offset'])==t and int(z['end'])==min(COUNT,t+STEP)
            x+=z['vals'];a[:,0]+=z['gb'];a[:,1]+=z['bias'];elapsed+=float(z['sec'])
        files.append(hash_of(path))
    values=np.concatenate((y,x),1);bias=np.concatenate((b,a),0)
    assert np.isfinite(values).all() and values.shape==(NREP,320,4)
    book=exact_book()
    truth=np.array([book[key(r)][1] for r in rr])
    cap=np.array([book[key(r)][0] for r in rr])
    assert np.max(abs(cap-np.array([float(r['expected']) for r in rr])))<1.e-8
    meta=[]
    for i,r in enumerate(rr):
        f,m,n=key(r)
        a=dict(index=i,family=f,method=m,n=n,expected=cap[i],true_gradient=truth[i])
        for j,name in enumerate(('grad','step','projection','energy')):
            z=values[:,i,j];v=z.mean()
            a[name]=v;a[name+'_se']=z.std(ddof=1)/np.sqrt(len(z))
            if j<2:
                bsq=(NREP*bias[i,j]-v)/(NREP-1)
                a[name+'_bias2']=bsq;a[name+'_variance']=v-bsq
            if i<180 and j<2:assert abs(v-float(r[name]))<1.e-9
        a['gradient_z']=(a['grad']-truth[i])/a['grad_se']
        meta.append(a)
    return values,bias,meta,truth,cap,elapsed,files

def cross(y,x,truth):
    # Two halves of independent paired draws. The price and all policy choices stay fixed.
    assert len(y)%2==0 and x.shape==y.shape and x.shape[1]==len(truth)
    adj=y.copy();betas=[]
    for first,second in ((0,1),(1,0)):
        w=len(x)//2
        tr=slice(w*first,w*(first+1));test=slice(w*second,w*(second+1))
        xc=x[tr]-x[tr].mean(0)
        yc=y[tr]-y[tr].mean(0)
        beta=(xc*yc).sum(0)/(xc*xc).sum(0)
        adj[test]-=beta*(x[test]-truth)
        betas.append(beta)
    assert np.isfinite(adj).all()
    return adj,np.stack(betas)

def paired(dat,all_ids,refs,nboot=B):
    n=len(dat)
    means=dat.mean(0)
    assert means.min()>0.
    x=dat/means-1.
    z=np.random.default_rng(BOOT_SEED).standard_normal((nboot,n))
    boot=(z@x.reshape(n,-1)/np.sqrt(n-1)).reshape(nboot,*means.shape)
    sup=np.zeros(nboot);stats={}
    for j in all_ids:
        r=means[refs]/means[j]
        sd=(x[:,refs]-x[:,j:j+1]).std(0,ddof=1)
        assert sd.min()>1.e-10
        se=sd*r/np.sqrt(n)
        # Count each pair exactly once, keeping peak memory below 200 MB.
        for t in range(0,len(refs),64):
            ix=slice(t,t+64)
            new=(boot[:,refs[ix]]-boot[:,j:j+1])/sd[ix]
            sup=np.maximum(sup,abs(new).max(axis=(1,2)))
        stats[j]=r,se
    return sup,stats

def frontier(cost,r,price):
    # r is the ratio of each control MSE to the given candidate MSE.
    assert (cost>0).all() and r.min()>=0. and (cost<=price).any()
    result={}
    for label,(x,y,u,base) in [('error',(cost,r,price,1.)),('price',(r,cost,1.,price))]:
        k,i,j,p=minimum(x,y,u)
        result[label]=1.-base/k if np.isfinite(k) and k>0 else None
        result[label+'_ref']=k if np.isfinite(k) else None
        result[label+'_i']=i
        result[label+'_j']=j
        result[label+'_prob_i']=p
    return result

def render(r,se,h,cost,price,refs):
    out={}
    for tag,mult in [('mid',0.),('lo',-h),('hi',h)]:
        a=frontier(cost,r+mult*se,price)
        for k,v in a.items():
            if k in ('error','price'):out[k+'_'+tag]=v
            elif tag=='mid':out[k]=refs[v] if k in ('price_i','price_j','error_i','error_j') and v>=0 else v
    for x in ('error','price'):
        lo,mid,hi=(out[x+'_'+k] for k in ('lo','mid','hi'))
        if None not in (lo,mid,hi):assert lo<=mid+1.e-12 and mid<=hi+1.e-12
    return out

def run():
    z,b,rows,truth,cap,seconds,files=collect()
    main=np.array([r['index'] for r in rows if r['family'] in ('effects_512','marginal')])
    refs=np.setdiff1d(np.arange(len(rows)),main)
    assert len(main)==26 and len(refs)==COUNT_BASE
    bound=larger(17,rows)
    print('price bound',bound,flush=True)
    y=z[:,:,1]
    adj,beta=cross(y,z[:,:,0],truth)
    both=np.stack([y,adj],2)
    for j,r in enumerate(rows):
        r.update(adjusted=adj[:,j].mean(),adjusted_se=adj[:,j].std(ddof=1)/np.sqrt(len(y)),
                 slope_first=beta[0,j],slope_second=beta[1,j],se_ratio=adj[:,j].std()/y[:,j].std())
    sup,stats=paired(both,main,refs)
    q=critical(sup)
    pairs=[];front=[]
    for j in main:
        r,se=stats[j]
        item=rows[j]
        for t,metric in enumerate(('adam','crossfit')):
            info=dict(candidate=j,arm=item['family'],method=item['method'],n=item['n'],work=cap[j],metric=metric)
            for ct,val,er in zip(refs,r[:,t],se[:,t]):
                pairs.append(dict(**info,control=ct,ratio=val,se=er,lo=val-q*er,hi=val+q*er))
            for name,mask in [('all',np.ones(len(refs),bool)),('uniform',np.array([rows[i]['family']=='uniform' for i in refs])),
                              ('original',refs<180),('stress',np.ones(len(refs),bool))]:
                ids=refs[mask]
                a=r[mask,t];b1=se[mask,t]
                c=cap[ids]
                if name=='stress':
                    ids=np.r_[ids,-1];c=np.r_[c,bound['all']];a=np.r_[a,0.];b1=np.r_[b1,0.]
                out=render(a,b1,q,c,cap[j],ids)
                row=dict(**info,pool=name,count=len(ids),**out)
                if name=='original' and metric=='adam':
                    v=next(y for y in table(SECOND/'envelope.csv') if int(y['candidate'])==j and
                       y['metric']=='adam' and y['pool']=='all')
                    for field in ('error_mid','price_mid'):assert abs(float(v[field])-row[field])<1.e-11
                if name in ('all','stress') and metric=='adam':
                    print(j,item['family'],item['method'],item['n'],name,
                         [None if out[v] is None else round(100*out[v],3) for v in
                          ('error_mid','error_lo','error_hi','price_mid','price_lo','price_hi')])
                front.append(row)
    from adam_exact import Map
    f=Map()
    zero=[]
    for name,v in [('zero',f.zero),('previous_first_moment',f.apply(f.H)),('no_direction',0.*f.zero)]:
        zero.append(dict(name=name,mse=float((v.double()-f.ref).square().sum()),projection=float(v.double()@f.g.double())))
    # Zero-gradient is a separate example of dropping current gradient unbiasedness.
    diff=y-zero[0]['mse']
    e=diff.std(0,ddof=1)/np.sqrt(NREP)
    u=np.random.default_rng(911213).standard_normal((B,NREP))
    center=diff-diff.mean(0)
    # e = sample standard deviation / sqrt(N). Normalize the residual vector to unit Euclidean norm.
    mult=u@center/(np.sqrt(NREP*(NREP-1))*e)
    assert np.allclose(center/(np.sqrt(NREP*(NREP-1))*e),center/np.linalg.norm(center,axis=0))
    assert np.max(abs(mult.std(0)-1.))<.075
    mx=abs(mult).max(1)
    h=critical(mx)
    for j,r in enumerate(rows):
        r.update(zero_diff=diff[:,j].mean(),zero_lo=diff[:,j].mean()-h*e[j],zero_hi=diff[:,j].mean()+h*e[j])
    checks=dict(seed=SEED,reps=NREP,boot=B,boot_seed=BOOT_SEED,critical=q,contrasts=len(pairs),controls=len(refs),
          gradient_worst_z=max(abs(v['gradient_z']) for v in rows),bias_stress=zero,zero_seed=911213,
          zero_band=h,zero_surplus=min(v['zero_lo'] for v in rows),seconds=seconds,limit=bound,
          original=hash_of(SECOND/'summary.npz'),spec=hash_of(HERE/'protocol.json'),tiles=files,source=hash_of(__file__))
    print({k:v for k,v in checks.items() if k!='tiles'})
    assert len(pairs)==15288 and np.isfinite(sup).all()
    RESULTS.mkdir(exist_ok=True)
    write_table(RESULTS/'estimates.csv',rows)
    write_table(RESULTS/'ratios.csv',pairs)
    write_table(RESULTS/'front.csv',front)
    with (RESULTS/'summary.npz').open('xb') as out:np.savez_compressed(out,values=z,bias=b,slopes=beta,sup=sup,zero=mx)
    if (HERE/'summary.json').exists():
        assert hash_of(HERE/'ratios.csv')==hash_of(RESULTS/'ratios.csv')
        assert hash_of(HERE/'front.csv')==hash_of(RESULTS/'front.csv')
        with np.load(HERE/'summary.npz') as old:
            assert np.array_equal(old['values'],z) and np.array_equal(old['sup'],sup)
            assert np.allclose(old['zero']*np.sqrt(NREP),mx)
        checks['unchanged']=['values','sup','front.csv','ratios.csv']
        checks['superseded']=['zero','zero_band','zero_surplus','zero_lo','zero_hi']
    write_json(RESULTS/'summary.json',checks)

def test():
    rng=np.random.default_rng(811208)
    x=rng.normal(size=(200,44))
    known=rng.uniform(.5,1.5,44)
    y=3.*x+known
    adj,beta=cross(y,x,np.zeros(44))
    assert np.max(abs(adj-known))<1.e-11 and np.max(abs(beta-3.))<1.e-10
    y=np.exp(x*.25+known)
    adj,beta=cross(y,x,np.zeros(44))
    assert adj.std(0).mean()<.25*y.std(0).mean()
    sup,s=paired(np.stack([y,adj],2),np.arange(4),np.arange(4,44),120)
    q=critical(sup)
    assert q>2.
    c=np.arange(1,41.)
    for j in range(4):
        for t in range(2):render(s[j][0][:,t],s[j][1][:,t],q,c,2.5,np.arange(4,44))
    # Check subinterval lower bounds against the independent proposal solver.
    from token_bounds import Problem
    d=Segments('test')
    p=np.bincount(d.L,d.targ)
    L=np.flatnonzero(p);p=p[L]/p.sum()
    for lam in [512,1024]:
        low=work_limit(lam,17)
        P=Problem(L,p,lam,'full')
        costs=np.array([P.optimal_relaxation(r)[2] for r in np.linspace(0,1.4*3./16.,60)])
        print(lam,low,costs.min(),costs.max())
        assert low<min(costs) and min(costs)-low<.05
    print('checks ok',q)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['test','run'])
    globals()[a.parse_args().action]()
