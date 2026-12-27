"""Stronger paired comparison of complete proposals, expected-cost mixtures, two nonlinear metrics."""
from adam_marginal import HERE,PREV,NREP,STEP,COUNT
from utils import read_json,write_json,write_table,table,hash_of
from stats_pair import critical
import numpy as np,argparse
SEED=911208
B=6000
def minimum(x,y,limit,index=None):
    # x is constrained above by limit. Randomization takes place before observing a batch.
    if index is None:index=np.arange(len(x))
    order=index[np.lexsort((y[index],x[index]))]
    hull=[]
    for k in order:
        if hull and y[k]>=y[hull[-1]]:continue
        while len(hull)>1:
            i,j=hull[-2:]
            if (y[j]-y[i])*(x[k]-x[j])<(y[k]-y[j])*(x[j]-x[i]):break
            hull.pop()
        hull.append(k)
    if not hull or x[hull[0]]>limit:return np.inf,-1,-1,0.
    if x[hull[-1]]<=limit:return y[hull[-1]],hull[-1],hull[-1],1.
    k=np.searchsorted(x[hull],limit,side='right')
    i,j=hull[k-1:k+1];p=(x[j]-limit)/(x[j]-x[i])
    assert 0.<=p<=1.
    return p*y[i]+(1.-p)*y[j],i,j,p
def checks():
    rng=np.random.default_rng(134501);err=0.;trials=0
    for k in range(1250):
        n=int(rng.integers(2,40))
        x=rng.integers(1,13,n).astype(float)
        y=rng.exponential(size=n)/(x**.75)
        b=float(rng.integers(0,14)) if k%2==0 else rng.uniform(0,15)
        point,i,j,p=minimum(x,y,b)
        a,c=np.where((x[:,None]<=b)&(x[None,:]>b))
        vals=list(y[x<=b])
        if len(a):vals.extend(y[a]+(b-x[a])/(x[c]-x[a])*(y[c]-y[a]))
        true=min(vals,default=np.inf)
        if np.isfinite(true):
            assert abs(point-true)<1.e-11 and p*x[i]+(1-p)*x[j]<=b+1.e-10
            err=max(err,abs(point-true));trials+=len(vals)
        else:assert np.isinf(point)
    print('LP checks',k+1,trials,err)
def collect():
    meta=table(PREV/'arms.csv')+table(HERE/'arms.csv')
    for r in meta:r.update(expected=float(r['expected']),n=int(r['n']))
    with np.load(PREV/'summary.npz') as z:
        old=z['values'];gb=z['gradient_bias'];ab=z['bias']
    now=np.zeros((NREP,len(meta)-old.shape[1],4))
    g=0.;a=0.;elapsed=0.
    for t in range(0,COUNT,STEP):
        with np.load(HERE/'tiles'/f'{t:06d}.npz') as z:
            assert int(z['offset'])==t and int(z['end'])==min(COUNT,t+STEP)
            now+=z['vals'];g+=z['gb'];a+=z['bias'];elapsed+=float(z['sec'])
    p=read_json(HERE/'protocol.json')
    assert p['count']==COUNT and p['n']==NREP and p['draws']==hash_of(HERE/'draws.npz')
    vals=np.concatenate([old,now],1)
    bias=np.stack([np.r_[gb,g],np.r_[ab,a]],1)
    rows=[]
    for i,r in enumerate(meta):
        row=dict(index=i,family=r['family'],method=r['method'],n=r['n'],expected=r['expected'])
        for j,key in enumerate(['grad','step','project','energy']):
            m=vals[:,i,j].mean()
            row[key]=m;row[key+'_se']=vals[:,i,j].std(ddof=1)/np.sqrt(NREP)
            if j<2:
                b=(NREP*bias[i,j]-m)/(NREP-1)
                row[key+'_bias2']=b;row[key+'_variance']=m-b
        rows.append(row)
    return vals,bias,rows,elapsed
def paired(z,ctr,full):
    # One simultaneous band on control to candidate mean ratios.
    n=z.shape[0]
    u=np.random.default_rng(SEED).standard_normal((B,n))
    y=z[:,:,:2]
    means=y.mean(0)
    assert (means>0).all()
    w=(y/means-1.).reshape(n,-1)
    boot=(u@w/np.sqrt(n-1)).reshape(B,*means.shape)
    sup=np.zeros(B);estimates={}
    for j in ctr:
        ratio=means[full]/means[j]
        score=y[:,full]/means[full]-y[:,j:j+1]/means[j]
        sd=score.std(axis=0,ddof=1)
        assert sd.min()>1.e-9
        se=sd*ratio/np.sqrt(n)
        trial=(boot[:,full]-boot[:,j:j+1])/sd
        sup=np.maximum(sup,np.max(abs(trial),axis=(1,2)))
        estimates[j]=(ratio,se)
    return sup,estimates
def family(v):return v['family']
def analyze():
    z,b,rows,t=collect()
    ctr=np.array([r['index'] for r in rows if family(r) in ('marginal','effects_512')])
    full=np.array([r['index'] for r in rows if r['index'] not in ctr])
    assert len(ctr)==26 and len(full)==154
    cap=np.array([r['expected'] for r in rows])
    sup,bands=paired(z,ctr,full)
    h=critical(sup)
    result=[];ratios=[]
    for j in ctr:
        cand=rows[j]
        ratio,se=bands[j]
        active=cand['family']=='marginal'
        pools={'all':full,'uniform':np.array([i for i in full if family(rows[i])=='uniform']),
           'within':np.array([i for i in full if (family(rows[i])=='uniform' and rows[i]['n']==1) or
             ((family(rows[i])=='marginal_full' and rows[i]['method']==cand['method']) if active else
              family(rows[i])=='effects_full_512')])}
        for k,metric in enumerate(['gradient','adam']):
            for i,x,y in zip(full,ratio[:,k],se[:,k]):
                ratios.append(dict(metric=metric,candidate=j,control=i,ratio=x,se=y,lo=x-h*y,hi=x+h*y))
            for name,idx in pools.items():
                rec=dict(metric=metric,candidate=j,arm=family(cand),method=cand['method'],n=cand['n'],
                          pool=name,options=len(idx),work=cap[j])
                for tag,q in [('mid',0.),('lo',-h),('hi',h)]:
                    yy=np.zeros(len(rows));yy[full]=ratio[:,k]+q*se[:,k]
                    assert yy[full].min()>0.
                    for key,(x,y,limit) in [('error',(cap,yy,cap[j])),('price',(yy,cap,1.))]:
                        r,i,l,p=minimum(x,y,limit,idx)
                        base=1. if key=='error' else cap[j]
                        gain=1.-base/r
                        rec[key+'_'+tag]=gain if np.isfinite(r) else None
                        rec[key+'_reachable_'+tag]=np.isfinite(r)
                        if tag=='mid':
                            rec.update({key+'_i':i,key+'_j':l,key+'_p':p,key+'_reference':r if np.isfinite(r) else None})
                for key in ('price','error'):
                    a,m,c=[rec[key+'_'+v] for v in ('lo','mid','hi')]
                    if a is not None and c is not None:assert a-1.e-12<=m<=c+1.e-12
                result.append(rec)
                if name=='all' and metric=='adam':
                    print(j,family(cand),cand['method'],cand['n'],[round(100*rec[key+'_'+v],3)
                        if rec[key+'_'+v]!=None else None for key in ['error','price'] for v in ('mid','lo','hi')])
    write_table(HERE/'estimates.csv',rows)
    write_table(HERE/'ratios.csv',ratios)
    write_table(HERE/'envelope.csv',result)
    doc=dict(n=NREP,seed=SEED,B=B,contrasts=len(ratios),families=len(ctr),comparator_count=len(full),critical=h,
             sec=t,protocol=hash_of(HERE/'protocol.json'),previous=hash_of(PREV/'summary.npz'),source=hash_of(__file__))
    print(doc)
    with (HERE/'summary.npz').open('xb') as f:np.savez_compressed(f,values=z,bias=b,sup=sup)
    write_json(HERE/'summary.json',doc)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['checks','analyze'])
    globals()[a.parse_args().mode]()
