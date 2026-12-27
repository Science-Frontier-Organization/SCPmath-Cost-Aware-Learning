"""Confirmation of guard vs unguarded shared correlation with an independent random stream."""
from binary_guard import *
from binary_integrate import head,compute,THRESHOLD
from binary_moments import exact
from binary_read import mask,TOL
import statistics,math
EXTRA=('regular','prior','hedged','all_adaptive')
LABELS=(*NAMES,*EXTRA)
K=len(LABELS)
REPORT=HERE/'report'
GROUP={f'C{j:03d}':[j] for j in range(len(SCENES))}
for s in BUDGETS:
    for y in ('all',0.,.3,.6,.8,.9):
        ids=[j for j in range(len(SCENES)) if scene(j)['scenario']==s and (y=='all' or scene(j)['r']==y)]
        if ids:GROUP[f'{s}_{y}']=ids
NTEST=len(GROUP)*K*K*(2+len(TOL)*4)
Z=statistics.NormalDist().inv_cdf(1.-.025/NTEST)

def replay(index,doc):
    c,t,z,u=setting(index)
    info=scene(index)
    path=FORMAL/f'{index:03d}.npz'
    pick=doc['picks'][index]
    plans=doc['menus'][index]
    with np.load(path) as f:
        pil=f['pil'];raw=f['raw']
    it=index%(NCONFIRM//1024)
    pa,a=draw(index,it)
    sl=slice(it*1024,(it+1)*1024)
    assert np.array_equal(pa,pil[sl]) and np.array_equal(a,raw[sl])
    with np.load(DEVELOP/f'{index:03d}.npz') as f:
        sp,sr=generate(index,256,np.random.default_rng([GUARD,1,index]))
        assert np.array_equal(sp,f['pil']) and np.array_equal(sr,f['raw'])
        score=f['valid']/(P*bl.VALID)
        q,m=estimate(sp,sr)
        val=np.array([(nll(score[:,None],bl.smooth(q,m,[k]*len(NAMES)))@P).mean(0) for k in range(len(HYPER))])
        assert np.array_equal(val.argmin(0),pick)
        vv=val.min(0)
        for a0,pool in zip(EXTRA,[range(7),(7,8,9),(11,12),(7,8,9,11,12)]):
            assert plans[a0]==min(pool,key=lambda j:vv[j])
    bills=verify_and_price(pil,raw,c)
    q,m=estimate(pil,raw)
    H=nll(t,t);base=np.array([H@P,H[-1],H@mask(t)])
    values=[];rows=[];args=[];mbeta=bl.fitpilot(pil)[2]
    for j,name in enumerate(NAMES):
        w,k=bridge(raw,j)
        out=head(t,q[:,j],m[:,j],pick[j],True)
        old=out[:,0].mean()
        stats=dict(affected=0,transitions=0,events=0,max_error=0.)
        if k in STRAT:out,stats=compute(pil,w,k,t,u,pick[j],out)
        b,s2=exact(pil,w,k,t,u,mbeta,False)
        v=(b*b+s2)@(P**2)
        block=np.column_stack([out[:,:4],v])
        values.append(block)
        xx=bills[:,j]
        s=b.sum(0)/len(b)
        g=block.mean(0)
        row=dict(**info,arm=name,pick=pick[j],value=xx.mean(),min_paid=xx.min(),max_paid=xx.max(),
             kl=g[0],kl_mc=old,kl_half=out[:,4].mean(),nll=g[0]+base[0],ppl=np.exp(g[0]+base[0]),
             tail=g[1]+base[1],hard=g[2]+base[2],acc=g[3],grad_mse=g[4],max_raw_bias=max(abs(s)),**stats)
        rows.append(row)
    for key in EXTRA:values.append(values[plans[key]])
    y=np.stack(values,1)
    assert np.isfinite(y).all()
    mu=y.mean(0)
    cov=np.array([np.cov(v,rowvar=False)/len(y) for v in np.moveaxis(y,2,0)])
    assert np.isfinite(cov).all() and np.all(mu[:,(0,3,4)]>0)
    # Clipping changes exactly the planned number of labels, never total work.
    assert np.array_equal(bills[:,9],bills[:,11]) and np.array_equal(bills[:,9],bills[:,12])
    x0=raw[:,9,:,3];x1=raw[:,11,:,3];x2=raw[:,12,:,3]
    args=dict(**info,sha=hash_of(path),dev_sha=hash_of(DEVELOP/path.name),
       guard_reps=int((x0!=x1).any(1).sum()),guard_cells=int((x0!=x1).sum()),local_cells=int((x0!=x2).sum()),
       **{tag:NAMES[val] for tag,val in plans.items()})
    return mu,cov,base,rows,args
def pairwise(name,m,V):
    def ratio(k):
        x=m[:,k]
        v=V[k]
        log=np.log(x[:,None]/x[None,:])
        var=np.diag(v)/(x*x)
        se=np.sqrt(np.maximum(0.,var[:,None]+var[None,:]-2*v/(x[:,None]*x[None,:])))
        return 1.-np.exp(log),1.-np.exp(log+Z*se),1.-np.exp(log-Z*se)
    gain,lo,hi=ratio(0)
    grad,gl,gu=ratio(4)
    s=np.diagonal(V,axis1=-2,axis2=-1).T
    cov=np.moveaxis(V,0,-1)
    x=m[:,None,:3]-m[None,:,:3]
    SE=np.sqrt(np.maximum(0.,s[:,None,:3]+s[None,:,:3]-2.*cov[:,:,:3]))
    point=np.zeros((K,K,len(TOL)),int)
    ok=point.copy();fail=point.copy()
    for g,t in enumerate(TOL):
        dx=(1.-t)*m[None,:,3]-m[:,None,3]
        err=np.sqrt(np.maximum(0.,s[:,None,3]+(1.-t)**2*s[None,:,3]-2.*(1.-t)*cov[:,:,3]))
        point[:,:,g]=(np.max(x,axis=2)<=np.log1p(t)+1.e-15)&(dx<=1.e-15)
        ok[:,:,g]=(np.max(x+Z*SE,axis=2)<=np.log1p(t)+1.e-15)&(dx+Z*err<=1.e-15)
        fail[:,:,g]=(np.max(x-Z*SE,axis=2)>np.log1p(t)+1.e-15)|(dx-Z*err>1.e-15)
    assert np.all(ok<=point) and ((point+fail)<=1).all()
    rows=[]
    for i,a in enumerate(LABELS):
        for j,b in enumerate(LABELS):
            row=dict(panel=name,arm=a,ref=b,gain=gain[i,j],low=lo[i,j],high=hi[i,j],
                     grad_gain=grad[i,j],grad_lo=gl[i,j],grad_hi=gu[i,j],
                     ppl=np.expm1(x[i,j,0]),tail=np.expm1(x[i,j,1]),hard=np.expm1(x[i,j,2]),
                     acc=1.-m[i,3]/m[j,3],zero_acc_variance=int(s[i,3]+s[j,3]-2.*cov[i,j,3]<=1.e-24),
                     point=''.join(map(str,point[i,j])),supported=''.join(map(str,ok[i,j])),fail=''.join(map(str,fail[i,j])))
            rows.append(row)
    return rows

def main():
    doc=locked()
    start=time.perf_counter()
    means=[];covs=[];entropy=[];summary=[];audit=[]
    for i in range(len(SCENES)):
        mu,v,H,r,a=replay(i,doc)
        means.append(mu);covs.append(v);entropy.append(H);summary+=r;audit.append(a)
        if i%10==9:print('guard',i,round(time.perf_counter()-start,2),flush=True)
    means=np.stack(means);covs=np.stack(covs);entropy=np.stack(entropy)
    results=[];pairs=[]
    for name,ids in GROUP.items():
        m=means[ids].mean(0);base=entropy[ids].mean(0)
        V=covs[ids].sum(0)/len(ids)**2
        pairs+=pairwise(name,m,V)
        for j,a in enumerate(LABELS):
            x=m[j]
            results.append(dict(panel=name,arm=a,kl=x[0],nll=x[0]+base[0],ppl=np.exp(x[0]+base[0]),
                  tail=x[1]+base[1],hard=x[2]+base[2],acc=x[3],grad_mse=x[4]))
    save_npz(REPORT/'moments.npz',means=means,covs=covs,entropy=entropy)
    write_table(REPORT/'runs.csv',summary);write_table(REPORT/'audit.csv',audit)
    write_table(REPORT/'panels.csv',results);write_table(REPORT/'pairs.csv',pairs)
    write_json(REPORT/'verified.json',dict(source=hash_of(HERE/'lock.json'),panels=GROUP,critical=Z,tests=NTEST,
                trials=NCONFIRM*len(SCENES),contrasts=len(pairs),threshold=THRESHOLD,
                combinations=sum(v['transitions'] for v in summary),max_error=max(v['max_error'] for v in summary)))
    for v in pairs:
        if v['panel'].endswith('_all') and v['arm'] in ('local','guard') and v['ref'] in ('shared','active','regular'):
            print(v['panel'],v['arm'],v['ref'],np.round([v[k] for k in ('gain','low','high')],5))
if __name__=='__main__':main()
