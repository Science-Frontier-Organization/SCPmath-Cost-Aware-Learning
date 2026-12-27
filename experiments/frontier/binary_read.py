"""Read-only, independently replayable audit and finite-population prediction analysis."""
from binary_lab import *
import csv,statistics
from utils import table
METHODS=(*ARMS,'none')
LEN=len(METHODS)
K=4
TOL=np.array([0.,.01,.03,.05])
DIR=HERE/'report'
# Individual cells, 5 correlation aggregates, and the fixed average over all 100.
SETS={f'C{j:03d}':[j] for j in range(100)}
SETS.update({f'r{j}':list(range(j,100,5)) for j in range(5)})
SETS['all']=list(range(100))
# Four inequalities for PPL/accuracy and one for regret at each margin
# against full at 100, plus log-regret ratios for all pairs at 100.
COMPARISONS=len(SETS)*(len(GRID)*LEN*len(TOL)*5+LEN*LEN)
Z=statistics.NormalDist().inv_cdf(1.-.025/COMPARISONS)
def mask(t):
    tiny=t<=t.min()+1.e-14
    return tiny*P/(tiny@P)
def rowkey(case,level,method):
    c,s,r=CASES[case]
    return dict(case=case,cost=c,signal=s,r=r,level=level,method=method)
def replay(case,doc):
    c,theta,z,u=setting(case)
    pick=doc['picks'][case]
    with np.load(HERE/'develop'/f'{case:03d}.npz') as data:
        pil,raw,y=data['pil'],data['raw'],data['valid']
        ph,rh=generate(case,100,256,np.random.default_rng([SEED,1,case]))
        assert np.array_equal(ph,pil) and np.array_equal(rh,raw)
        q,m=estimate(pil,raw)
        loss=np.array([(nll(y[:,None,:]/(P*VALID),smooth(q,m,[h]*len(ARMS)))@P).mean(0)
                 for h in range(len(HYPER))])
        assert np.array_equal(np.argmin(loss,0),pick)
    sums=[];covs=[];rows=[];biases=[]
    base=nll(theta,theta)
    hard=mask(theta)
    e=np.array([P@base,base[-1],hard@base])
    source=HERE/'confirm'/f'{case:03d}.npz'
    with np.load(source) as data:
        pv,rv=data['pil'],data['raw']
    begin=0
    for level in GRID:
        R=reps(level)
        pil=pv[begin:begin+R];raw=rv[begin:begin+R]
        begin+=R
        # independent substream replay for each level and exhaustive integer/cost checks.
        idx=(case+level)%(R//CHUNK)
        p1,a1=block(case,level,idx)
        sl=slice(idx*CHUNK,(idx+1)*CHUNK)
        assert np.array_equal(p1,pil[sl]) and np.array_equal(a1,raw[sl])
        work=bill(c,pil,raw)
        assert np.max(work)-allowance(level)<1.e-7
        n,x,m0,m1,y0,y1=np.moveaxis(raw,-1,0)
        assert (x<=n).all() and (m0<=n-x).all() and (m1<=x).all() and (y0<=m0).all() and (y1<=m1).all()
        assert np.array_equal(raw[:,4],raw[:,5])
        q,m=estimate(pil,raw)
        fit=smooth(q,m,pick)
        y=np.concatenate([fit,np.full((R,1,5),.5)],axis=1)
        L=nll(theta,y)-base
        assert np.min(L)>-1.e-13
        pred=np.sign(y-.5)
        vals=np.stack([L@P,L[:,:,-1],L@hard,.5+pred@((theta-.5)*P)],-1)
        mu=vals.mean(0)
        V=np.empty((K,LEN,LEN))
        for k in range(K):V[k]=np.cov(vals[:,:,k],rowvar=False)/R
        V[:,-1]=0.;V[:,:,-1]=0.
        assert (mu>0).all() and np.isfinite(V).all()
        sums.append(mu);covs.append(V)
        D=q-theta
        b=D.mean(0)
        var=D.var(0,ddof=1)
        E=work.mean(0)
        mn=work.min(0);mx=work.max(0)
        for j,arm in enumerate(METHODS):
            before=j<len(ARMS)
            k=pick[j] if before else -1
            price=E[j] if before else 0.
            row=dict(**rowkey(case,level,arm),reps=R,pick=k,cap=allowance(level) if before else 0.,
                 cost_mean=price,cost_min=mn[j] if before else 0.,cost_max=mx[j] if before else 0.,
                 nll=e[0]+mu[j,0],ppl=math.exp(e[0]+mu[j,0]),kl=mu[j,0],kl_se=math.sqrt(V[0,j,j]),
                 tail=e[1]+mu[j,1],hard=e[2]+mu[j,2],acc=mu[j,3],
                 scaled=price*mu[j,0],root_ppl=math.exp(e[0]))
            if before:
                D2=(b[j]*P)**2
                G=var[j]*P**2
                row.update(grad_bias2_raw=D2.sum(),grad_bias2_debiased=(D2-G/R).sum(),
                       grad_var=G.sum(),grad_mse=(D2+(1.-1./R)*G).sum())
                for h in range(5):
                    biases.append(dict(**rowkey(case,level,arm),context=h,theta=theta[h],mean=theta[h]+b[j,h],
                       bias=b[j,h],variance=var[j,h],bias_se=np.sqrt(var[j,h]/R),
                       paid_prefix=n[:,j,h].mean()+(pil[:,h,0].mean() if j in PILOT else 0.),
                       paid_complete=(m0[:,j,h]+m1[:,j,h]).mean()+(pil[:,h,0].mean() if j in PILOT else 0.)))
            else:row.update(grad_bias2_raw=np.sum(((theta-.5)*P)**2),grad_bias2_debiased=np.sum(((theta-.5)*P)**2),grad_var=0.,grad_mse=np.sum(((theta-.5)*P)**2))
            rows.append(row)
    assert begin==len(pv)==len(rv)
    return rows,biases,np.stack(sums),np.stack(covs),e,hash_of(source)
def compare(name,mu,V,base):
    at=GRID.index(100)
    m=mu[at,:,0]
    v=V[at,0]
    raw=[]
    for j,a in enumerate(METHODS):
        for i,b in enumerate(METHODS):
            diff=math.log(m[j]/m[i])
            se=math.sqrt(max(0.,v[j,j]/m[j]**2+v[i,i]/m[i]**2-2.*v[j,i]/(m[j]*m[i])))
            raw.append(dict(panel=name,arm=a,ref=b,regret=m[j],ref_regret=m[i],gain=1.-m[j]/m[i],
                       low=1.-math.exp(diff+Z*se),high=1.-math.exp(diff-Z*se),log_se=se))
    # All thresholds reference the pre-specified best local full allocation at the main allowance.
    ref=mu[at,1]
    y=mu-ref
    var=np.diagonal(V,axis1=-2,axis2=-1).transpose(0,2,1)
    tv=V[at,:,1,1]
    cross=np.zeros_like(var)
    cross[at]=V[at,:,:,1].T
    shape=(len(GRID),LEN,len(TOL),K)
    scale=np.ones((len(TOL),K))
    scale[:,0]+=TOL;scale[:,3]-=TOL
    A=mu[:,:,None,:]-scale*ref
    variance=var[:,:,None,:]+scale**2*tv-2.*scale*cross[:,:,None,:]
    assert variance.min()>-1.e-14
    se=np.sqrt(np.maximum(0.,variance))
    # Full PPL has an absolute NLL contrast. Accuracy has an exact relative linear contrast.
    d=np.empty(shape)
    d[:,:,:,:3]=y[:,:,None,:3]-np.log1p(TOL[:,None])
    d[:,:,:,3]=-A[:,:,:,3]
    err=np.broadcast_to(np.sqrt(np.maximum(0.,(var+tv-2.*cross)))[:,:,None,:],shape).copy()
    err[:,:,:,3]=se[:,:,:,3]
    levels=np.array(GRID,dtype=float)
    comp=[]
    for metric in ('PPL_acc','excess'):
        if metric=='PPL_acc':
            point=d.max(-1)
            upper=(d+Z*err).max(-1)
            lower=(d-Z*err).max(-1)
        else:
            point=A[:,:,:,0]
            upper=point+Z*se[:,:,:,0]
            lower=point-Z*se[:,:,:,0]
        for j,arm in enumerate(METHODS):
            for k,tol in enumerate(TOL):
                def first(arr):
                    idx=np.flatnonzero(arr[:,j,k]<=1.e-15)
                    if len(idx)==0:return None
                    return levels[idx[0]] if j<11 else 0.
                lo,est,hi=map(first,(lower,point,upper))
                assert (lo if lo is not None else np.inf)<=(est if est is not None else np.inf)<=(hi if hi is not None else np.inf)
                comp.append(dict(panel=name,arm=arm,metric=metric,tol=tol,possible=lo,point=est,supported=hi,
                    success=int(upper[at,j,k]<=1.e-15),fail=int(lower[at,j,k]>1.e-15),
                    undecided=int(lower[at,j,k]<=1.e-15 and upper[at,j,k]>1.e-15),
                    grid_possible=''.join('1' if v<=1.e-15 else '0' for v in lower[:,j,k]),
                    grid_point=''.join('1' if v<=1.e-15 else '0' for v in point[:,j,k]),
                    grid_supported=''.join('1' if v<=1.e-15 else '0' for v in upper[:,j,k])))
    panels=[]
    for g,level in enumerate(GRID):
        for j,arm in enumerate(METHODS):
            z=mu[g,j]
            panels.append(dict(panel=name,level=level,method=arm,kl=z[0],se_kl=np.sqrt(V[g,0,j,j]),
                 nll=base[0]+z[0],ppl=np.exp(base[0]+z[0]),tail=base[1]+z[1],hard=base[2]+z[2],acc=z[3]))
    return raw,comp,panels
def compute():
    start=time.perf_counter()
    doc=read_json(HERE/'lock.json')
    assert doc['inputs']==inputs()
    rows=[];bias=[];files={};means=[];covs=[];entropy=[]
    for i in range(len(CASES)):
        r,b,m,V,e,sha=replay(i,doc)
        files[i]=sha
        rows+=r;bias+=b;means.append(m);covs.append(V);entropy.append(e)
        if i%5==4:print('read',i,round(time.perf_counter()-start,2),flush=True)
    means=np.array(means);covs=np.array(covs);entropy=np.array(entropy)
    pairs=[];thresholds=[];panels=[]
    for name,ids in SETS.items():
        values=means[ids].mean(0)
        V=covs[ids].sum(0)/len(ids)**2
        base=entropy[ids].mean(0)
        p,t,r=compare(name,values,V,base)
        pairs+=p;thresholds+=t;panels+=r
    save_npz(DIR/'moments.npz',means=means,covs=covs,entropy=entropy)
    write_table(DIR/'summary.csv',rows)
    write_table(DIR/'bias.csv',bias)
    write_table(DIR/'panels.csv',panels)
    write_table(DIR/'pairs.csv',pairs)
    write_table(DIR/'thresholds.csv',thresholds)
    write_json(DIR/'verified.json',dict(lock=hash_of(HERE/'lock.json'),inputs=files,script=hash_of(__file__),
       seed=SEED,critical=Z,n_test=COMPARISONS,panels=SETS,methods=METHODS,budgets=GRID,
       env_reps=sum(map(reps,GRID))*len(CASES),verified_chunks=len(CASES)*len(GRID),rows=len(rows),
       per_context=len(bias),pairs=len(pairs),thresholds=len(thresholds),elapsed=time.perf_counter()-start))
    print('ok',Z,COMPARISONS)
def test():
    doc=read_json(HERE/'lock.json')
    for i in (0,2,4):
        r,b,m,V,e,sha=replay(i,doc)
        p,t,z=compare(f'C{i:03d}',m,V,e)
        for row in t:
            if row['arm']=='full':
                assert row['supported']<=100 and row['success']
        assert len(p)==LEN**2
        print(i,len(r),len(b),len(p),len(t),len(z),Z)
if __name__=='__main__':
    {'test':test,'run':compute}[sys.argv[1]]()
