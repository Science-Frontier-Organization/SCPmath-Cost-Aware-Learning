"""Exact finite-directory counterexample for an isolated squared AdamW direction metric.
No model is updated. Bernoulli probabilities include a null step. Control uses only old state.
"""
import numpy as np,time
from adam_exact import Map,cache,Segments,torch,COUNT,ROOT,UNIT,serialize
from utils import table,write_table,write_json,hash_of
DEST=ROOT/'null'
LEVELS=np.array([1.,.75,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625,.001,.0001,1.e-5,1.e-6],float)
def compute():
    start=time.perf_counter()
    d=Segments('test');f=Map();G=cache()
    flags=torch.from_numpy(d.valid>0)
    H=[torch.zeros(COUNT),f.H]
    q=LEVELS
    # Each cost is exact expected matrix work. Data cover all possible positive-branch observations.
    val=np.zeros((len(H),len(q),d.n,3))
    neg=np.zeros((len(H),3))
    gnorm=torch.linalg.vector_norm(f.g.double()).item()
    meanerr=norm=0.
    for a in range(0,COUNT,3072):
        sl=slice(a,min(a+3072,COUNT))
        block=torch.zeros((d.n,8,sl.stop-a))
        block[flags]=torch.from_numpy(G[:,sl].copy())
        mat=block.sum(1);del block
        g=f.g[sl];ref=f.ref[sl]
        mu=torch.from_numpy(d.targ)@mat.double()
        meanerr+=(mu-g).square().sum().item()
        for j,base in enumerate(H):
            u=base[sl];z=f.apply(u,sl)
            neg[j]+=np.array([(u-g).square().sum().item(),(z-ref).square().sum().item(),(z@g).item()])
            for h,p in enumerate(q):
                y=mat if p==1. else (mat-u).div_(float(p)).add_(u)
                z=f.apply(y,sl)
                v=val[j,h]
                v[:,0]+=(y-g).square().sum(1).numpy()
                v[:,1]+=(z-ref).square().sum(1).numpy()
                v[:,2]+=(z@g).numpy()
        if not a or (a//3072)%10==9:print(a,round(time.perf_counter()-start,3),flush=True)
    work=float(d.actual@d.targ/UNIT)
    rows=[]
    full=float(f.g.double()@f.ref.double())
    for j,baseline in enumerate(('zero','previous')):
        v=(np.moveaxis(val[j],1,2)@d.targ)*q[:,None]+neg[j]*(1.-q[:,None])
        for i,p in enumerate(q):
            check=(v[0,0]+neg[j,0])/p-neg[j,0]
            assert abs(check-v[i,0])<2.e-6*check
            rows.append(dict(baseline=baseline,p=p,work=work*p,gradient=v[i,0],step=v[i,1],inner=v[i,2],
                   projection=v[i,2]/full,g_product=work*p*v[i,0],step_product=work*p*v[i,1],
                   identity_err=abs(check-v[i,0])/check))
        rows.append(dict(baseline=baseline,p=0.,work=0.,gradient=neg[j,0],step=neg[j,1],inner=neg[j,2],
                   projection=neg[j,2]/full,g_product=None,step_product=None,identity_err=None))
    old=table(ROOT/'exact.csv')[0]
    assert abs(rows[0]['step']/float(old['update_MSE'])-1.)<1.e-5 and np.sqrt(meanerr)/gnorm<1.e-6
    print('checks',np.sqrt(meanerr)/gnorm,'rows',len(rows),'work',work,'full',full)
    for r in rows:
        print(r['baseline'],r['p'],r['gradient'],r['step'],r['projection'])
    DEST.mkdir(exist_ok=True)
    write_table(DEST/'price.csv',rows)
    serialize(DEST/'observations.npz',values=val,off=neg,p=q,pmf=d.targ)
    write_json(DEST/'summary.json',dict(source=hash_of(__file__),history=hash_of(ROOT/'state.npz'),
        price=work,gdiff=np.sqrt(meanerr)/gnorm,n=d.n,levels=len(q),projection=full,seconds=time.perf_counter()-start))
if __name__=='__main__':compute()
