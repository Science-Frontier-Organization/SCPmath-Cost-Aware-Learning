"""Costs, means and both Gaussian marginals are held fixed. Only the conditional correlation is changed."""
import time,math,itertools,json
import numpy as np
from statistics import NormalDist
from pilot_reuse import floor_counts
from cross_allocate import knowledge_floor
from synthetic import P,A,DIM,params,BUDGET
from utils import OUT,write_json,write_table
DIR=OUT/'synth'/'conditional'
SEED=492188
N=1024
R=(-.8,-.5,-.2,-.05,0.,.05,.2,.5,.8)
METHODS=('complete','raw','nonnegative','signed')
CUT=(0,1,3,5,10,20,40)
EVALS=tuple((c,v,r,t,h) for c,v,r,t in itertools.product('ABCD','GHI',R,METHODS)
       for h in (CUT if t=='signed' or (c=='D' and v=='H' and abs(r)==.5) else (0,)))
NZ=len(EVALS)*2
Z=NormalDist().inv_cdf(1-.05/(2*NZ))
def batches(f,g):
    def scatter(x):
        return x-x.mean(2,keepdims=True)
    def fit(f,g):
        s=f.shape[2]-1
        a=scatter(f);b=scatter(g)
        return np.stack([(a*a).sum((2,3))/s,(b*b).sum((2,3))/s,(a*b).sum((2,3))/s],-1)
    agg=fit(f,g)
    rows=[]
    for t in range(8):
        j=(t-np.arange(1,4))%8
        rows.append(fit(f[:,:,j],g[:,:,j]))
    return agg,np.stack(rows,1)
def coeff(u,v,t,kind):
    if kind=='complete':return np.zeros_like(v)
    if kind=='raw':return np.ones_like(v)
    return np.clip(t/np.maximum(u,1.e-12),-3. if kind=='signed' else 0.,3.)
def predict(c,M,pilot,kind):
    # Only paid observations, prior to any new observations. alpha multiplies G,
    # h multiplies F. Two residual masses are required when the estimated slope changes.
    total,other=pilot
    u,v,t=np.moveaxis(other,-1,0)
    b=coeff(u,v,t,kind)
    d=np.clip(1+(b*b*u-2*b*t)/v,.0001,c/(A+c))
    x=P*np.sqrt(v*(1-d)/A)
    y=P*np.sqrt(v*d/c)
    normal=(x@A+y@c)[:,:,None]
    z=np.minimum(.98/8,normal/(M*x))
    alpha=np.minimum(.98/8,normal/(M*y))
    h=(z-alpha)*b
    u,v,t=np.moveaxis(total,-1,0)
    slope=coeff(u,v,t,kind)
    b0=1-alpha.sum(1)
    w=h.sum(1)
    # After pilots the remaining target is b0 G - w F. Predict it from F.
    # term for the m observations is b0*(G-slope*F). The k observations
    # carry (b0*slope-w)*F. Includes all covariance between the two.
    S=np.maximum(1.e-13,b0*b0*v-2*b0*w*t+w*w*u)
    D=np.maximum(1.e-13,b0*b0*(v+slope*slope*u-2*slope*t))
    k,m=floor_counts(c,M-8*(c+A).sum(),P,S-D,D,S,kind=='complete')
    assert (b0>0).all()
    return alpha,h,b0,slope,k,m
def score(c,v,r,x):
    # Population moments only here, after quotas and all coefficients have been chosen.
    a,h,b,s,k,m=x
    u=.2*v;t=r*math.sqrt(.2)*v
    w=h.sum(1)
    full=b*b*v-2*b*w*t+w*w*u
    remain=b*b*(v-2*s*t+s*s*u)
    paid=np.sum(a*a*v+2*a*h*t+h*h*u,1)
    result=(paid+full/k+(1./m-1./k)*remain)@(P**2)
    # Independent verification by orthogonal decomposition of the two gradient parts.
    opt=t/u
    dv=v*(1-r*r)
    first=u*(((h+a*opt)**2).sum(1)+(b*opt-w)**2/k+b*b*(s-opt)**2*(1/m-1/k))
    tail=dv*((a*a).sum(1)+b*b/m)
    mismatch=np.max(abs((first+tail)@(P**2)-result))
    assert mismatch<1.e-12
    return result,8*(A+c).sum()+k@A+m@c,mismatch
def generate(signs,v,mu,r):
    x,e=signs
    f=.6*mu[None,:,None,:]+np.sqrt(.2*v[None,:,None,None]/DIM)*x
    g=mu[None,:,None,:]+np.sqrt(v[None,:,None,None]/DIM)*(r*x+np.sqrt(1-r*r)*e)
    return f,g
def interval(x):
    mean=x.mean();se=x.std(ddof=1)/np.sqrt(len(x))
    return mean,se,mean-Z*se,mean+Z*se
def run(tag,noise,signs):
    rows=[];metrics=[];design=[]
    c,mu,v=params(tag,'H',noise,.8)
    T=(P@np.sqrt((A+c)*v))**2/BUDGET
    emax=0.
    start=time.perf_counter()
    for r in R:
        f,g=generate(signs,v,mu,r)
        obs=batches(f,g)
        best=knowledge_floor(c,BUDGET,v,1-r*r,0)
        # For a fixed nonnegative slope the projection at r<=0 is the null predictor.
        kref=knowledge_floor(c,BUDGET,v,1-r*r if r>0 else 1.,0)
        floor=knowledge_floor(c,BUDGET,v,1-r*r,9)
        fixed=knowledge_floor(c,BUDGET,v,1.2-2*r*math.sqrt(.2),0)
        full=None
        for _,_,_,kind,cut in [q for q in EVALS if q[:3]==(tag,noise,r)]:
            M=BUDGET*(1.-cut/100.)
            x=predict(c,M,obs,kind)
            risk,spent,dif=score(c,v,r,x)
            emax=max(emax,dif)
            a,h,b,s,k,m=x
            assert np.max(spent)<=M+1.e-6
            assert risk.min()>=floor-1.e-11
            if kind=='complete' and cut==0:full=risk
            if kind=='complete':assert np.max(abs(h))<1.e-9 and np.array_equal(k,m)
            gain,se,l,u=interval(1.-risk/T)
            gap,gs,gl,gu=interval((full-risk)/T)
            rec=dict(cost=tag,noise=noise,r=r,method=kind,cut=cut,mean_bill=spent.mean(),mean_mse=risk.mean(),
                 full_oracle=T,best=1-best/T,best_nonnegative=1-kref/T,best_raw=1-fixed/T,best_forced=1-floor/T,
                 optimal_slope=r/math.sqrt(.2),mean_slope=(s@P).mean(),mean_heavy_slope=s[:,-1].mean(),
                 heavy_k=k[:,-1].mean(),heavy_m=m[:,-1].mean(),
                 margin=gain,mc_se=se,lo=l,hi=u,vs_full=gap,vs_full_lo=gl,vs_full_hi=gu)
            rows.append(rec)
            metrics.append(np.stack([risk,spent],1))
            design.append(np.stack([k,m],1).astype('i4'))
    return rows,np.stack(metrics),np.stack(design),time.perf_counter()-start,emax
def main():
    DIR.mkdir(exist_ok=True,parents=True)
    signs=np.random.default_rng(SEED).normal(size=(2,N,5,8,DIM))
    target=DIR/'gaussian.npz'
    if not target.exists():
        with target.open('xb') as h:np.savez_compressed(h,innovations=signs)
    with np.load(target) as a:assert np.array_equal(a['innovations'],signs)
    data=[];emax=0.
    for c,v in itertools.product('ABCD','GHI'):
        file=DIR/f'{c}_{v}.npz'
        if file.exists():
            with np.load(file) as a:rows=json.loads(str(a['rows']));sec=float(a['sec']);d=float(a['error'])
        else:
            rows,z,k,sec,d=run(c,v,signs)
            with file.open('xb') as h:np.savez_compressed(h,rows=json.dumps(rows),scores=z,counts=k,sec=sec,error=d)
        print(c,v,len(rows),round(sec,3),flush=True)
        emax=max(emax,d)
        data+=rows
    assert len(data)==len(EVALS)
    write_table(DIR/'front.csv',data)
    write_json(DIR/'protocol.json',dict(seed=SEED,pilots=N,n=NZ,z=Z,maxerr=emax,dim=DIM,
        files='local row order. scores = [MSE contribution, actual bill], counts = [k,m] by group'))
    for r in data:
        if r['cost']=='D' and r['noise']=='H' and r['method']=='signed' and not r['cut']:
            print(r['r'],np.round([r[k] for k in ('best','best_nonnegative','best_raw','margin','lo','hi')],5))
if __name__=='__main__':main()
