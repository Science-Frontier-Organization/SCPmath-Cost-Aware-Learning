"""Joint descent for several PSD tests against uniform full sampling, and convexity diagnostics."""
import itertools,math
import numpy as np
from utils import table,write_table,write_json,ratio,best
from tree import Forest

def game(A):
    """Finite game max_{prefix action mixture} min_{two metrics}. Return primal and dual witnesses."""
    A=np.asarray(A)
    s=A[:,0]-A[:,1]
    b=A[:,1]
    i,j=np.triu_indices(len(A),1)
    ok=np.abs(s[i]-s[j])>1.e-14
    i=i[ok];j=j[ok]
    u=(b[j]-b[i])/(s[i]-s[j])
    u=np.r_[0.,1.,u[(u>=0)&(u<=1)]]
    grid=(s[:,None]*u+b[:,None]).max(0)
    h=u[grid.argmin()]
    val=grid.min()
    acts=np.where(s*h+b>val-1.e-10)[0]
    left=acts[np.argmin(s[acts])]
    right=acts[np.argmax(s[acts])]
    w=np.zeros(len(A))
    if h<1.e-10:w[right]=1
    elif h>1-1.e-10:w[left]=1
    elif s[right]-s[left]<1.e-12:w[left]=1
    else:
        w[left]=np.clip(s[right]/(s[right]-s[left]),0.,1.)
        w[right]=1-w[left]
    assert abs(min(w@A)-val)<1.e-8 and abs(max(A@[h,1-h])-val)<1.e-9
    return val,w,h
def real():
    src=table('grad/cuts.csv')
    alloc=table('grad/allocations.csv')
    states=table('grad/states.csv')
    out=[]
    for t in ('0','1024','2048','4096'):
        for measure in ('identity','diagonal'):
            for by in (False,True):
                info=[]
                for name in (measure,'direction'):
                    state=next(z for z in states if z['state']==t and z['metric']==name)
                    C,V=float(state['mean_cost']),float(state['var'])
                    moment={}
                    if by:
                        for z in alloc:
                            if z['state']!=t or z['metric']!=name:continue
                            n=int(z['n'])
                            K,h=int(z['K']),int(z['h'])
                            if n<20 or K<=h:continue
                            moment[K,h]=(n/512*(K-h)/C,n/512*float(z['raw'])/V)
                    else:
                        for z in src:
                            if z['state']!=t or z['metric']!=name or int(z['h'])>6:continue
                            moment[0,int(z['h'])]=float(z['s']),float(z['r'])
                    info.append(moment)
                keys=sorted(info[0])
                s=np.array([info[0][a][0] for a in keys])
                r=np.array([[info[i][a][1] for i in range(2)] for a in keys])
                margin=s[:,None]-r
                value,w,dual=game(margin)
                best_gain=0.;eta=0.;detail=[0.,0.]
                # Stationary choices only try small neighborhoods of a descent direction.
                # Apply each witness action (possibly two on the same path) as a conditional reduction.
                for step in np.linspace(.002,.87,435):
                    work=1.
                    var=np.ones(2)
                    p={}
                    for j in np.flatnonzero(w>0):
                        K,h=keys[j]
                        prev=p.get(K,1.)
                        p[K]=prev*(1-step*w[j])
                        work-=(prev-p[K])*s[j]
                        var+=(1./p[K]-1./prev)*r[j]
                    improve=1-work*var
                    if min(improve)>best_gain:
                        best_gain=min(improve)
                        eta=step
                        detail=improve
                assert (best_gain>1.e-10)==(value>1.e-6) or abs(value)<2.e-5
                out.append(dict(state=t,first=measure,second='direction',cost_known=by,count=len(keys),
                    best_single_margin=margin.min(1).max(),maxmin=value,dual_first=dual,dual_second=1-dual,
                    active='|'.join('%s:%s:%.10g'%(*keys[j],w[j]) for j in np.flatnonzero(w>1.e-10)),
                    step=eta,save_first=detail[0],save_second=detail[1],worst_save=best_gain))
    write_table('grad/robust.csv',out)
    for x in out:print(x['state'],x['first'],x['cost_known'],x['count'],round(x['maxmin'],6),round(x['worst_save'],5))
def convexity():
    rng=np.random.default_rng(71199)
    tests=[]
    for _ in range(600):
        p=rng.dirichlet(np.ones(3))
        c=rng.uniform(.1,3,9)
        means=rng.normal(size=(3,4))
        g=p@means
        G=np.outer(g,g)
        noise=rng.normal(size=(9,4,4))
        R=noise@np.swapaxes(noise,-1,-2)
        R[:3]+=np.einsum('n,ni,nj->nij',p,means,means)
        D=R.copy()
        D[:6]-=R[3:]
        def objective(u):
            return np.tensordot(u,D,1)-G/(p@(1/u[:3]))
        def draw():
            x=np.exp(rng.normal(size=9))
            x[3:]=rng.uniform(1,6,6)
            x[3:6]*=x[:3]
            x[6:]*=x[3:6]
            x*=c@(1/x)
            assert np.isclose(c@(1/x),1.)
            return x
        a,b=draw(),draw()
        w=rng.uniform(.1,.9)
        y=w*a+(1-w)*b
        sl=c@(1/y)
        X=objective(y)
        err=np.linalg.eigvalsh(w*objective(a)+(1-w)*objective(b)-X).min()
        assert sl<=1+1.e-10 and np.linalg.eigvalsh(X).min()>=-1.e-10 and err>-1.e-8
        assert np.allclose(objective(y*sl),X*sl)
        tests.append(err)
    # Two anti-aligned observable branches. No single event suffices, both jointly do.
    A=np.array([[.36-.50,.36-.05],[.36-.05,.36-.50]])
    v,w,h=game(A)
    assert min(A.max(0))>0 and max(A.min(1))<0 and np.isclose(v,.085)
    q,r=best(.72,.55)
    record=dict(seed=71199,cases=len(tests),min_eigenvalue=min(tests),example_dual=h,
                example_flow=w,common_margin=v,q=q,common_save=1-r,blocked=game(.36-np.array([[.5,.02],[.4,.03]]))[0])
    print(record)
    write_json('robust_checks.json',record)
if __name__=='__main__':
    convexity()
    real()
