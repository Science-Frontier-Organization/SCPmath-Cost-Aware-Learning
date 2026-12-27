"""Positive interpolation of an unbiased pair kernel. Inputs are probabilities and scalar masses.
No gradients or labels enter these weights. All details of the finite solve are retained.
"""
from balance_flow import DEST,records,Envelope
from causal_data import Segments
from utils import write_table,write_json
import numpy as np
GRID=24
TAG=('length05','length085','effects_512','effects_full_512','effects_1024','effects_full_1024')
def interp(m,k):
    h=np.searchsorted(k,m,side='right').clip(1,len(k)-1)
    x=(m-k[h-1])/(k[h]-k[h-1])
    J=np.stack([h-1,h],axis=1)
    U=np.stack([1-x,x],axis=1)
    assert U.min()>-1.e-10 and np.max(abs((U*k[J]).sum(1)-m))<1.e-12
    return J,U
def law(p,m,cells=GRID,refine=False):
    # Endpoints include exact extrema. Drop zero-mass grid knots.
    z=np.linspace(m.min(),m.max(),cells+1)
    if refine:z=np.unique(np.r_[z,np.geomspace(m.min(),m.max(),10)])
    j,u=interp(m,z)
    P=np.bincount(j.ravel(),(u*p[:,None]).ravel(),minlength=len(z))
    take=P>1.e-16
    z,P=z[take],P[take]
    j,u=interp(m,z)
    assert abs(P.sum()-1)<1.e-10 and abs(P@z-1.)<1.e-10
    w=np.zeros((len(p),len(z)))
    w[np.arange(len(p))[:,None],j]=u
    assert np.max(abs(w.T@p-P))<1.e-11
    return z,P,j,u
def solve(z,p):
    # Projection dual. u_i-u_j is clipped at [-1,1]. Gauge p'u=0.
    n=len(p)
    assert Envelope(p,z,2).gap0<1.e-11
    y=z-1.
    v=y.copy()
    def score(v):
        x=v[:,None]-v[None,:]
        r=np.clip(x,-1,1)
        f=r@p-y
        val=.5*p@((x*r-.5*r*r)@p)-(p*y)@v
        return r,f,val
    trace=[]
    for j in range(501):
        r,f,c=score(v)
        trace.append([j,c,abs(f).max()])
        if abs(f).max()<1.e-12:break
        active=(abs(r)<1.)*p[None,:]
        A=np.diag(active.sum(1))-active+p[None,:]
        a=np.linalg.solve(A+1.e-11*np.eye(n),f)
        if np.max(abs(a))>1.e5:a=f
        k=1.
        while k>1.e-8:
            nv=v-k*a
            nv-=p@nv
            nr,nf,nc=score(nv)
            if nc<=c-1.e-4*k*((p*f)@a)+1.e-16:break
            k*=.5
        v=nv
    assert abs(f).max()<1.e-10,(len(z),j,abs(f).max())
    assert np.max(abs(r+r.T))<1.e-13
    return v,r,np.array(trace)
def kernel(p,m,cells=GRID):
    z,a,j,w=law(p,m,cells)
    if Envelope(a,z,2).gap0>1.e-11:
        z,a,j,w=law(p,m,cells,True)
    v,r,t=solve(z,a)
    h=(r@a)[j]
    err=np.max(abs((h*w).sum(1)+1.-m))
    assert err<1.e-10
    return z,a,j,w,v,r,t,err
def apply(m,z,r):
    # Drop-in use for fixed-size iid batches. Each Y_i = Z_i/M_i.
    i,w=interp(m,z)
    v=np.zeros((len(m),len(z)))
    v[np.arange(len(m))[:,None],i]=w
    n=len(m)
    out=(1.+(v@r@v.T).sum(1)/(n-1))/n
    assert abs(out.sum()-1)<1.e-12 and np.min(out)>=-1.e-12 and np.max(out)<=2./n+1.e-12
    return out
def workload(p,m,L,C,V,r,j,w,lam):
    # Work-normalized MSE in the random-effects proxy with common mean. 
    # Conditional variance of each normalized observation Y=Z/M equals 1+lambda sum a_i^2/M^2.
    S=1.+lam*V/(m*m)
    assert np.min(S-1.-lam/L)>-1.e-6
    x=np.zeros((len(p),len(r)))
    x[np.arange(len(p))[:,None],j]=w
    sr=x.T@(p[:,None]*x)
    q=(x@r)
    k=1.+(m-1.)*2+((q@sr)*q).sum(1)
    # k_i=E[(1+r_ij)^2|i].
    va=p@((m-1.)**2)
    bill=p@C
    inf=(p@(m*m*S))*bill
    jack=va*(p@S)*bill
    jack_unif=va*(p@(1.+lam/L))*bill
    pair=(p@((k-m*m)*S))*bill
    assert pair>=-1.e-8 and jack>=jack_unif-1.e-8
    return inf,jack,pair,jack_unif
def main():
    (DEST/'pairs').mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(948641)
    detail=[];params=[];same=[]
    for name in ('train','test'):
        d=Segments(name)
        for tag,p,m,L,C,sq in records(d):
            if tag=='uniform':
                jack=pair=uniform=None
            else:
                z,a,j,u,v,r,t,err=kernel(p,m)
                vals=dict(z=z,p=a,dual=v,r=r,trace=t,plans=p,mass=m,t=L,C=C,sq=sq,j=j,u=u)
                path=DEST/'pairs'/f'{name}_{tag}.npz'
                if not path.exists():
                    with path.open('xb') as f:np.savez_compressed(f,**vals)
                with np.load(path) as f:
                    for key,x in vals.items():assert np.allclose(f[key],x,atol=1.e-12)
                for n in (2,3,4,8,16):
                    for _ in range(100):
                        ids=rng.choice(len(m),n,p=p)
                        weights=apply(m[ids],z,r)
                print(name,tag,len(z),len(t),err,flush=True)
                params.append(dict(split=name,method=tag,n=len(z),iterations=len(t),err=err,
                  pair_max=np.max(1+r),pair_min=np.min(1+r),mmin=m.min(),mmax=m.max(),work=p@C))
            for lam in [128,256,512,1024,2048,4096,8192]:
                if tag=='uniform':base=(p@(1.+lam/L))*(p@C);jack=pair=uniform=0.
                else:base,jack,pair,uniform=workload(p,m,L,C,sq,r,j,u,lam)
                for n in (2,3,4,6,8,12,16,32,64):
                    detail.append(dict(split=name,method=tag,lam=lam,n=n,limit=base,positive=base+pair/(n-1),
                         signed=base+jack/(n-1),uniform_control=base+uniform/(n-1)))
    for v in detail:
        if v['split']!='train' or v['method'] not in ('effects_512','effects_1024'):continue
        others=[r for r in detail if r['split']=='train' and r['lam']==v['lam'] and r['n']==v['n'] and
                 r['method'] not in ('effects_512','effects_1024')]
        for k in ('limit','positive','signed','uniform_control'):
            best=min(others,key=lambda r:r[k])
            each=min(others,key=lambda r:min(r[z] for z in ('positive','signed','uniform_control')))
            floor=min(each[z] for z in ('positive','signed','uniform_control'))
            same.append(dict(method=v['method'],n=v['n'],lam=v['lam'],correction=k,candidate=v[k],
                        baseline=best['method'],base_value=best[k],gain=1.-v[k]/best[k],
                        limit_gain=1.-v[k]/min(r['limit'] for r in others),
                        vs_best_any=1.-v[k]/floor))
    for file,rows in [('parameters',params),('work',detail),('gain',same)]:write_table(DEST/'pairs'/(file+'.csv'),rows)
if __name__=='__main__':main()
