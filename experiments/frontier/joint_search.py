"""Exploratory optimization of the endpoint distribution. Trial proposals are upper bounds only.
All training rules are frozen independently. No training run reads these outputs.
"""
from token_bounds import Problem,Segments,DEST as PREV
from token_calibration import Law,laplace
from utils import hash_of,table,write_table,write_json
from pathlib import Path
import numpy as np,math,argparse
DEST=PREV/'local'
def readout(z):
    return z-np.c_[z[:,1:],np.zeros(len(z))]
def objective(pr,z,n,score=True):
    q=readout(z)
    live=q>1.e-16
    assert np.min(q)>-1.e-14
    p=q[live]
    assert abs(p.sum()-1)<1.e-10
    law=Law(p/p.sum(),pr.t[live],pr.last[live],pr.p,pr.lam)
    v,val,err,its=law.solve(n,np.inf)
    fee=(z*pr.c).sum()
    if not score:return fee*val
    # Dual field values at the old endpoints fill the missing intervals continuously.
    fields=np.zeros_like(q)
    fields[live]=law.fields(v)
    for k in range(q.shape[1]-2,-1,-1):
        rows=pr.live[:,k]&(~live[:,k])
        fields[rows,k]=fields[rows,k+1]
    w=pr.t-pr.prev
    u=(w*fields).cumsum(1)/pr.t
    assert np.max(abs(u[live]-v))<1.e-7
    norm=(w*fields**2).cumsum(1)-pr.t*u*u
    direct=norm/pr.lam+pr.r*u*u
    # Endpoint conditional moments by the exponential transform, reducing to 512 costs.
    r=law.r;rv=r*v;P=law.p
    t,h=laplace(n,r,20)
    times=np.unique(pr.t[pr.live])
    rr=times/(pr.lam+times)
    X=np.exp(-rr[:,None]*t)
    code=np.searchsorted(times,law.t)
    def moment(y):
        return np.bincount(code,P*y,minlength=len(rr))@X
    B=moment(1.);T=moment(rv);T2=moment(rv**2)
    K=n-1
    c1=X@(h*B**K)
    c2=X@(h*(K*T*B**(K-1)))
    tmp=K*T2*B**(K-1)
    if n>=3:tmp+=K*(K-1)*T**2*B**(K-2)
    c3=X@(h*tmp)
    idx=np.searchsorted(times,pr.t)
    shift=n-pr.r*u
    F=shift**2*c1[idx]-2*shift*c2[idx]+c3[idx]
    dual=2*pr.p@u[pr.last]+P@(F[live]/n-direct[live])
    assert abs(val-dual)<1.e-8
    marginal=pr.F*val+fee*(F-direct)
    grad=marginal-np.c_[np.zeros(len(q)),marginal[:,:-1]]
    grad*=pr.live
    return fee*val,grad,marginal,v,law,err
def projection(pr,z,b,h,step):
    # Weighted least squares on decreasing sequences with sum of roots fixed.
    live=pr.live
    base=z-step*b/h
    h=h*live
    a=(base*h).cumsum(1)
    d=h.cumsum(1)
    floor=pr.p*1.e-7
    def first(theta):
        sel=(a-theta)/d
        j=sel.argmax(1)
        idx=np.arange(len(j))
        return sel[idx,j],d[idx,j]
    theta=0.
    for _ in range(100):
        root,D=first(theta)
        x=np.maximum(root,floor)
        gap=x.sum()-1
        if abs(gap)<1.e-13:break
        active=root>floor
        if not active.any():
            theta=float(np.max(a))+min(0.,float(np.min(a)))-1.
        else:theta+=gap/np.sum(1./D[active])
    assert abs(x.sum()-1.)<1.e-11
    out=np.zeros_like(z);out[:,0]=x
    for j in range(1,z.shape[1]):
        # Recurse down the chain with the previous optimum as cap.
        den=d[:,j:]-d[:,j-1,None]
        mask=live[:,j]
        raw=(a[:,j:]-a[:,j-1,None])/np.where(den>0,den,1.)
        out[mask,j]=np.minimum(out[:,j-1],np.maximum(floor,raw.max(1)))[mask]
    assert np.all(readout(out)>=-1.e-13)
    return out
def improve(pr,n,z,steps):
    rows=[]
    rho=1.4/((n-1)*pr.max_r)
    D=pr.D(rho)
    alpha=1.
    for k in range(steps):
        val,b,raw,v,law,err=objective(pr,z,n)
        fee=(z*pr.c).sum()
        h=np.where(pr.live,2*fee*pr.p[:,None]**2*D/np.where(pr.live,z,1.)**3,1.)
        u=projection(pr,z,b,h,1.)
        slope=-np.sum((u-z)*b)
        assert slope>-1.e-8
        rows.append(dict(index=k,product=val,bill=fee,linear_decrease=slope,support=len(law.p),
                max_residual=err,step=alpha,kkt_min=float(np.min(raw[pr.live])),kkt_max=float(np.max(raw[readout(z)>1.e-12]))))
        if slope<1.e-13:break
        alpha=min(alpha*1.25,1.8)
        while alpha>1.e-6:
            cand=projection(pr,z,b,h,alpha)
            reduction=-np.sum((cand-z)*b)
            new=objective(pr,cand,n,False)
            if new<=val-.05*reduction:break
            alpha/=2.
        if alpha<=1.e-6:break
        z=cand
    val,b,raw,v,law,err=objective(pr,z,n)
    assert val<=rows[0]['product']+1.e-10
    return z,v,law,val,rows
def checks():
    rng=np.random.default_rng(470825)
    cases=0;worst=0;worst0=0;loss=0.
    for t in range(30):
        L=np.sort(rng.choice(np.arange(20,500),size=6,replace=False))
        p=rng.dirichlet(np.ones(len(L))+1)
        pr=Problem(L,p,float(rng.uniform(100.,900.)),'full' if t%5==1 else 'stop')
        n=int(rng.integers(2,8))
        z,_,_,_=pr.optimal_relaxation(1./((n-1)*pr.max_r))
        q=readout(z)
        val,b,r,*_=objective(pr,z,n)
        h=np.where(pr.live,rng.uniform(.2,5,z.shape),1.)
        assert np.max(abs(projection(pr,z,np.zeros_like(b),h,1.)-z))<1.e-10
        for i in range(8):
            dir=rng.normal(size=z.shape)*pr.live
            dir=dir-q*dir.sum()
            delta=np.flip(np.cumsum(np.flip(dir,1),1),1)
            a=projection(pr,z,-delta,h,.02)
            direction=a-z
            pred=np.sum(b*direction)
            eps=1.e-6
            y1=objective(pr,z+eps*direction,n,False)
            y2=objective(pr,z+eps*.5*direction,n,False)
            got=(4*(y2-val)-(y1-val))/eps
            worst=max(worst,abs(got-pred)/max(1.,abs(pred)))
            cases+=1
        zz,v,law,out,rows=improve(pr,n,z,12)
        loss=max(loss,out/val-1.)
    print('derivative test',cases,worst,loss)
    assert worst<5.e-5 and loss<1.e-10
    write_json(DEST/'test.json',dict(seed=470825,cases=cases,error=worst,max_increase=loss))
def run():
    x=Segments('train')
    p=np.bincount(x.L,x.targ)
    L=np.flatnonzero(p);p=p[L];p/=p.sum()
    before=table(PREV/'bounds.csv')
    results=[];logs=[]
    for lam in (1024,512):
        for n in (4,2,8,3,6,16):
            for kind in ('stop','full'):
                old=next(t for t in before if int(t['n'])==n and int(t['lam'])==lam and t['kind']==kind and t['d']=='inf')
                pr=Problem(L,p,lam,kind)
                initial=pr.optimal_relaxation(float(old['rho']))[0]
                z,v,law,val,rows=improve(pr,n,initial,50)
                assert abs(rows[0]['product']-float(old['upper']))<1.e-7
                prices=pr.certify(n,np.inf,val)
                check=law.solve(n,np.inf,32)[1]*(z*pr.c).sum()
                assert abs(check-val)<1.e-8
                h=dict(lam=lam,n=n,kind=kind)
                logs.extend(dict(**h,**a) for a in rows)
                root=DEST/f'{lam}_{n}_{kind}.npz'
                with root.open('xb') as handle:np.savez_compressed(handle,p=law.p,t=law.t,L=L[law.group],v=v,
                                   z=z,targets=p,lengths=L,product=val,iterations=len(rows))
                current=rows[0]['product']
                known=Problem(L,p,lam,'full').optimal_relaxation(0.)[-1]
                record=dict(**h,start=current,achieved=val,lower=prices[-1][1],improvement=1-val/current,
                    vs_free=1-val/known,steps=len(rows),last_descent=rows[-1]['linear_decrease'],
                    gap=1.-prices[-1][1]/val,active=len(law.p),cost=(z*pr.c).sum(),sha=hash_of(root))
                results.append(record)
                print(lam,n,kind,np.round([current,val,record['lower'],record['vs_free']*100],7),
                         len(rows),record['last_descent'],flush=True)
    write_table(DEST/'front.csv',results)
    write_table(DEST/'steps.csv',logs)
if __name__=='__main__':
    DEST.mkdir(exist_ok=True,parents=True)
    a=argparse.ArgumentParser()
    a.add_argument('task',choices=['checks','run'])
    globals()[a.parse_args().task]()
