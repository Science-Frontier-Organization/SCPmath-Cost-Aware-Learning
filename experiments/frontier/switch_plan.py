"""Propose rational certificates for an exact change in sign vs the free batch-size IID frontier.
These floating-point calculations are heuristic. Only switch_check.py certifies the signs.
"""
from pathlib import Path
import json,math
import numpy as np
from certificate_check import DEFAULT,U,work,story_masses
from utils import write_json,hash_of
OUT=DEFAULT/'switch'
S=10**12
Q=10**16
def dual(L,mu,b,end,u,eta,v0=.00335):
    n=4;lam=1024
    t=L.astype(float)
    r=t/(lam+t);g=r-b
    D=2*r.max()+(n-2)*end
    cap=work(t)/U+eta*g-(n-1)*u*u*((end-4*v0/D)*g**2+2*v0**2/D)
    c=u*g
    assert cap.min()>0
    V=c+np.sqrt(cap/r)-2.e-8
    H=np.zeros_like(t)
    curves=[[] for _ in L]
    for i in range(len(t)):
        if t[i]<=64:curves[i]=[int(round(V[i]*S))]
    for j in range(64,512,64):
        i=np.searchsorted(t,j)
        assert t[i]==j
        seg=(t>j)&(t<=j+64)
        keep=t[seg]
        a=j*keep/(lam*(keep-j))
        r1=r[seg];c1=c[seg];v1=V[seg]
        dist=cap[seg]-H[i]-a*r1/(a+r1)*(c1-V[i])**2
        track=v1>V[i]
        assert not track.any() or dist[track].min()>0
        sol=(r1*c1+a*V[i])/(r1+a)+np.sqrt(np.maximum(0.,dist)/(a+r1))-2.e-8
        V[seg]=np.where(track,sol,v1)
        H[seg]=np.where(track,H[i]+a*(sol-V[i])**2,0.)
        for k,active in zip(np.flatnonzero(seg),track):
            a1=int(round(V[k]*S))
            curves[k]=(curves[i]+[a1]) if active else [a1]*(len(curves[i])+1)
    assert all(len(row)==(l+63)//64 for row,l in zip(curves,L))
    return max(0.,mu@V-u*(end-b))**2,curves

knots=np.array([[.225,7.5,-14],[.228,7.5,-15],[.230,7.4,-15.5],[.232,7.25,-16.2],
   [.234,7.13,-16.95],[.236,7.063,-18],[.238,7,-19],[.240,6.95,-20],[.242,6.85,-21],
   [.244,6.6,-22],[.25,6,-26.5],[.255,5.5,-34],[.26,3.5,-35],[.270,2,-30]])
def choose(b):
    return tuple(round(float(np.interp(b,knots[:,0],knots[:,i])),4) for i in [1,2])
def mesh(L,mu,goal=29.1622):
    lo=.225;rows=[]
    while lo<.27-1.e-12:
        u,eta=choose(lo)
        w,_=dual(L,mu,lo,lo,u,eta)
        step=math.floor(min(.005,(w-goal)/92)*1.e6)
        assert step>0
        hi=min(.27,round(lo+step/1.e6,6))
        price,curves=dual(L,mu,lo,hi,u,eta)
        assert price>29.16245
        rows.append(dict(lower=str(lo),upper=str(hi),u=str(u),eta=str(eta),v0='0.00335',f=curves))
        lo=hi
    price,curves=dual(L,mu,.27,1/3,0.,-5.,0.)
    assert price>29.25
    rows.append(dict(lower='0.27',upper='1/3',u='0',eta='-5',v0='0',f=curves))
    return rows
def upper(L,mu,lam,n,rho):
    # Positive rational endpoint masses. The checker constructs a different, explicit estimator
    # from just the law and an auxiliary variance. No linear solver or iterative fit required.
    t=np.minimum(L[:,None],np.arange(1,9)[None,:]*64).astype(float)
    H=1+rho
    s=(H+lam/L[:,None])**2*t/(lam+H*t)
    d=np.diff(s,axis=1,prepend=0.)
    c=np.diff(work(t)/U,axis=1,prepend=0.)
    lo=0.;hi=20.
    for _ in range(58):
        a=(lo+hi)/2
        w=np.sqrt((s/(rho+a*work(t)/U)).max(1))
        if mu@w>1:lo=a
        else:hi=a
    z=mu[:,None]*np.minimum(w[:,None],np.sqrt(d/np.where(c>0,c*a,1.)))
    z[:,0]=mu*w
    P=z-np.c_[z[:,1:],np.zeros(len(mu))]
    use=P>1.e-15
    i,j=np.where(use)
    weight=[max(1,int(round(x*Q))) for x in P[use]]
    weight[np.argmax(weight)]+=Q-sum(weight)
    assert min(weight)>0
    X=[[int(L[k]),int(t[k,h]),p] for k,h,p in zip(i,j,weight)]
    return dict(lam=lam,n=n,rho=str(rho),law=X)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    prev=DEFAULT/'witness.json'
    hist=json.loads(prev.read_bytes())['lengths']
    mass,den=story_masses(hist)
    L=np.array(list(mass))
    mu=np.array([mass[l]/den for l in L])
    rows=mesh(L,mu)
    upper_laws=[upper(L,mu,512,2,3.1),upper(L,mu,1024,5,1.5)]
    out=OUT/'plan.json'
    with out.open('x',encoding='utf8') as f:
        json.dump(dict(S=S,Q=Q,hist=hist,intervals=rows,upper=upper_laws),f,separators=(',',':'))
    print('intervals',len(rows),'settings',[len(k['law']) for k in upper_laws],flush=True)
    write_json(OUT/'source.json',dict(plan=hash_of(out),source=hash_of(__file__),previous=hash_of(prev)))
if __name__=='__main__':main()
