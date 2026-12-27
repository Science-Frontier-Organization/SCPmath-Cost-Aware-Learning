"""Hard cap, random count pairs and unknown gap. Analytic dual, exact rational signs."""
from fractions import Fraction as F
from math import inf
import numpy as np
from utils import write_table,write_json
from countlaw import DEST
def frontier(a,c,B,u,b,d):
    assert B>=a+c and u>0 and d>0
    n0=B//a
    menu=[]
    for m in range(1,B//(a+c)+1):
        n=(B-c*m)//a
        # f(z)=zeta+slope*(z-1)+curv*(z-1)^2
        zeta=u*b*b/n+d/m
        slope=2*(d/m-u*b*(1-b)/n)
        curv=u*(1-b)**2/n+d/m
        menu.append((n,m,zeta,slope,curv))
    N,M,best,sl,_=min(menu,key=lambda t:t[2])
    crit=best-u/n0-sl
    at=(n0,0)
    for n,m,v,t,k in menu:
        if v>best:r=(sl-t)**2/(4*(v-best))-k
        else:r=inf if sl!=t else -inf
        if r>crit:crit=r;at=(n,m)
    return n0,menu,(N,M,best,sl,crit,*at)
def mixture(n0,menu,u,D):
    u=float(u)
    D=float(D)
    raw=np.array(menu,float)
    n,m,v,t,k=raw.T
    k=k+D
    B=np.argmin(v)
    def dual(l):
        vals=np.r_[v-(l-t)**2/(4*k),u/n0+D+l]
        grad=np.r_[(t-l)/(2*k),1.]
        return vals,grad
    # Each entry is the minimum of f(z)-l*(z-1), derivative=1-z.
    lo=t.min()-1.
    hi=t.max()+1.
    while True:
        s,g=dual(hi)
        if g[s.argmin()]<=0:break
        hi=2*hi+1 if hi>0 else 1.
    for _ in range(68):
        z=.5*(lo+hi)
        s,g=dual(z)
        if g[s.argmin()]>0:lo=z
        else:hi=z
    val,g=dual(.5*(lo+hi))
    if abs(v[B]-val.min())<1.e-13:
        return dict(optimum=v[B],dual=val.min(),dualgap=v[B]-val.min(),l=t[B],prob=1.,n1=int(n[B]),m1=int(m[B]),
                      z1=1.,n2=int(n[B]),m2=int(m[B]),z2=1.)
    # The two active slopes bracket the target.
    active=np.flatnonzero(val<val.min()+1.e-10)
    i=active[np.argmax(g[active])]
    j=active[np.argmin(g[active])]
    assert g[i]>=-1.e-10 and g[j]<=1.e-10 and g[i]>g[j]
    p=-g[j]/(g[i]-g[j])
    assert -1.e-9<=p<=1+1.e-9
    n=np.r_[n,n0];m=np.r_[m,0.]
    z=1.-g
    assert abs(p*z[i]+(1-p)*z[j]-1.)<1.e-12
    def cost(h):
        if m[h]==0.:return u/n0+D
        return v[h]-g[h]*t[h]+k[h]*g[h]**2
    primal=p*cost(i)+(1.-p)*cost(j)
    assert abs(primal-val.min())<2.e-10
    return dict(optimum=primal,dual=val.min(),dualgap=primal-val.min(),l=.5*(lo+hi),prob=p,n1=int(n[i]),
           m1=int(m[i]),z1=z[i],n2=int(n[j]),m2=int(m[j]),z2=z[j])

def case(a,c,B,u,b,d,D):
    n0,menu,geo=frontier(a,c,B,u,b,d)
    n,m,v,l,t,i,j=geo
    full=(u*b*b+d)/(B//(a+c))
    res=mixture(n0,menu,u,D)
    opt=res['optimum']
    assert opt<=v+1.e-10 and v<=full
    assert max(res['n1']*a+res['m1']*c,res['n2']*a+res['m2']*c)<=B
    r=d/(u*b*b+d)
    if r>=F(c,a+c):low=(u*b*b+d)*(a+c)/B
    else:low=(np.sqrt(float(u*b*b*a))+np.sqrt(float(d*c)))**2/B
    assert opt>=low-1.e-10
    if t<=D:assert abs(opt-v)<2.e-10
    else:assert opt<v+1.e-12
    return dict(a=a,c=c,B=B,u=u,beta=b,d=d,D2=D,s=F(c,a+c),r=r,full=full,
                full_n=B//(a+c),n=n,m=m,deterministic=v,l0=l,critical=t,other_n=i,other_m=j,
                strict=int(t>D),beats_full=int(t>D or v<full),strict_det=int(v<full),
                lower=float(low),det_gain=float(1-v/full),gain=1.-opt/float(full),added=1-opt/float(v),
                expected_bill=res['prob']*(res['n1']*a+res['m1']*c)+(1-res['prob'])*(res['n2']*a+res['m2']*c),
                **res)
def main():
    DEST.mkdir(exist_ok=True,parents=True)
    data=[]
    for a,c in [(3,7),(4,6),(2,3),(1,2)]:
        for B in range(a+c,10*(a+c)+1):
            for ib in (-8,-5,0,2,5,6,7,8,9):
                b=F(ib,10);d=1-b*b
                for D in (F(0),F(1,10),F(3)):
                    data.append(case(a,c,B,F(1),b,d,D))
    rate=[]
    for a,c,B,b in [(3,7,20,F(4,5)),(3,7,40,F(7,10)),(4,6,82,F(3,5)),(3,7,32,F(-7,10))]:
        for D in (F(0),F(1,100),F(1,10),F(1,2),F(1),F(2),F(41,20),F(3)):
            z=case(a,c,B,F(1),b,1-b*b,D)
            rate.append(z)
            if D in (0,F(1,10),3):print(a,c,B,b,D,z['critical'],round(z['gain']*100,6),
                   [(z[f'n{i}'],z[f'm{i}'],round(z[f'z{i}'],6)) for i in (1,2)],round(z['prob'],6))
    stat=dict(systems=len(data),maxgap=max(abs(t['dualgap']) for t in data),strict=sum(z['strict'] for z in data),
              new=sum(z['beats_full']-z['strict_det'] for z in data),
              no_slack=sum(int(z['B']%(z['a']+z['c'])==0 and z['r']>=z['s'] and z['beats_full']) for z in data))
    assert not stat['no_slack']
    print(stat)
    write_table(DEST/'hard.csv',data)
    write_table(DEST/'hard_examples.csv',rate)
    write_json(DEST/'hard_check.json',stat)
if __name__=='__main__':main()
