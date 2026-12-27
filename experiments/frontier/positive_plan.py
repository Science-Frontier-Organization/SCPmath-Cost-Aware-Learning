"""Additional rational plans to audit sign constraints on marginal calibration."""
from certificate_plan import ROOT,Problem,Law
from utils import read_json,hash_of,write_json
from certificate_check import story_masses
from marginal_policy import multiplier
import numpy as np
OUT=ROOT/'positive'
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    src=read_json(ROOT/'witness.json')
    Q,V=src['Q'],src['V']
    counts,N=story_masses(src['lengths'])
    L=np.array(list(counts));p=np.array([s/N for s in counts.values()])
    new=[]
    for lam,n in [(1024,5),(512,16),(512,12),(512,10)]:
        pr=Problem(L,p,lam,'stop')
        rho=multiplier('marginal',n,lam)*(1.+lam/512)/(n-1)
        z=pr.optimal_relaxation(rho)[0]
        law,fee=pr.rule(z)
        q=[max(1,int(a*Q+.5)) for a in law.p]
        q[np.argmax(q)]+=Q-sum(q)
        assert min(q)>0 and sum(q)==Q
        law=Law(np.array(q,dtype=float)/Q,law.t,law.last,p,lam)
        v,j,*_=law.solve(n,np.inf)
        pot=[int(round((s-v.min())*V)) for s in v]
        X=[[int(L[g]),int(t),a,b] for g,t,a,b in zip(law.group,law.t,q,pot)]
        print(lam,n,len(X),rho,j*fee)
        new.append(dict(n=n,lam=lam,law=X))
    write_json(OUT/'plan.json',dict(cases=new,Q=Q,V=V,main=hash_of(ROOT/'witness.json'),
                  mesh=hash_of(ROOT/'mesh'/'plan.json'),source=hash_of(__file__)))
if __name__=='__main__':main()
