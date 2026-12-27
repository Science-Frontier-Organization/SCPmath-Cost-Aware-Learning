"""Does allowing extra stopping points change a sharp comparison? Offline construct only."""
import numpy as np
from collections import Counter
import json
from certificate_check import DEFAULT
from token_bounds import Problem
from token_calibration import Law
from utils import write_json,write_table,hash_of
from switch_check import story_masses
from chain import flops,UNIT
OUT=DEFAULT/'mesh'
class Grid(Problem):
    def __init__(self,L,p,lam,width):
        self.L=L;self.p=p
        self.kind='stop';self.lam=lam
        t=np.minimum(L[:,None],np.arange(1,int(np.ceil(max(L)/width))+1)*width)
        prev=np.zeros_like(t);prev[:,1:]=t[:,:-1]
        self.t=t;self.prev=prev;self.live=t>prev
        self.last=self.live&(t==L[:,None])
        self.c=(flops(t)-flops(prev))/UNIT
        self.F=flops(t)/UNIT
        self.r=t/(t+lam)
        self.max_r=self.r.max()
        self.k=1+np.arange(t.shape[1])
        self.c1=self.c[:,0]
        assert abs(p.sum()-1.)<1.e-10 and min(p)>0. and self.c1.min()>0.
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    hist=json.loads((DEFAULT/'witness.json').read_bytes())['lengths']
    masses,N=story_masses(hist)
    L=np.array(list(masses));p=np.array([x/N for x in masses.values()])
    lam=1024;n=4
    Q=10**16;V=10**12
    known=Problem(L,p,lam,'full').optimal_relaxation(0.)[-1]
    rows=[];laws=[]
    for width in [512,256,192,128,96,64,48,32,24,16,8,4]:
        pr=Grid(L,p,lam,width)
        for rho in (1.45,1.50,1.55,1.60):
            term=pr.upper(n,np.inf,rho)
            rows.append(dict(grid=width,**term,free=known,estimated_gain=1.-term['upper']/known))
            print(width,rho,term['upper'],term['states'],flush=True)
        if width not in (32,16):continue
        z=pr.optimal_relaxation(1.60)[0]
        rule,fee=pr.rule(z)
        q=[max(1,int(y*Q+.5)) for y in rule.p]
        q[np.argmax(q)]+=Q-sum(q)
        assert min(q)>0 and sum(q)==Q
        law=Law(np.array(q,dtype=float)/Q,rule.t,rule.last,p,lam)
        v,j,*_=law.solve(n,np.inf)
        u=[int(y*V+.5) for y in (v-v.min())]
        X=[[int(L[i]),int(t),a,b] for i,t,a,b in zip(law.group,law.t,q,u)]
        laws.append(dict(step=width,law=X))
    pr=Grid(L,p,lam,1)
    z,g,price,H=pr.optimal_relaxation(1.5)
    path=OUT/'plan.json'
    write_json(path,dict(Q=Q,V=V,cases=laws,gamma=str(g*(1-1.e-9))))
    write_table(OUT/'trials.csv',rows)
    print('all grids',g,price,H)
    write_json(OUT/'source.json',dict(generator=hash_of(__file__),file=hash_of(path),previous=hash_of(DEFAULT/'witness.json')))
if __name__=='__main__':main()
