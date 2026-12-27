"""Produce proposed witnesses for a standard-library-only integer and rational verification.
The solver is not trusted by certificate_check.py. The generated numbers are hints, not bounds.
"""
import numpy as np
from collections import Counter
from utils import write_json,read_json,hash_of,table
from token_bounds import Problem,Segments,DEST
from token_calibration import Law
ROOT=DEST/'proof'
def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    data=Segments('train')
    freq=Counter(map(int,data.story_lengths))
    p=np.bincount(data.L,data.targ)
    L=np.flatnonzero(p)
    p=p[L];p/=p.sum()
    rows=table(DEST/'bounds.csv')
    witnesses=[]
    Q=10**16
    V=10**12
    for b in rows:
        lam,n=int(b['lam']),int(b['n'])
        if b['d']!='inf' or n not in (2,4,8):continue
        tag=b['kind']
        pr=Problem(L,p,lam,tag)
        z=pr.optimal_relaxation(float(b['rho']))[0]
        law,work=pr.rule(z)
        q=[max(1,int(y*Q+.5)) for y in law.p]
        q[np.argmax(q)]+=Q-sum(q)
        assert min(q)>0 and sum(q)==Q
        # Re-optimize for the rationalized assignment to reduce the residual.
        law=Law(np.array(q,dtype=float)/Q,law.t,law.last,p,lam)
        v,r,*_=law.solve(n,np.inf)
        u=[int(y*V+.5) for y in (v-v.min())]
        x=[[int(L[i]),int(t),a,b] for i,t,a,b in zip(law.group,law.t,q,u)]
        witnesses.append(dict(lam=lam,n=n,kind=tag,law=x))
        print(tag,lam,n,len(x),min(q),max(u)/V,work*r,flush=True)
    write_json(ROOT/'witness.json',dict(Q=Q,V=V,
              lengths=[[int(y),int(freq[y])] for y in sorted(freq)],cases=witnesses))
    write_json(ROOT/'source.json',dict(candidate=hash_of(__file__),bounds=hash_of(DEST/'bounds.csv'),
                         proof=hash_of(ROOT/'witness.json'),histogram='training story lengths in prediction positions'))
if __name__=='__main__':main()
