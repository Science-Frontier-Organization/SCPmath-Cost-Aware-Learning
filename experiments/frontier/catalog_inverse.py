"""Paired finite-directory, same-gradient-error costs. All deployable choices use lengths only."""
from catalog_eval import Directory,METRICS,SCHEMES,Planner,DIR
from hard_catalog import hard_cap
from quotas import risk
from causal_data import Segments,SEQ
from chain import UNIT
from utils import write_table
import numpy as np,math
FRACS=(.20,.35,.50,.60,.65,.70,.75,.80,.90,.95)
def budget_for(v,N,c,goal):
    # Cost lower bound over continuous complete-sample counts, even granting expected prices.
    w=np.sqrt(np.maximum(0.,v/c))
    def solve(a):
        n=np.clip(w*a,1.,N)
        return float(v@(1./n-1./N)),float(n@c)
    if solve(0.)[0]<=goal:return solve(0.)[1]
    lo,hi=0.,float((N[w>0]/w[w>0]).max()+1)
    for _ in range(66):
        mid=.5*(lo+hi)
        if solve(mid)[0]>goal:lo=mid
        else:hi=mid
    assert solve(hi)[0]<=goal+1.e-9
    return solve(lo)[1]
def full_at(v,N,c,b):
    w=np.sqrt(np.maximum(0.,v/c))
    lo,hi=0.,float((N[w>0]/w[w>0]).max()+1)
    for _ in range(64):
        mid=(lo+hi)*.5
        if c@np.clip(w*mid,1,N)<b:lo=mid
        else:hi=mid
    return float(v@(1./np.clip(w*hi,1,N)-1./N))
def make_plan(d,p,frac,name):
    c=p.prices['expected']
    full=name.startswith('complete')
    V=next(v for a,_,_,_,v,_ in p.designs({}) if a==name)
    h=Planner(p.N,c,V,full)
    n=h.integer(h.maxbill*frac)
    increments=d.increments(False)
    last=[increments[ix,p.K[k]-1] for k,ix in enumerate(p.ix)]
    result=hard_cap(p.K,n,c,last)
    return n,result

def compare(d,populations,meta,n,plan,scheme='fine'):
    p=populations[scheme]
    N=p.N
    K=p.K
    opts=[(name,s.N,s.prices['expected'].sum(1)) for name,s in populations.items()]
    charge={a:b for a,b in plan.items() if a not in ('penalty','d')}
    out=[]
    for m,metric in enumerate(METRICS):
        v=p.raw[m]
        val=risk(v,n,N)
        diff=plan['penalty']@v[np.arange(len(K)),K-1]
        target=val+diff
        def ref(r):
            return min((budget_for(populations[a].S[m],j,c,r),a) for a,j,c in opts)
        b0,schem0=ref(val)
        b1,schem1=ref(target)
        a0,q0=min((full_at(populations[a].S[m],j,c,plan['cap']),a) for a,j,c in opts)
        out.append(dict(**meta,scheme=scheme,metric=metric,**charge,census=d.actual.sum()/UNIT,segments=d.n,
                    starts=n[:,0].sum(),completes=n[:,-1].sum(),mse=val,extra_mse_bound=diff,
                    complete_expected_for_mse=b0,expected_ref=schem0,complete_expected_for_upper=b1,hard_ref=schem1,
                    save_expected=1-plan['expected']/b0,save_plain_top=1-plan['top']/b0,save_cap=1-plan['cap']/b1,
                    full_mse_at_cap=a0,at_cap_ref=q0,mse_gain_at_cap=1-target/a0))
    return out

def main():
    d=Segments('extra')
    out=[];raw={}
    for st in (0,4096):
        with np.load(DIR/f'scatter_{st}.npz') as a:z=dict(a)
        pops={}
        for scheme in SCHEMES:
            p=Directory(d,z[scheme+'_group'])
            p.moments(z[scheme+'_centered'])
            pops[scheme]=p
        p=pops['fine']
        for j,frac in enumerate(FRACS+(4096*UNIT/d.actual.sum(),)):
            for name in ('complete_length0.5','nested_length0.5','nested_length0','nested_length1'):
                n,plan=make_plan(d,p,frac,name)
                meta=dict(split='extra',state=st,frac=frac,method=name)
                out.extend(compare(d,pops,meta,n,plan))
                if st==0:raw[f'{j}_{name}']=np.c_[n,plan['d']]
                if name=='nested_length0.5':
                    print(st,round(frac,3),np.round([out[-4][k] for k in ('save_expected','save_plain_top','save_cap','mse_gain_at_cap')],4))
    write_table(DIR/'inverse.csv',out)
    with (DIR/'inverse.npz').open('xb') as f:np.savez_compressed(f,**raw)
if __name__=='__main__':main()
