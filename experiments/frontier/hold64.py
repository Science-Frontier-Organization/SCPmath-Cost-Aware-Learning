"""External validation of the h=6, q=.682 probe-selected witness and common blockers."""
from utils import write_table,write_json,OUT,ratio
from stats_pair import critical
import numpy as np
from corpus import Stories,W
DATA=OUT/'hold64'
REPS=6000
SEED=591013

def main():
    d=Stories('extra')
    prob=np.random.default_rng(SEED).multinomial(d.N,np.ones(d.N)/d.N,REPS)/d.N
    prob=np.vstack([np.ones(d.N)/d.N,prob])
    units=prob@d.counts
    store=[]
    def append(value,**meta):
        store.append((value,meta))
    for st in (0,4096):
        with np.load(DATA/f'probe_{st}.npz') as z:z=dict(z)
        with np.load(DATA/f'cross_{st}.npz') as f:cross=f['gram']
        assert np.array_equal(z['counts'],d.counts)
        ids=np.arange(d.max_cost)
        mass=np.minimum(W,np.maximum(0,d.lengths[:,None]-W*ids))
        inv=np.divide(d.lengths[:,None],mass,out=np.zeros_like(mass,float),where=mass>0)
        for j,l in enumerate(z['metrics'].tolist()):
            dots=z['dot'][j]
            norm=dots.sum((1,2))
            m=np.einsum('ij,ij->i',prob@cross[j],prob)
            V=prob@norm-m
            assert V.min()>0
            for h in range(1,7):
                s=(prob@(d.counts-h).clip(min=0))/units
                r=(prob@dots[:,h:,h:].sum((1,2)))/V
                append(s-r,state=st,metric=l,h=h,test='margin',s=s[0],r=r[0])
            trial=ratio(.682,s,r)*units*V
            alt={'full':units*V,'iid':prob@(np.diagonal(dots,axis1=1,axis2=2)*inv).sum(1)-m}
            for v in (.5,1.):
                w=d.counts**(-v)
                alt[f'length{v}']=(prob@(w*d.counts))*((prob@(norm/w))-m/(prob@w))
            for a,b in alt.items():
                append(1-trial/b,state=st,metric=l,h=6,test='save_vs_'+a,s=s[0],r=r[0])
    arr=np.array([v for v,meta in store])
    target=arr[:,0]
    se=arr[:,1:].std(1,ddof=1)
    maxstat=np.max(abs(arr[:,1:]-target[:,None])/se[:,None],0)
    cut=critical(maxstat,.975)
    rows=[]
    for i,(_,meta) in enumerate(store):
        lo,hi=np.quantile(arr[i,1:],[.025,.975])
        a=dict(**meta,estimate=target[i],se=se[i],lo=target[i]-cut*se[i],hi=target[i]+cut*se[i],point_lo=lo,point_hi=hi)
        rows.append(a)
        if a['h'] in [2,6] and a['test'] in ['margin','save_vs_full'] and a['metric'] in ('identity','direction'):
            print(a['state'],a['h'],a['metric'],a['test'],np.round([a[k] for k in ('estimate','lo','hi')],5))
    write_table(DATA/'test.csv',rows)
    write_json(DATA/'inference.json',dict(critical=cut,coverage=.975,n=d.N,reps=REPS,seed=SEED,cells=len(rows)))
    with (DATA/'bootstrap.npz').open('xb') as f:
        np.savez_compressed(f,counts=np.rint(prob[1:]*d.N).astype('u1'),values=arr)
if __name__=='__main__':main()
