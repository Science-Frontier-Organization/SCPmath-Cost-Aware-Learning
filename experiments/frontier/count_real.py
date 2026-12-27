"""Finite-batch reversal on frozen causal gradients. True moments are oracle inputs.
The group budget shares are continuous. The size of a batch is always an integer n.
"""
import numpy as np
from utils import OUT,write_table
from countlaw import DEST,solution
from causal_data import Segments,SEQ,M
from chain import UNIT
TAGS=('causal','initial','reset64')
METRICS=('identity','diagonal','direction','offset')
N=(1,2,3,4,5,6,8,12,16)
def gather(st):
    d=Segments('test')
    with np.load(SEQ/'replication'/f'scatter_{st}.npz') as z:
        K=z['all_K_group']
        assert np.array_equal(K,d.K-1)
        raw=z['dot']
        ctr=z['all_K_centered']
    W=d.targ*d.N
    inc=d.increments(False)
    for i in range(M):
        mask=K==i
        n=int(mask.sum())
        price=inc[mask].mean(0)
        A=ctr[:,i]/n
        B=(raw[:,mask]*W[mask][None,:,None,None]**2).mean(1)
        D=B-A
        assert np.min(np.linalg.eigvalsh(D))>-1.e-9
        for j,key in enumerate(METRICS):
            base=dict(state=st,metric=key,K=i+1,size=n,work=price.sum(),
                    factor=(n/d.N)**2,v=A[j].sum())
            yield dict(**base,h=0)
            for h in range(1,i+1):
                a=np.zeros(M);a[:h]=(i+1)/h
                u=a@A[j]@a
                gf=a@A[j].sum(1)
                gap=(1-a)@D[j]@(1-a)
                assert gap>=-1.e-10 and u>0 and gf**2<u*A[j].sum()
                yield dict(**base,h=h,u=u,cov=gf,shift=max(0.,gap),
                       s=price[h:].sum()/price.sum())
def summarize(st):
    out=[];filt=[]
    rows=list(gather(st))
    for entry in rows:
        if not entry['h']:continue
        for n in N:
            out.append(solution(n=n,**entry))
    for key in METRICS:
        a=[q for q in rows if q['metric']==key and not q['h']]
        w=np.sqrt([r['factor']*r['v']*r['work'] for r in a])
        norm=w.sum()**2;w/=w.sum()
        for n in N:
            subset=[r for r in out if r['metric']==key and r['n']==n]
            for law in ('iid','quota','rounded'):
                scale=[];cut=[]
                for i in range(1,M+1):
                    best=min([r for r in subset if r['K']==i]+[dict(h=0,**{law+'_gain':0.})],
                             key=lambda r:(-r[law+'_gain'],r['h']))
                    scale.append(1-best[law+'_gain']);cut.append(best['h'])
                filt.append(dict(state=st,metric=key,n=n,law=law,full=norm,
                        gain=1-(w@np.sqrt(scale))**2,cuts='|'.join(map(str,cut)),
                        helpful=sum(int(r[law+'_strict']) for r in subset),
                        K8_h4=next(r[law+'_gain'] for r in subset if r['K']==8 and r['h']==4)))
    return out,filt
def main():
    data=[];gains=[]
    for st in TAGS:
        a,b=summarize(st)
        data+=a;gains+=b
        for n in (1,2,3,4,8,16):
            r=[v for v in b if v['metric']=='identity' and v['n']==n]
            print(st,n,np.round([(v['gain']*100,v['K8_h4']*100) for v in r],3).tolist(),flush=True)
    write_table(DEST/'gradients.csv',data)
    write_table(DEST/'pooled.csv',gains)
if __name__=='__main__':main()
