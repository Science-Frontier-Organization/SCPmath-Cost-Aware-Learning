"""Read-only severity audit of rare conditional Bernoulli cells, without looking at Y outcomes."""
from binary_read import *
PLACE=HERE/'rare'
def profiles(pil,raw,j):
    n,x,m0,m1=np.moveaxis(raw[:,j,:,:4].astype(float),-1,0)
    g=1.-PAID if j in PILOT else 1.
    counts=np.stack([m0,m1],-1).astype(int)
    mass=np.stack([(n-x)/n,x/n],-1)
    influence=g*mass/np.maximum(1,counts)
    assert ((mass==0)==(counts==0)).all()
    return counts.reshape(-1,10),influence.reshape(-1,10)
def main():
    start=time.perf_counter()
    rows=[];masks=(1/4,1/8,1/16,1/20,1/32)
    for case in range(100):
        c,theta,z,u=setting(case)
        with np.load(HERE/'confirm'/f'{case:03d}.npz') as data:
            pil,raw=data['pil'],data['raw']
        for j in STRAT:
            n,I=profiles(pil,raw,j)
            for cut in masks:
                flag=I>cut
                num=flag.sum(1)
                size=(n*flag+1).prod(1)
                rows.append(dict(case=case,arm=ARMS[j],threshold=cut,flagged=int((num>0).sum()),cells=int(num.sum()),
                   max_axes=int(num.max()),max_points=int(size.max()),terms=int((size-1).sum()),
                   rare=int((flag&(n*np.minimum(u,1.-u).ravel()<.005)).sum()),max_I=I.max()))
        if case%20==19:print(case,round(time.perf_counter()-start,2),flush=True)
    write_table(PLACE/'precheck.csv',rows)
    for cut in masks:
        sub=[v for v in rows if v['threshold']==cut]
        print(cut,[(k,sum(v[k] for v in sub),max(v[k] for v in sub)) for k in ['flagged','cells','max_axes','max_points','terms','rare']])
if __name__=='__main__':main()
