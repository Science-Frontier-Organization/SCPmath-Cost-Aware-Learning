"""Common random numbers for fixed-state AdamW. Evaluate all 169,152 coordinates.
This program only uses stored gradients for counterfactual scoring; sampling sees lengths.
"""
from adam_exact import ROOT,Map,CENTER,torch,cache,Segments,laws,W,flops,UNIT,COUNT,serialize
from utils import write_table,write_json,read_json,hash_of,ROOT as TOP
from pair_balance import interp,DEST
import numpy as np,time,argparse,math
HERE=ROOT/'batch'
CAND='effects_512'
FAMILIES=('uniform','length05','length085','effects_full_512',CAND)
TARGET=(2,4,8,16)
NREP=2048
SEED=911206
STEP=4096
def menu(d):
    items={}
    for f,w,pi,c in laws(d):
        if f not in FAMILIES:continue
        price=flops(np.minimum(d.L[:,None],np.arange(1,9)*W))/UNIT
        work=(d.targ*w)@(pi*price).sum(1)
        m=np.einsum('ihj,ij->ih',c,d.valid/d.L[:,None])
        assert m[pi>0].min()>0
        y=c/np.where(m>0,m,1.)[:,:,None]
        items[f]=dict(w=w,pi=pi,coef=c,m=m,work=work,price=price,y=y)
    return items
def config(d,u):
    items=menu(d)
    todo=[]
    for f in FAMILIES:
        a=items[f]
        sizes=set(TARGET)
        if f!=CAND:
            for n in TARGET:
                target=n*items[CAND]['work']/a['work']
                sizes.update([int(np.floor(target)),int(np.ceil(target))])
        assert min(sizes)>0 and max(sizes)<=16
        cdf=np.cumsum(d.targ*a['w'])
        cdf[-1]=1.
        i=np.searchsorted(cdf,u[:,:,0],side='right')
        h=np.sum(u[:,:,1,None]>=np.cumsum(a['pi'][i],-1),axis=2).clip(max=7)
        assert np.min(a['pi'][i,h])>0
        assert (h<d.K[i]).all()
        m=a['m'][i,h]
        if f!=CAND:
            assert (h==d.K[i]-1).all()
            assert np.max(abs(a['y'][i,h]-(d.valid[i]>0)))<1.e-10
        else:assert np.min(a['y'][i,h])>-1.e-7
        ids=i*8+h if f==CAND else i
        if f!='uniform':
            with np.load(DEST/'pairs'/f'test_{f}.npz') as z:knots,R=z['z'],z['r']
            j,w=interp(m.ravel(),knots)
            P=np.zeros((len(j),len(knots)))
            P[np.arange(len(j))[:,None],j]=w
            P=P.reshape(len(m),16,-1)
            Rpre=P@R
        weights=[];shifts=[];prices=[];arms=[]
        for n in sorted(sizes):
            mass=m[:,:n]
            def add(name,co,extra):
                z=np.zeros_like(m)
                z[:,:n]=co
                if name!='raw':assert np.max(abs(z.sum(1)+extra-1))<1.e-10
                weights.append(z)
                shifts.append(np.broadcast_to(extra,(len(z),)))
                prices.append(a['price'][i[:,:n],h[:,:n]].sum(1))
                arms.append(dict(family=f,method=name,n=n,expected=n*a['work']))
            add('raw',mass/n,0.)
            if f=='uniform':continue
            add('momentum',mass/n,1.-mass.mean(1))
            if n==1:continue
            phi=(1.+((Rpre[:,:n])@P[:,:n].sum(1)[:,:,None])[:,:,0]/(n-1))/n
            assert np.min(phi)>-1.e-11 and np.max(phi)<=2./n+1.e-11
            add('positive',phi,0.)
            add('signed',(1.+(n*mass-mass.sum(1,keepdims=True))/(n-1))/n,0.)
        todo.append(dict(f=f,names=arms,i=i,h=h,ids=ids,y=a['y'] if f==CAND else None,m=m,
                    weights=np.stack(weights,axis=1),shifts=np.stack(shifts,axis=1),prices=np.stack(prices,1)))
    return todo
def realize():
    d=Segments('test')
    path=HERE/'draws.npz'
    u=np.random.default_rng(SEED).random((NREP,16,2))
    todo=config(d,u)
    meta=[v for t in todo for v in t['names']]
    if not path.exists():
        serialize(path,u=u,seed=SEED,keys=FAMILIES,ids=np.stack([v['i'] for v in todo]),
               stop=np.stack([v['h']+1 for v in todo]),price=np.concatenate([v['prices'] for v in todo],axis=1),
               mass=np.stack([v['m'] for v in todo]),coefs=np.concatenate([v['weights'] for v in todo],axis=1),
               shifts=np.concatenate([v['shifts'] for v in todo],axis=1))
        write_table(HERE/'arms.csv',meta)
        write_json(HERE/'protocol.json',dict(n=NREP,seed=SEED,arms=len(meta),models=FAMILIES,cols=COUNT,step=STEP,
            source=hash_of(__file__),draws=hash_of(path),spec=hash_of(TOP/'docs'/'单步更新复核约定.md')))
    else:
        spec=read_json(HERE/'protocol.json')
        assert spec['source']==hash_of(__file__) and spec['spec']==hash_of(TOP/'docs'/'单步更新复核约定.md')
        assert spec['draws']==hash_of(path)
        with np.load(path) as z:assert np.array_equal(z['u'],u)
    return d,todo,meta
def tile_matrix(blocks,live,c):
    v=torch.zeros((live.shape[0],8,blocks.shape[1]))
    v[live]=blocks
    all_v=v.sum(1)
    stop=torch.bmm(c,v).flatten(0,1)
    return all_v,stop
def one(fam,H,mat,f,sl,sample=48):
    ids=fam['indices']
    w=fam['w']
    h=fam['shift']
    p=H
    nr,na=w.shape[:2]
    sums=torch.zeros((na,len(p)),dtype=torch.float64)
    gs=torch.zeros_like(sums)
    vals=np.empty((nr,na,4),float)
    for a in range(0,nr,sample):
        ix=slice(a,a+sample)
        # Construct aggregate gradient exactly as if all paid observations had been combined.
        y=mat[ids[ix]]
        v=torch.bmm(w[ix],y)
        v.addcmul_(h[ix,:,None],p)
        z=f.apply(v,sl)
        sums+=z.sum(0,dtype=torch.float64)
        gs+=v.sum(0,dtype=torch.float64)
        g=f.g[sl]
        vals[ix,:,0]=(v-g).square().sum(-1).numpy()
        vals[ix,:,1]=(z-f.ref[sl]).square().sum(-1).numpy()
        vals[ix,:,2]=(z@g).numpy()
        vals[ix,:,3]=z.square().sum(-1).numpy()
    mean=sums/nr
    bias=(mean-f.ref[sl]).square().sum(1).numpy()
    gb=(gs/nr-f.g[sl]).square().sum(1).numpy()
    return vals,bias,gb
def setup(todo):
    for z in todo:
        z.update(indices=torch.tensor(z['ids'],dtype=torch.int64),w=torch.tensor(z['weights'],dtype=torch.float32),
                 shift=torch.tensor(z['shifts'],dtype=torch.float32))
    return torch.tensor(todo[-1]['y'],dtype=torch.float32)
def smoke():
    d=Segments('test')
    u=np.random.default_rng(7013).random((121,16,2))
    todo=config(d,u)
    f=Map()
    c=setup(todo)
    w=75
    sl=slice(111,111+w)
    G=np.random.default_rng(2033).normal(size=(d.K.sum(),w))*.0001
    live=torch.tensor(d.valid>0)
    full,stop=tile_matrix(torch.tensor(G,dtype=torch.float32),live,c)
    start=np.r_[0,d.K.cumsum()]
    items=menu(d)
    err=0.
    for row in todo:
        tag=row['f']
        vals,bias,gb=one(row,f.H[sl],stop if tag==CAND else full,f,sl)
        for j,arm in enumerate(row['names']):
            n=arm['n']
            for b in [7,48,120]:
                raw=np.zeros(w)
                for off in range(n):
                    ix=row['i'][b,off];h=row['h'][b,off]
                    alpha=row['weights'][b,j,off]/row['m'][b,off]
                    raw+=alpha*items[tag]['coef'][ix,h,:h+1]@G[start[ix]:start[ix]+h+1]
                raw+=row['shifts'][b,j]*f.H[sl].numpy()
                z=f.apply(torch.tensor(raw).float(),sl)
                error=(z-f.ref[sl]).square().sum().item()
                err=max(err,abs(vals[b,j,1]-error)/max(1.,abs(error)))
        print(tag,len(row['names']),np.round([v['expected'] for v in row['names'] if v['method']=='raw'],3))
    assert err<1.e-5
    print('All-parameter replay tile check',err)
def collect():
    d,todo,meta=realize()
    f=Map()
    c=setup(todo)
    live=torch.tensor(d.valid>0)
    G=cache()
    (HERE/'tiles').mkdir(exist_ok=True)
    for offset in range(0,COUNT,STEP):
        path=HERE/'tiles'/f'{offset:06d}.npz'
        if path.exists():continue
        t0=time.perf_counter()
        sl=slice(offset,min(COUNT,offset+STEP))
        sub=torch.from_numpy(G[:,sl].copy())
        full,stop=tile_matrix(sub,live,c)
        del sub
        begin=time.perf_counter()
        r=[one(row,f.H[sl],stop if row['f']==CAND else full,f,sl) for row in todo]
        del full,stop
        elapsed=time.perf_counter()-t0
        vals=np.concatenate([a[0] for a in r],1)
        bias=np.concatenate([a[1] for a in r]);gb=np.concatenate([a[2] for a in r])
        assert np.isfinite(vals).all()
        serialize(path,offset=offset,end=sl.stop,vals=vals,bias=bias,gb=gb,sec=elapsed,setup=begin-t0,
                fields=['gradient_squared_error','update_squared_error','projection','update_energy'])
        print(offset,sl.stop,round(elapsed,3),round(begin-t0,3),flush=True)
def main():
    HERE.mkdir(exist_ok=True,parents=True)
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['smoke','collect'])
    opt=a.parse_args()
    if opt.stage=='smoke':smoke()
    else:collect()
if __name__=='__main__':main()
