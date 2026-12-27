"""Integrate calibrated U-statistics on all iid draws from a fixed causal corpus.
Compress the required vector moments to Gram matrices. No calibration may see a gradient.
"""
from utils import write_table,write_json,hash_of,ROOT as TOP
from effects_measure import DEST as CENTERS,BASE,laws,Segments,MODELS,METRICS,COUNT,M,W,serialize,torch,F,flatten,get_model
from pair_balance import DEST,TAG,interp
from chain import UNIT,flops
from pathlib import Path
from itertools import product
import numpy as np,time,argparse
ROOT=DEST/'real_gradient'
CACHE=TOP/'tmp'/'causal_blocks.f32'
SIZES=(2,3,4,5,6,7,8,12,16,32,64,128)
def components(z):
    # Compact encoding of E[Y x x'] where x has at most two adjacent nonzero entries.
    r=len(z)
    left=np.r_[np.arange(r),np.arange(r-1)]
    right=np.r_[np.arange(r),np.arange(1,r)]
    t=np.zeros((2*r-1,r))
    t[np.arange(len(t)),left]=1.
    t[np.arange(len(t)),right]=1.
    # column sums of compact tensor in the first index give E[Y x]
    return left,right,t
def calculate(z,R,G,mu,S,norm2,m2):
    """G is the Gram of packed E[Y x x']. mu=E[x], S=E[x x'].
    norm2=E[||Y||² x x']; m2=||E[Z]||². No simulation error."""
    l,r,T=components(z)
    assert abs(S.sum()-1.)<1.e-9 and np.max(abs(S.sum(1)-mu))<1.e-9
    assert np.max(abs(R@mu+1.-z))<1.e-9 and np.max(abs(R+R.T))<1.e-9
    A=T.sum(1)
    U=T@z
    assert abs(U@G@U-m2)<1.e-6*max(m2,1.)
    B=np.zeros_like(T)
    B[np.arange(len(T)),l]=z[r]
    B[np.arange(len(T)),r]=z[l]
    H=A[:,None]-T@R.T
    var_i=z@norm2@z-m2
    v1=z@norm2@z+np.sum(S*(H.T@G@H))+2.*np.sum(B*(G@H))-4*m2
    c=np.ones(len(l))
    c[l!=r]=2.
    u=np.ix_
    R2=(R[u(l,l)]*R[u(r,r)]+R[u(l,r)]*R[u(r,l)])*(c[:,None]*c[None,:])*.5
    sq=(np.ones_like(S)+np.add.outer(R@mu,R@mu)+R@S@R.T)
    kernel=.5*(np.sum(sq*norm2)+A@G@A-np.sum(R2*G))-m2
    second=2.*kernel-v1
    if v1<-1.e-8 or second<-1.e-8:raise ArithmeticError((v1,second))
    return var_i,v1,second
def small():
    rng=np.random.default_rng(643992)
    from pair_balance import kernel
    worst=0.;trials=0
    for rep in range(50):
        n=6
        p=rng.uniform(.5,1.5,n);p/=p.sum()
        m=rng.uniform(.8,1.25,n);m/=p@m
        y=rng.normal(size=(n,6))*m[:,None]**3
        z,a,j,w,v,R,trace,err=kernel(p,m,6)
        x=np.zeros((n,len(z)))
        x[np.arange(n)[:,None],j]=w
        l,r,T=components(z)
        vect=((p[:,None]*x[:,l])*x[:,r]).T@y
        G=vect@vect.T
        mu=p@x
        S=x.T@(p[:,None]*x)
        norm2=x.T@((p*(y*y).sum(1))[:,None]*x)
        g=(p*m)@y
        for law in (R,np.subtract.outer(z,z)):
            vi,s1,s2=calculate(z,law,G,mu,S,norm2,g@g)
            assert abs(vi-((p*m*m)@(y*y).sum(1)-g@g))<1.e-9
            rxy=x@law@x.T
            for t in (2,3,4):
                ids=np.array(list(product(range(n),repeat=t)))
                prob=np.prod(p[ids],1)
                weights=(1.+rxy[ids[:,:,None],ids[:,None,:]].sum(2)/(t-1))/t
                zval=np.einsum('ij,ijk->ik',weights,y[ids])
                diff=abs(t*prob@((zval-g)**2).sum(1)-s1-s2/(t-1))
                worst=max(worst,float(diff),float(abs(prob@zval-g).max()))
                trials+=len(prob)
    assert worst<1.e-9
    return dict(seed=643992,tuples=trials,trials=300,maxerr=worst)
def prep(d):
    menu=[];all_a=[]
    for name,w,pi,c in laws(d):
        if name=='uniform':continue
        assert name in TAG
        file=DEST/'pairs'/f'test_{name}.npz'
        with np.load(file) as f:z,a,R=f['z'],f['p'],f['r']
        mass=np.einsum('ihj,ij->ih',c,d.valid/d.L[:,None])
        pmf=(w*d.targ)[:,None]*pi
        ix,stop=np.where(pmf>0)
        p=pmf[ix,stop]
        m=mass[ix,stop]
        ycoef=c[ix,stop]/m[:,None]
        t=np.minimum(d.L[ix],(stop+1)*W)
        price=p@(flops(t)/UNIT)
        j,u=interp(m,z)
        x=np.zeros((len(ix),len(z)))
        x[np.arange(len(ix))[:,None],j]=u
        assert np.max(abs(p@x-a))<1.e-10 and np.max(abs(x@z-m))<1.e-10
        l,r,T=components(z)
        coeff=np.zeros((len(l),d.n,M))
        for h in range(len(l)):
            np.add.at(coeff[h],ix,(p*x[:,l[h]]*x[:,r[h]])[:,None]*ycoef)
        assert np.max(abs(np.einsum('i,ijk->jk',T@z,coeff)-d.targ[:,None]*(d.valid>0)))<1.e-10
        all_a.append(coeff)
        mu=x.T@p
        S=x.T@(p[:,None]*x)
        menu.append(dict(name=name,z=z,mu=mu,S=S,R=R,fee=price,m=m,p=p,
                  x=x,ix=ix,ycoef=ycoef,width=len(l),digest=hash_of(file)))
    return menu,all_a

def collect(st,d,menu,coeffs):
    path=ROOT/f'{st}.npz'
    if path.exists():return
    net=get_model(st)
    with np.load(CENTERS/f'reference_{st}.npz') as z:
        axis,diag,adam=[torch.from_numpy(z[k]) for k in ('axis','diagonal','adam')]
    # One block gradient at a time. Store only projected moment Gram matrices.
    stamp=time.perf_counter()
    valid=np.arange(M)<d.K[:,None]
    # Reproducible scratch for repeated nonlinear-optimizer estimates. The
    # checkpoint, segment order and block labels unambiguously recreate it.
    cache=None
    if st=='causal':
        pending=CACHE.with_suffix('.part')
        cache=pending.open('xb')
    key=torch.tensor(np.concatenate(coeffs,0)[:,valid].copy())
    vectors=torch.zeros((len(key),COUNT),dtype=torch.float64)
    chunk=128
    buf=torch.empty((chunk,COUNT),dtype=torch.float64)
    top=qty=0
    maxerr=0.
    with np.load(BASE/f'scatter_{st}.npz') as z:signed=z['signed']
    for i in range(d.n):
        t,k=int(d.L[i]),int(d.K[i])
        loss=F.cross_entropy(net(d.x[i:i+1,:t])[0],d.y[i,:t],reduction='none')/t
        s=F.pad(loss,(0,k*W-t)).reshape(k,W).sum(1)
        for j in range(k):
            a=flatten(s[j],net,j+1<k).double()
            maxerr=max(maxerr,abs(float(a@axis)-signed[i,j]))
            buf[qty].copy_(a)
            qty+=1
            if qty==chunk or (i==d.n-1 and j+1==k):
                if cache is not None:buf[:qty].float().numpy().tofile(cache)
                vectors.addmm_(key[:,top:top+qty],buf[:qty])
                top+=qty;qty=0
        if (i+1)%200==0:print(st,i+1,'s',round(time.perf_counter()-stamp,2),maxerr,flush=True)
    assert maxerr<1.e-10 and top==key.shape[1]
    if cache is not None:
        cache.close()
        assert pending.stat().st_size==4*top*COUNT and not CACHE.exists()
        pending.rename(CACHE)
        write_json(ROOT/'cache.json',dict(name=CACHE.name,sha256=hash_of(CACHE),
                  byte_count=CACHE.stat().st_size,shape=[top,COUNT],dtype='little endian float32'))
    v={}
    k=0
    for item,coef in zip(menu,coeffs):
        h=item['width']
        y=vectors[k:k+h];k+=h
        records=[]
        for u in (y,y*diag,(y@axis)[:,None],y*adam):
            records.append((u@u.T).numpy())
        g=np.stack(records)
        cross=np.einsum('hij,ij->h',coef,signed)
        assert np.max(abs(np.outer(cross,cross)-g[2]))<1.e-9
        v[item['name']]=g
        v[item['name']+'_params']=item['digest']
    serialize(path,**v,maxerr=maxerr,elapsed=time.perf_counter()-stamp,method=METRICS)
    print('saved',path,flush=True)
def evaluate(st,menu):
    with np.load(CENTERS/f'moments_{st}.npz') as z:
        m2=z['vectors2'][:,0]
        extra=z['extra_gram']
        names=z['names'].tolist()
        work=z['bill']
    with np.load(BASE/f'scatter_{st}.npz') as z:gram=np.concatenate([z['dot'][:3],extra[None]])
    with np.load(ROOT/f'{st}.npz') as z:F0=dict(z)
    rows=[];decomp=[]
    for item in menu:
        f=item['name']
        assert F0[f+'_params'].item()==item['digest']
        z,mu,S,p,x,ix,c=[item[k] for k in ('z','mu','S','p','x','ix','ycoef')]
        price=item['fee']
        assert abs(price-work[names.index(f)])<1.e-10
        for h,key in enumerate(METRICS):
            y2=np.einsum('ij,ijk,ik->i',c,gram[h,ix],c)
            norm2=x.T@((p*y2)[:,None]*x)
            for rule,R in [('positive',item['R']),('signed',np.subtract.outer(z,z))]:
                vi,d1,d2=calculate(z,R,F0[f][h],mu,S,norm2,m2[h])
                decomp.append(dict(state=st,metric=key,method=f,rule=rule,bill=price,
                           uncentered=price*vi,limit=price*d1,extra_at_two=price*d2))
                for n in SIZES:
                    value=price*(d1+d2/(n-1))
                    rows.append(dict(state=st,metric=key,method=f,rule=rule,n=n,bill=price,product=value,
                                     uncentered=price*vi,self_gain=1-value/(vi*price)))
    return rows,decomp
def report():
    d=Segments('test')
    menu,_=prep(d)
    detail=[];decomp=[];compare=[]
    for st in MODELS:
        r,dec=evaluate(st,menu);detail+=r;decomp+=dec
    from utils import table
    causal=table(CENTERS/'results.csv')
    for v in detail:
        f=v['method']
        if f not in ('effects_512','effects_1024'):continue
        k=v['metric'];st=v['state'];val=v['product'];n=v['n']
        same=[z for z in detail if z['metric']==k and z['state']==st and z['n']==n and z['method'] not in ('effects_512','effects_1024')]
        matched=min((z for z in same if z['rule']==v['rule']),key=lambda z:z['product'])
        all_=[(z['product'],z['method']+'_'+z['rule']) for z in same]
        all_+=[(float(z['product']),z['model']+'_'+z['source']) for z in causal if z['metric']==k and z['state']==st and
               z['source'] in ('zero','momentum') and z['model'] not in ('effects_512','effects_1024')]
        best=min(all_)
        compare.append(dict(**v,matched=matched['method'],vs_matched=1.-val/matched['product'],best=best[1],
                            best_product=best[0],vs_best=1-val/best[0]))
        if f=='effects_512' and n in (2,4,8,16,64) and k in ('identity','direction') and v['rule']=='positive':
            print(st,k,n,best[1],np.round([compare[-1][x]*100 for x in ('vs_matched','vs_best')],3))
    for file,rows in [('decomposed',decomp),('detail',detail),('comparisons',compare)]:
        write_table(ROOT/f'{file}.csv',rows)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=('check','collect','report'))
    stage=a.parse_args().stage
    ROOT.mkdir(exist_ok=True,parents=True)
    if stage=='check':
        res=small()
        d=Segments('test')
        m,c=prep(d)
        print(res,[i.shape for i in c])
        write_json(ROOT/'check.json',res)
    if stage=='collect':
        d=Segments('test').attach()
        m,c=prep(d)
        for st in MODELS:collect(st,d,m,c)
    if stage=='report':report()
if __name__=='__main__':main()
