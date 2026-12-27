"""Exact conditional moments, including the fourth cumulant for rare-event error bars."""
from binary_lab import *
def exact(pil,raw,j,theta,u,beta=None,all_moments=True):
    n,x,m0,m1,y0,y1=np.moveaxis(raw[:,j].astype(float),-1,0)
    cnt=np.stack([m0,m1],-1)
    m=m0+m1
    f=PAID if j in PILOT else 0.
    bias=(pil[...,2]+pil[...,3])/pil[...,0]*f-theta
    if j in STRAT:
        coef=(1.-f)*np.stack([1.-x/n,x/n],-1)/np.maximum(cnt,1)
    else:
        den=n if j in (3,4) else m
        coef=(1.-f)/den[...,None]
        if j in (3,4):bias+=(x-m1)/n
        if j==5:bias+=x/n-m1/m
        if j==7:
            if beta is None:beta=fitpilot(pil)[2]
            bias+=(1.-f)*beta*(x/n-m1/m)
    b=bias+np.sum(coef*cnt*u,-1)
    vy=u*(1.-u)
    a=coef*coef*cnt*vy
    s2=a.sum(-1)
    if not all_moments:return b,s2
    s3=(a*coef*(1.-2.*u)).sum(-1)
    s4=(a*coef*coef*(1.-6.*vy)).sum(-1)
    v=4.*b*b*s2+4.*b*s3+2.*s2*s2+s4
    assert np.min(v)>-1.e-12
    return b,s2,np.maximum(v,0.)
def check():
    import itertools,math
    rng=np.random.default_rng(911239)
    err=0.
    for i in range(100):
        c,t,z,u=setting(i)
        M0=1+int(rng.integers(4));M1=1+int(rng.integers(4))
        n=8+int(rng.integers(10));x=int(rng.integers(M1,n-M0+1))
        pil=pilot(c,z,u,M,1,rng)
        raw=np.zeros((1,len(ARMS),5,6),int)
        raw[0,:,:]=[n,x,M0,M1,0,0]
        raw[:,3,:,2:]=0
        for j in range(len(ARMS)):
            b,v,h=exact(pil,raw,j,t,u)
            sums=np.zeros((3,5))
            for a,d in itertools.product(range(M0+1),range(M1+1)):
                pr=math.comb(M0,a)*math.comb(M1,d)*u[:,0]**a*(1-u[:,0])**(M0-a)*u[:,1]**d*(1-u[:,1])**(M1-d)
                if j!=3:raw[0,j,:,4:]=[a,d]
                val=estimate(pil,raw)[0][0,j]-t
                sums+=pr*np.stack([val,val**2,val**4])
            target=np.concatenate([b,v+b*b,h+(v+b*b)**2],0)
            err=max(err,np.max(abs(sums-target)))
        # reset after this case
    assert err<1.e-11
    print('verified',len(ARMS)*100,err)
if __name__=='__main__':check()
