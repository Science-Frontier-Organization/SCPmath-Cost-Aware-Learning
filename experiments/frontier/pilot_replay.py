"""Direct replay with fresh pilots and actual Rademacher sample sums; no true moments in fitting."""
import numpy as np
from statistics import NormalDist
from pilot_reuse import DIR,DIM,P,A,BUDGET,params,synthesize,fit,policy_all,exact_risk
from utils import write_table,write_json
N=32768
CHUNK=512
SEED=492105
def sums(rng,a,b):
    # Common first min(a,b) observations, then independent excess. Each marginal is exact.
    k=np.minimum(a,b)
    def draw(n):
        return 2*rng.binomial(n[:,:,None],.5,size=(*a.shape,DIM))-n[:,:,None]
    u=draw(k)
    return np.stack([u+draw(a-k),u+draw(b-k)],axis=1)
def main():
    out=DIR/'replay'
    out.mkdir(exist_ok=True)
    rng=np.random.default_rng(SEED)
    # New paid pilots, shared across price systems. Signal H is extreme; same v across groups.
    signs=rng.integers(0,2,size=(2,N,5,8,DIM),dtype='i1')
    with (out/'pilot.npz').open('xb') as h:
        np.savez_compressed(h,signs=np.packbits(signs,axis=-1))
    zcrit=NormalDist().inv_cdf(1-.05/(2*4*(2*(32+1)+1)))
    rows=[];summary=[]
    for t,tag in enumerate('ABCD'):
        c,mu,v=params(tag,'H','G',.8)
        rng=np.random.default_rng([SEED,t,2])
        target=P@mu
        num=[];expected=[];stats=[]
        for i in range(0,N,CHUNK):
            b=(2.*signs[:,i:i+CHUNK]-1.)/np.sqrt(DIM)
            f,g=synthesize('G',.8,'H',b)
            a=policy_all(fit(f,g),c,BUDGET,'predictable')
            raw,H,H1,_=exact_risk(c,BUDGET,v,.8,a)
            a0,a1,k0,k,m=a
            p0,p1=g[:,:,:2].mean(2),g[:,:,2:].mean(2)
            sf=sums(rng,k0,k)
            sr=sums(rng,k0,m)
            assert min(sf.min(),sr.min())>=-32768 and max(sf.max(),sr.max())<32768
            num.append(np.stack([sf,sr],1).astype('i2'))
            expected.append(raw[:,:2])
            a0,a1=a0[:,:,None],a1[:,:,None]
            pic=[]
            for j,(r,u) in enumerate([(k0,k0),(k,m)]):
                fh=.6*mu+np.sqrt(.2/DIM)*sf[:,j]/r[:,:,None]
                rh=.4*mu+np.sqrt(.8/DIM)*sr[:,j]/u[:,:,None]
                est=a0*p0+a1*p1+(1.-a0-a1)*(fh+rh)
                pic.append(np.einsum('rgi,g->ri',est,P)-target)
            stats.append(np.stack(pic,axis=1))
        e=np.concatenate(stats)
        ex=np.concatenate(expected)
        with (out/f'{tag}.npz').open('xb') as h:
            np.savez_compressed(h,sums=np.concatenate(num),err=e,expectation_term=ex)
        loss=(e**2).sum(-1)
        gap=loss-ex
        def add(name,series):
            se=np.std(series,ddof=1)/np.sqrt(N)
            z=series.mean()/se
            rows.append(dict(cost=tag,comparison=name,mean=series.mean(),se=se,z=z,sim_lo=series.mean()-zcrit*se,sim_hi=series.mean()+zcrit*se))
            return z
        for j,name in enumerate(['complete','nested']):
            vals=[add(f'{name}_bias_{i}',e[:,j,i]) for i in range(DIM)]
            g0=add(f'{name}_mse_error',gap[:,j])
            summary.append(dict(cost=tag,method=name,mean_loss=loss[:,j].mean(),predicted=ex[:,j].mean(),
                  maxabsbias=abs(e[:,j].mean(0)).max(),maxbias_z=np.max(abs(np.array(vals))),
                  error_z=g0,rows=N))
        z=add('paired_mse_error',gap[:,0]-gap[:,1])
        print(tag,'cost-scaled measured MSE',loss.mean(0)*BUDGET/H,'integrated',ex.mean(0)*BUDGET/H,'paired diff z',z,flush=True)
    write_table(out/'summary.csv',summary)
    write_table(out/'checks.csv',rows)
    write_json(out/'protocol.json',dict(seed=SEED,n=N,chunk=CHUNK,cells=len(rows),zcrit=zcrit,
                    maxabs_z=max(abs(r['z']) for r in rows),sums='replicate,[F,R],[full,nested],group,coordinate'))
if __name__=='__main__':main()
