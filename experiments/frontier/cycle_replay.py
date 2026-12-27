"""Stress the ring schedule with direct observations, including asymmetric and correlated increments."""
from cross_allocate import DIR,N0,fit,directed_inputs,production
from synthetic import P,A,params,BUDGET,DIM
from utils import write_table,write_json
from statistics import NormalDist
import numpy as np
N=32768
CHUNK=256
SEED=492133
CASES=(('H',10,.5,0.),('G',2,.5,0.),('I',0,.5,0.),
       ('H',10,.20,0.),('H',10,.20,.65),('H',10,.20,-.45))
def gen_trial(noise,cut,prob,rho,seed):
    rng=np.random.default_rng(seed)
    c,mu,v=params('D','H',noise,.8)
    gtrue=P@mu
    s=np.sqrt(prob*(1-prob)*DIM)
    M=BUDGET*(1.-cut/100.)
    def generate(shape):
        return rng.binomial(1,prob,size=shape).astype('u1')
    batches=[];fresh=[];values=[];preds=[]
    for start in range(0,N,CHUNK):
        bits=generate((2,CHUNK,5,N0,DIM))
        batches.append(np.packbits(bits,axis=-1))
        a,b=(bits.astype(float)-prob)/s
        ra=rho*a+np.sqrt(1-rho*rho)*b
        f=.6*mu[None,:,None,:]+np.sqrt(.2*v)[None,:,None,None]*a
        r=.4*mu[None,:,None,:]+np.sqrt(.8*v)[None,:,None,None]*ra
        g=f+r
        x=directed_inputs(f,g)
        est=fit(f,g)
        af,ar,z,w,k,m=production(c,M,est,x,False)
        assert np.max(N0*(c+A).sum()+k@A+m@c)<=M+1.e-6
        def draws(n):return rng.binomial(n[:,:,None],prob,size=(*n.shape,DIM))
        pack=np.stack([draws(m),draws(k-m),draws(m)],1)
        assert int(pack.max())<65536
        fresh.append(pack.astype('u2'))
        u1=pack[:,0]-m[:,:,None]*prob
        u2=pack[:,1]-(k-m)[:,:,None]*prob
        u3=pack[:,2]-m[:,:,None]*prob
        fh=.6*mu+np.sqrt(.2*v)[:,None]*(u1+u2)/(s*k[:,:,None])
        rh=.4*mu+np.sqrt(.8*v)[:,None]*(rho*u1+np.sqrt(1-rho*rho)*u3)/(s*m[:,:,None])
        score=np.einsum('rti,ritd->rid',af,f)+np.einsum('rti,ritd->rid',ar,r)
        score+=z[:,:,None]*fh+w[:,:,None]*rh
        err=np.einsum('i,rid->rd',P,score)-gtrue
        risk=(.2*((af*af).sum(1)+z*z/k)+.8*((ar*ar).sum(1)+w*w/m)
                +(.8*rho)*((ar*af).sum(1)+z*w/k))@(P*P*v)
        values.append(err);preds.append(risk)
    return np.concatenate(batches,1),np.concatenate(fresh),np.concatenate(values),np.concatenate(preds)
def main():
    out=DIR/'checks'
    out.mkdir(exist_ok=True)
    zcrit=NormalDist().inv_cdf(1.-.05/(2*len(CASES)*(DIM+1)))
    res=[]
    for j,cfg in enumerate(CASES):
        path=out/f'replay{j}.npz'
        if not path.exists():
            bits,obs,err,risk=gen_trial(*cfg,[SEED,j])
            with path.open('xb') as h:np.savez_compressed(h,bits=bits,counts=obs,err=err,risk=risk)
        else:
            with np.load(path) as f:err,risk=f['err'],f['risk']
        mse=np.sum(err*err,1)
        noise,cut,p,rho=cfg
        v0=1+.8*rho
        c,mu,v=params('D','H',noise,.8)
        ref=(P@np.sqrt((A+c)*v*v0))**2/BUDGET
        s=(mse-risk).std(ddof=1)/N**.5
        r=dict(noise=noise,cut=cut,p=p,corr=rho,residual=.8/v0,R=N,direct=mse.mean(),integrated=risk.mean(),
               ref=ref,direct_ratio=mse.mean()/ref,integral_ratio=risk.mean()/ref,
               mse_error_z=(mse-risk).mean()/s,max_bias_z=np.max(abs(err.mean(0)*np.sqrt(N)/err.std(0,ddof=1))))
        res.append(r)
        print(j,cfg,np.round([r['direct_ratio'],r['integral_ratio'],r['mse_error_z'],r['max_bias_z']],6),flush=True)
    write_table(out/'summary.csv',res)
    write_json(out/'protocol.json',dict(seed=SEED,cases=CASES,chunk=CHUNK,n=N,zcrit=zcrit,
                bits='packed last axis, [2,rep,groups,8,32]',counts='rep, [u_m,u_excess,v_m], group, coordinate'))
if __name__=='__main__':main()
