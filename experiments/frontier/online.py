"""Predictable, shrinking moment fits for callable prefixes. No target positions beyond paid work."""
import numpy as np
from causal_data import M
from chain import INCREMENTS,solver

class Moments:
    def __init__(self):
        self.stat=np.zeros((M,3+2*M)) # mass, squared mass, second moment, [prefix norm2,inner product]
        self.mean=np.zeros(512)
        self.completed=0
    def add(self,k,wt,blocks):
        # Only fully observed candidates enter. Each block is the logit-offset proxy
        # summed over valid positions and divided by the true segment size.
        if len(wt)==0:return
        g=blocks.cumsum(1)
        last=g[:,-1]
        ff=np.einsum('ijk,ijk->ij',g,g)
        gf=np.einsum('ijk,ik->ij',g,last)
        a=np.column_stack([np.ones(len(k)),wt,ff[:,-1],ff,gf])
        np.add.at(self.stat,k-1,wt[:,None]*a)
        self.mean+=wt@last
        self.completed+=len(wt)
    def add_gram(self,k,wt,dot,mass_mean2):
        assert self.completed==0 and len(wt)==len(k)
        a=dot.cumsum(1).cumsum(2)
        ff=np.diagonal(a,axis1=1,axis2=2)
        gf=a[:,-1,:]
        z=np.column_stack([np.ones(len(k)),wt,ff[:,-1],ff,gf])
        np.add.at(self.stat,k-1,wt[:,None]*z)
        self.completed=len(k)
        self.mean[0]=np.sqrt(mass_mean2)*wt.sum()
    def estimate(self,p,pseudo=12.):
        # Shrink rare groups towards a block-independent allocation. Only the cheaply
        # known count K and past inverse-probability weighted complete observations enter.
        acc=self.stat
        total=acc[:,0].sum()
        neff=total**2/acc[:,1].sum()
        bar=acc[:,2].sum()/total
        denom=acc[:,0]+pseudo
        S=(acc[:,2]+pseudo*bar)/denom
        g=max(0.,float(self.mean@self.mean)/total**2-bar/max(1.,neff))
        g=min(g,.85*(p@np.sqrt(S))**2)
        freq=np.arange(1,M+1)
        ramp=np.minimum(1.,freq[None,:]/freq[:,None])
        ff=(acc[:,3:3+M]+pseudo*bar*ramp)/denom[:,None]
        gf=(acc[:,3+M:]+pseudo*bar*ramp)/denom[:,None]
        return S,ff,gf,g
    def decide(self,p,kind,strength=1.,floor=.25,costs=None):
        S,ff,gf,m=self.estimate(p)
        lag=np.arange(M)[None,:]<np.arange(M)[:,None]
        c=(np.arange(M)[None,:]<=np.arange(M)[:,None])*INCREMENTS if costs is None else costs
        beta=np.ones_like(ff)
        if kind in ('residual','joint'):
            beta=np.where(lag,np.clip(gf/np.maximum(ff,1.e-14),0,3),1.)
        d=np.where(lag,np.maximum(.002*S[:,None],S[:,None]+beta**2*ff-2*beta*gf),0.)
        mode={'history':'full_only','residual':'continue_only','joint':'joint','raw':'joint'}[kind]
        w,q,_,_=solver(p,S,d,c,m,floor,mode)
        w=(1-strength)+strength*w
        q=(1-strength)+strength*q
        assert abs(p@w-1)<1.e-10 and np.min(q)>=floor-1.e-11
        return w,q,beta,S,d,m

def coefficients(beta,q,k,cost):
    # For paid blocks l=1..J, write the inverse-probability sum as
    # sum_j (B_j-B_{j-1})/q_j = sum_l gamma_l * g_l.
    # B_j=beta_j*(g1+...+gj); B_K=G. Old prefixes can have negative coefficients.
    alive=np.arange(M)<cost[:,None]
    alpha=beta[k-1]
    inv=alive/q[k-1]
    delta=inv-np.pad(inv[:,1:],((0,0),(0,1)))
    return np.flip(np.flip(alpha*delta,1).cumsum(1),1)
def check():
    rng=np.random.default_rng(137)
    for t in range(100):
        q=np.cumprod(rng.uniform(.52,1.,(M,M)),1)
        q/=q[:,:1]
        beta=rng.normal(1,1,(M,M))
        np.fill_diagonal(beta,1.)
        for n in range(1,9):
            h=coefficients(beta,q,np.full(n,n),np.arange(1,n+1))
            pp=q[n-1,:n]
            stop=pp-np.r_[pp[1:],0.]
            assert np.max(abs(stop@h-(np.arange(M)<n)))<1.e-10
            g=rng.normal(size=(n,5))
            z=(h[:,:n]@g)
            true=g.sum(0)
            residual=((true-g.cumsum(0)*beta[n-1,:n,None])**2).sum(1)
            direct=stop@((z-true)**2).sum(1)
            assert abs(direct-np.diff(1/pp)@residual[:-1])<1.e-7
    print('800 telescoping and noise equalities')
if __name__=='__main__':check()
