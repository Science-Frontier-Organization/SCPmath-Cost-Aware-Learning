"""Exact distribution of the nonlinear AdamW descent direction for a single observation.
Reference history is reconstructed using the original CPU training code. No future labels
enter sampling. All measurements use frozen parameters and never train on evaluation data.
"""
from effects_measure import BASE,SEED,CELL,UNIT,torch,Segments,COUNT,P,optimizer,model,update,serialize,laws,DEST as CENTER,W,flops
from pair_real import ROOT as PAIR,CACHE
from utils import read_json,hash_of,write_json,write_table
import numpy as np, time,argparse
ROOT=CENTER.parent/'adam'
def origin():
    file=ROOT/'state.npz'
    if file.exists():return
    tr=Segments('train').attach()
    _,net=model.models()
    plan=P.Plan(tr,'uniform',CELL,SEED)
    opt=optimizer(net,plan.lr)
    bill=0;ep=[]
    for cap in P.GRID:
        if cap>P.MAIN:break
        while cap*UNIT-bill>=plan.maxcost:
            info,row=update(net,opt,tr,plan,bill,cap*UNIT-bill)
            bill+=int(row[0])
            ep.append(np.column_stack(info))
    with np.load(BASE/'training.npz') as z:assert np.array_equal(z['episodes'],np.concatenate(ep))
    with np.load(BASE/'causal-4096.npz') as z:
        assert all(np.array_equal(z[k],v.detach().numpy()) for k,v in net.state_dict().items())
    u=plan.steps
    def read(k):return torch.cat([opt.state[p][k].flatten() for p in net.parameters()])
    m,v=read('exp_avg'),read('exp_avg_sq')
    params=torch.cat([p.detach().flatten() for p in net.parameters()])
    with np.load(CENTER/'reference_causal.npz') as z:
        H=z['centers'][1]
        assert np.max(abs(m.double().numpy()/(1-.9**u)-H))<1.e-12
    with np.load(CENTER/'moments_causal.npz') as z:
        g=z['vectors'][0]
        zfull=z['full_cent'][3,0]
    d=Segments('test')
    rare=np.argmax(d.targ*zfull)
    print('replayed',u,'x',rare,'weight',d.targ[rare],'fraction',d.targ[rare]*zfull[rare]/(d.targ@zfull))
    serialize(file,steps=u,m=m.numpy(),v=v.numpy(),g=g,H=H,weights=params.numpy(),rare=rare,
        diagonal_rare_share=d.targ[rare]*zfull[rare]/(d.targ@zfull),lr=opt.param_groups[0]['lr'])
class Map:
    def __init__(self):
        with np.load(ROOT/'state.npz') as z:
            for k in ('m','v','g','H','weights'):setattr(self,k,torch.from_numpy(z[k]).float())
            self.u=int(z['steps'])
            self.lr=float(z['lr'])
            self.rare=int(z['rare'])
        self.m0=.9*self.m
        self.v0=.99*self.v
        self.adjust=.1/(1.-.9**(self.u+1))
        self.scale=(1.-.99**(self.u+1))**.5
        self.bias=1./(1.-.9**(self.u+1))
        self.zero=self.apply(torch.zeros_like(self.g))
        self.ref=self.apply(self.g)
    def apply(self,z,sl=slice(None)):
        # The stochastic component of the next parameter step, before multiplication by -lr.
        d=torch.addcmul(self.v0[sl],z,z,value=.01).sqrt_().div_(self.scale).add_(1.e-8)
        return torch.add(self.m0[sl],z,alpha=.1).mul_(self.bias).div_(d)
def check():
    rng=np.random.default_rng(716102)
    f=Map()
    # Compare with the actual fused-foreach choice of CPU AdamW on independent aggregate vectors.
    peak=0.
    for i in range(10):
        sample=f.g*float(1+i) if i<4 else torch.tensor(rng.normal(size=COUNT),dtype=torch.float32)*.001
        par=torch.nn.Parameter(f.weights.clone())
        lr=.01
        opt=torch.optim.AdamW([par],lr=lr,betas=(.9,.99),weight_decay=.01,foreach=True)
        opt.state[par]=dict(step=torch.tensor(float(f.u)),exp_avg=f.m.clone(),exp_avg_sq=f.v.clone())
        par.grad=sample
        opt.step()
        y=f.weights*(1-.01*lr)-lr*f.apply(sample)
        diff=float((par.detach()-y).norm()/(lr*f.apply(sample).norm()))
        peak=max(peak,diff)
    print('max difference/direction',peak)
    assert peak<1.e-5
    write_json(ROOT/'check.json',dict(checks=10,relative=peak,seed=716102,lr=lr,version=torch.__version__))
def cache(verify=True):
    meta=read_json(PAIR/'cache.json')
    assert CACHE.stat().st_size==meta['byte_count']
    if verify:assert hash_of(CACHE)==meta['sha256']
    return np.memmap(CACHE,mode='r',dtype='<f4',shape=tuple(meta['shape']))
def exact():
    f=Map();d=Segments('test');G=cache()
    idx=np.r_[0,d.K.cumsum()]
    assert idx[-1]==len(G)
    start=time.perf_counter()
    specs=[]
    for tag,w,pi,c in laws(d):
        m=np.einsum('ihj,ij->ih',c,d.valid/d.L[:,None])
        pmf=(d.targ*w)[:,None]*pi
        for label in (['raw'] if tag=='uniform' else ['raw','momentum']):
            specs.append((tag,label,pmf,c,m))
    centers=torch.zeros((len(specs),COUNT),dtype=torch.float64)
    emeans=torch.zeros_like(centers)
    records=[]
    gmax=0.;maxerr=0.
    with np.load(BASE/'scatter_causal.npz') as z:gram=z['dot'][0]
    for i in range(d.n):
        k=int(d.K[i]);a=torch.from_numpy(G[idx[i]:idx[i+1]].copy())
        if i%67==0:
            z=a.double()
            err=float(np.max(abs((z@z.T).numpy()-gram[i,:k,:k])))
            maxerr=max(maxerr,err)
            assert err<1.e-6
        desc=[];co=[];adj=[]
        for r,(tag,label,pmf,c,m) in enumerate(specs):
            for stop in np.flatnonzero(pmf[i]>0):
                desc.append((r,i,stop+1,pmf[i,stop],m[i,stop],flops(min((stop+1)*W,d.L[i]))/UNIT))
                co.append(c[i,stop,:k])
                adj.append((1.-m[i,stop]) if label=='momentum' else 0.)
        coef=torch.tensor(np.array(co),dtype=torch.float32)
        adj=torch.tensor(np.array(adj),dtype=torch.float32)
        y=coef@a
        y.addcmul_(adj[:,None],f.H)
        z=f.apply(y)
        def norm2(v):return v.square().sum(-1)
        agg=torch.stack([norm2(y-f.g),norm2(z),norm2(z-f.ref),z@f.g,
                         norm2(z-f.zero),z@f.ref,norm2(y)],dim=1).numpy()
        records.append(np.column_stack([desc,agg]))
        for j,(r,_,_,p,_,_) in enumerate(desc):
            centers[r].add_(z[j].double(),alpha=float(p))
            emeans[r].add_(y[j].double(),alpha=float(p))
        if (i+1)%200==0:print(i+1,round(time.perf_counter()-start,3),maxerr,flush=True)
    raw=np.concatenate(records)
    truth=f.ref.double()
    mg=f.g.double()
    s0=float((mg@truth))
    gnorm=float(mg.norm())
    results=[]
    for j,(tag,kind,*_) in enumerate(specs):
        z=raw[raw[:,0]==j]
        p=z[:,3];paid=p@z[:,5]
        assert abs(p.sum()-1)<1.e-9
        gradbias=float((emeans[j]-mg).norm())/gnorm
        assert gradbias<1.e-5
        moment=p@z[:,7];err=p@z[:,8]
        var=moment-float(centers[j]@centers[j])
        bias=float((centers[j]-truth).square().sum())
        assert abs(bias+var-err)<2.e-5*err
        rare=z[:,1]==f.rare
        share=(p[rare]@z[rare,8])/err
        individual=np.bincount(z[:,1].astype(int),p*z[:,8])
        aggregate=np.bincount(z[:,1].astype(int),p*z[:,6])
        result=dict(method=tag,correction=kind,actual_count=len(z),work=paid,gradient_bias_norm_rel=gradbias,
          gradient_MSE=p@z[:,6],gradient_product=paid*(p@z[:,6]),update_MSE=err,update_bias2=bias,
          update_variance=var,update_bias_fraction=bias/err,step_rms=float(f.lr*np.sqrt(err)),
          inner_true=p@z[:,9],inner_full=s0,inner_ratio=(p@z[:,9])/s0,
          centered_MSE=p@z[:,10],alignment=(p@z[:,11])/np.sqrt(float(truth@truth)*moment),
          rare_segment=f.rare,rare_contribution=share,largest_share=individual.max()/err,
          largest_segment=int(np.argmax(individual)),largest_grad_share=aggregate.max()/aggregate.sum())
        results.append(result)
        print(tag,kind,np.round([result[k] for k in ('work','gradient_product','update_MSE','update_bias_fraction',
                                       'inner_ratio','rare_contribution','largest_share')],6))
    serialize(ROOT/'outcomes.npz',raw=raw,update_mean=centers.numpy(),gradient_mean=emeans.numpy(),
        arms=np.array([[z[0],z[1]] for z in specs]),lr=f.lr,reference=f.ref.numpy(),elapsed=time.perf_counter()-start,
        columns='method segment h probability mass cost gradient_error update_norm2 update_error projected gradient_response alignment grad_norm2'.split())
    write_table(ROOT/'exact.csv',results)
def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=('init','exact'))
    stage=a.parse_args().stage
    if stage=='init':
        origin();check()
    else:exact()
if __name__=='__main__':main()
