"""Additional timing of the pre-selected length + covariance prior. Old directory only."""
from catalog_execute import (Schedule,execute,setup,save_one,load_one,OPTS,TUNE,SEEDS,Segments,
                 M,W,UNIT,grouping,Directory,serialize)
from quota_model import design,methods,working,weights,BASE,ROOT_RUN,Planner,risk
from utils import ROOT,hash_of,write_table,read_json,write_json,table
import time,itertools,sys
import numpy as np
DEST=BASE/'cpu'
ARMS=('prior','equal','easier','harder')
PRIOR=tuple(methods())[9]
FULL=tuple(methods())[66]
def dep():
    src=[ROOT/v for v in ['prior_execute.py','catalog_execute.py','quota_model.py','catalog_times.py','quotas.py','docs/先验目录计时约定.md']]
    src+=[BASE/'selection.json',BASE/'dev.csv']
    return {s.relative_to(ROOT).as_posix():hash_of(s) for s in src}
class Proposed(Schedule):
    def __init__(self,d,arm,price):
        start=time.perf_counter()
        self.d=d;self.arm=arm;self.nested=arm=='prior'
        p=self.p=Directory(d,grouping(d,'fine'))
        self.g=p.g;self.idx=np.arange(len(p.N))
        self.rho=p.N[p.g]/d.N/d.story_lengths[d.owner]
        if self.nested:
            about,raw=design(p,PRIOR,price)
            self.cap=int(round(about['cap']*UNIT))
            self.n=raw['n'];self.cut=raw['d'];self.beta=raw['beta']
            self.tables=[];self.about=about;self.raw=raw
            for cut in (0,1):
                n=self.n-cut*self.cut[:,None]*(np.arange(M)[None,:]>=p.K[:,None]-1)
                self.tables.append(weights(self.beta,n))
        else:
            V,_=working(p,FULL[2],0)
            h=Planner(p.N,p.prices['expected'],V,True)
            self.n=h.integer(price*h.maxbill)
            self.cap=int(d.actual.sum())
            self.cut=np.zeros(len(p.N),int)
        self.sec=time.perf_counter()-start
    def draw(self,seed,worst=False,independent=False):
        lens,coef,r,planned,paid=super().draw(seed,worst,independent)
        if self.nested:
            h=(lens+W-1)//W
            coef=self.tables[int(r)][self.g,np.maximum(h-1,0)]*self.rho[:,None]
            coef[h==0]=0.
            if independent:
                n=self.n-self.cut[:,None]*int(r)*(np.arange(M)[None,:]>=self.p.K[:,None]-1)
                sums=np.zeros_like(n,float)
                np.add.at(sums,self.g,coef/self.rho[:,None])
                assert np.max(abs(sums-self.p.active))<1.e-9
                assert coef.min()>-1.e-12
                # Recompute the telescope backwards without using the table formula.
                direct=np.zeros_like(coef)
                for j in range(M):
                    ix=h>j
                    tmp=(self.beta[self.g[ix],j]/n[self.g[ix],j])*self.rho[ix]
                    direct[ix,:j+1]+=tmp[:,None]
                    if j:
                        tmp=(self.beta[self.g[ix],j-1]/n[self.g[ix],j])*self.rho[ix]
                        direct[ix,:j]-=tmp[:,None]
                assert np.max(abs(direct-coef))<1.e-13
        return lens,coef,r,planned,paid
def pricing():
    ss=read_json(BASE/'selection.json')
    assert ss['picks']['prefix']==9 and ss['picks']['complete_fine']==66
    assert all(hash_of(ROOT/p)==v for p,v in ss['inputs'].items())
    d=Segments('test')
    base=Proposed(d,'prior',.6)
    with np.load(ROOT_RUN/'scatter_causal.npz') as f:
        p=base.p
        p.moments(f['all_fine_centered'])
    V=p.residual(base.beta)[0]
    first=risk(V,base.n,p.N)
    extra=base.raw['penalty']@V[np.arange(len(base.n)),p.K-1]
    bound=first+extra
    old=next(z for z in table(BASE/'dev.csv') if int(z['index'])==9 and z['state']=='causal' and z['metric']=='identity')
    assert abs(bound-float(old['bound']))<1.e-11
    grid=[]
    v,_=working(p,FULL[2],0)
    h=Planner(p.N,p.prices['expected'],v,True)
    for j in range(600,701):
        t=j/1000.
        n=h.integer(t*h.maxbill)
        mse=risk(p.raw[0],n,p.N)
        grid.append(dict(frac=t,expected=h.price(n),mse=mse,relative=mse/bound-1.,prior=first,extra=extra))
    pick=next(j for j,v in enumerate(grid) if v['mse']<=bound)
    assert pick>0
    price=dict(prior=.6,equal=.6,easier=grid[pick-1]['frac'],harder=grid[pick]['frac'])
    print('bracket',grid[pick-1:pick+1])
    checks=[]
    for a,t in price.items():
        s=Proposed(d,a,t)
        for seed in list(range(200))+[701]:
            lens,coeff,r,planned,real=s.draw(seed,seed==701,True)
            assert real<=s.cap and (not r or a=='prior')
            checks.append(dict(arm=a,seed=seed,worst=int(seed==701),work=real/UNIT,cap=s.cap/UNIT,rescue=int(r)))
        if a=='prior':assert r
    write_table(DEST/'grid.csv',grid)
    write_table(DEST/'check.csv',checks)
    write_json(DEST/'prices.json',dict(input=dep(),prior=PRIOR,complete=FULL,prices=price,grid=hash_of(DEST/'grid.csv')))
def prices():
    z=read_json(DEST/'prices.json')
    assert z['input']==dep() and z['grid']==hash_of(DEST/'grid.csv')
    return z['prices']
def choose(rows,arm,exact):
    def speed(opt):
        z=[float(v['seconds']) for v in rows if v['policy']==arm and
                 (int(float(v['pad'])),int(float(v['tile'])))==opt]
        assert len(z)==len(TUNE)
        return np.mean(z)
    return min((o for o in OPTS if o[0]==1 or not exact),key=speed)
def tune():
    ps=prices()
    d,net=setup('extra')
    plans={a:Proposed(d,a,ps[a]) for a in ('prior','equal')}
    rng=np.random.default_rng(78234)
    dest=DEST/'tune'
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for s in TUNE:
        order=[(a,*o) for a in plans for o in OPTS]
        rng.shuffle(order)
        seen={}
        for j,(a,pad,b) in enumerate(order):
            path=dest/f'{a}_{s}_{pad}_{b}.npz'
            if not path.exists():
                g,r=execute(net,plans[a],s,pad,b)
                save_one(path,g,r)
            g,r=load_one(path)
            seen.setdefault(a,g)
            err=np.linalg.norm((g-seen[a]).astype('f8'))/np.linalg.norm(g)
            assert err<.0002
            rows.append(dict(**r,order=j,err=err,sha=hash_of(path)))
            print('tune',s,j,a,pad,b,r['seconds'],err,flush=True)
    choices={a:[choose(rows,a,mode) for mode in (False,True)] for a in plans}
    print(choices)
    write_table(DEST/'tune.csv',rows)
    write_json(DEST/'locked.json',dict(choices=choices,prices=hash_of(DEST/'prices.json'),scores=hash_of(DEST/'tune.csv')))
def tasks():
    lock=read_json(DEST/'locked.json')
    assert lock['prices']==hash_of(DEST/'prices.json') and lock['scores']==hash_of(DEST/'tune.csv')
    rows=table(DEST/'tune.csv')
    assert len(rows)==len(TUNE)*len(OPTS)*2
    for a in lock['choices']:
        for i in (0,1):assert choose(rows,a,i)==tuple(lock['choices'][a][i])
    def get(a,i):return (a,*lock['choices']['prior' if a=='prior' else 'equal'][i])
    todo=[get(a,0) for a in ARMS]
    for a in ('prior','easier'):
        variant=get(a,1)
        if variant not in todo:todo.append(variant)
    return todo,get
def runs():
    px=prices();todo,_=tasks()
    dest=DEST/'paired';dest.mkdir(exist_ok=True)
    d,net=setup('test')
    plans={a:Proposed(d,a,px[a]) for a in px}
    from catalog_execute import DEST as ORIGINAL
    truth=load_one(ORIGINAL/'census.npz')[0].astype(float)
    rows=[];rng=np.random.default_rng(78235)
    for s in SEEDS:
        jobs=todo.copy();rng.shuffle(jobs)
        for j,(a,pad,b) in enumerate(jobs):
            path=dest/f'{a}_{s}_{pad}_{b}.npz'
            if not path.exists():
                g,r=execute(net,plans[a],s,pad,b)
                save_one(path,g,r)
            g,r=load_one(path)
            mse=np.sum((g-truth)**2)
            rows.append(dict(**r,order=j,mse=mse,sha=hash_of(path)))
            print('run',s,j,a,pad,b,r['seconds'],mse,flush=True)
    write_table(DEST/'paired.csv',rows)
if __name__=='__main__':
    assert sys.argv[1] in ('pricing','tune','runs')
    globals()[sys.argv[1]]()
