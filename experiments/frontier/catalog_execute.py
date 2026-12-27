"""Actual frozen-model gradient execution and timings. No update of the held-out model.
No outcome labels or gradient moments are used by the scheduler. Uses the certified overflow branch.
"""
import time, argparse,math
from engine import F,torch,serialize,COUNT
from chain import flops,UNIT
from catalog_extract import grouping
from catalog_eval import Directory,Planner
from catalog_inverse import make_plan
from catalog_replicate import BASE,get_model
from causal_data import Segments,W,M
from utils import write_json,hash_of,read_json,table,write_table
import numpy as np
DEST=BASE/'timing'
OPTS=tuple((pad,tile) for pad in (1,16,64) for tile in (1024,4096))
TUNE=(4201,4202)
SEEDS=tuple(range(4301,4317))
BUDGETS={'nested':.60,'equal':.60,'easier':.617,'harder':.618}
class Schedule:
    def __init__(self,d,arm,all_rows=False):
        t0=time.perf_counter()
        self.d=d
        self.arm=arm
        self.all_rows=all_rows
        self.nested=arm=='nested'
        p=self.p=Directory(d,grouping(d,'fine'))
        g=self.g=p.g
        self.idx=np.arange(len(p.N))
        self.rho=p.N[g]/d.N/d.story_lengths[d.owner]
        if self.nested:
            n,h=make_plan(d,p,BUDGETS[arm],'nested_length0.5')
            self.cap=int(round(h['cap']*UNIT))
            self.cut=h['d']
            self.h=h
        else:
            if all_rows:n=np.broadcast_to(p.N[:,None],(len(p.N),M)).copy()
            else:
                V=next(v for label,_,_,_,v,_ in p.designs({}) if label=='complete_length0.5')
                solver=Planner(p.N,p.prices['expected'],V,True)
                n=solver.integer(solver.maxbill*BUDGETS[arm])
            assert np.all(n==n[:,0:1])
            self.cap=int(d.actual.sum())
            self.cut=np.zeros(len(p.N),int)
        self.n=n
        self.sec=time.perf_counter()-t0

    def draw(self,seed,worst=False,independent=False):
        rng=np.random.default_rng(seed)
        p=self.p;d=self.d;n=self.n
        rank=np.empty(d.n,int)
        for u in p.ix:
            perm=u[np.argsort(-d.actual[u])] if worst else rng.permutation(u)
            rank[perm]=np.arange(len(u))
        # rank and all known metadata are available before running the network.
        h=((rank[:,None]<n[self.g])&(np.arange(M)<d.K[:,None])).sum(1)
        lens=np.minimum(h*W,d.L)
        planned=int(flops(lens).sum())
        rescue=planned>self.cap
        use=n
        if rescue:
            assert self.nested
            use=n.copy()
            for j in np.flatnonzero(self.cut):
                pool=p.ix[j]
                chosen=pool[h[pool]==p.K[j]]
                assert len(chosen)==n[j,-1]
                remove=rng.choice(chosen,size=self.cut[j],replace=False)
                h[remove]-=1
                use[j,p.K[j]-1:]-=self.cut[j]
            lens=np.minimum(h*W,d.L)
        real=int(flops(lens).sum())
        assert real<=self.cap
        if independent:
            for i in range(M):
                expected=np.where(p.K>i,use[:,i],0)
                assert np.array_equal(np.bincount(self.g,weights=(h>i).astype(float)),expected)
        coeff=self.rho[:,None]/use[self.g]
        if independent:
            # Scalar reconstruction with the actual membership and story lengths.
            for j in range(M):
                ids=np.flatnonzero(h>j)
                counts=np.bincount(self.g[ids],minlength=len(p.N))
                check=p.N[self.g[ids]]/(d.N*d.story_lengths[d.owner[ids]].astype(float)*counts[self.g[ids]])
                assert np.max(abs(check-coeff[ids,j]),initial=0)<1.e-13
        return lens,coeff,rescue,planned,real

def execute(net,sch,seed,pad,tile,worst=False,validate=False):
    t0=time.perf_counter()
    cpu=time.process_time()
    d=sch.d
    lens,coef,rescue,original,paid=sch.draw(seed,worst,validate)
    prices=((lens+pad-1)//pad)*pad
    charged=int(flops(prices).sum())
    dense=charged+3*3*2*64*int(np.sum(prices*(prices-1)))
    order=np.argsort(prices,kind='stable')
    order=order[prices[order]>0]
    sizes,starts=np.unique(prices[order],return_index=True)
    slices=np.split(order,starts[1:])
    weights=torch.from_numpy(coef.astype('f'))
    planning=time.perf_counter()-t0
    net.zero_grad(set_to_none=True)
    batches=0
    for t,ix in zip(sizes,slices):
        t=int(t)
        b=max(1,tile//t)
        for j in range(0,len(ix),b):
            block=ix[j:j+b]
            i=torch.from_numpy(block)
            x=d.x[i,:t]
            y=d.y[i,:t]
            # The last partial block of a full segment is already masked by d.attach().
            # A truncated prefix always ends at a multiple of 64, hence never needs padding.
            if validate:assert np.all((y!=-100).sum(1).numpy()==lens[block])
            logit=net(x)
            ce=F.cross_entropy(logit.flatten(0,1),y.reshape(-1),reduction='none').reshape(-1,t)
            if sch.nested:
                w=weights[i].repeat_interleave(W,1)[:,:t]
                obj=(w*ce).sum()
            else:obj=ce.sum(1)@weights[i,0]
            obj.backward()
            batches+=1
    grad=torch.cat([p.grad.flatten() for p in net.parameters()])
    elapsed=time.perf_counter()-t0
    cpusec=time.process_time()-cpu
    assert np.isfinite(grad.detach().numpy()).all()
    return grad.detach().numpy(),dict(seed=int(seed),policy=sch.arm,pad=pad,tile=tile,seconds=elapsed,cpu_sec=cpusec,
            draw_sec=planning,setup_once=sch.sec,planned=original/UNIT,paid=paid/UNIT,charged=charged/UNIT,
            effective_GF=paid/1.e9,charged_GF=charged/1.e9,dense_GF=dense/1.e9,rescue=int(rescue),
            valid=int(lens.sum()),actual_tokens=int(prices.sum()),batches=batches,segments=len(order),
            token_sec=lens.sum()/elapsed,limit=sch.cap/UNIT)

def setup(split):
    d=Segments(split).attach()
    net=get_model('causal')
    model_status=[v.requires_grad for v in net.parameters()]
    assert all(model_status)
    # Warm the network and libraries on real lengths without measuring or updating the parameters.
    for t in (64,192,384,512):
        i=np.where(d.K==8)[0][:2]
        F.cross_entropy(net(d.x[i,:t]).flatten(0,1),d.y[i,:t].reshape(-1)).backward()
        net.zero_grad(set_to_none=True)
    return d,net

def smoke():
    d=Segments('test')
    for arm in BUDGETS:
        s=Schedule(d,arm)
        samples=[s.draw(j,False,True)[-1]/UNIT for j in range(360)]
        _,_,r,planned,real=s.draw(3800,True,True)
        print('draw',arm,np.mean(samples),planned/UNIT,real/UNIT,s.cap/UNIT,r)
        if arm=='nested':
            assert r and abs(s.h['top']-planned/UNIT)<1.e-6 and abs(s.h['cap']-8447.348940381395)<1.e-6
    # Check selected-prefix code on a tiny, representative subpopulation with an independent graph.
    d=Segments('extra').attach()
    net=get_model('causal')
    sch=Schedule(d,'nested')
    lens,coef,*_=sch.draw(2,True,True)
    active=np.flatnonzero(lens>0)
    ii=np.random.default_rng(33).choice(active,36,replace=False)
    g=[]
    for mode in ('full','natural','padded'):
        net.zero_grad(set_to_none=True)
        for i in ii:
            j=int(lens[i])
            t={'full':int(d.L[i]),'padded':math.ceil(j/64)*64,'natural':j}[mode]
            loss=F.cross_entropy(net(d.x[i:i+1,:t])[0],d.y[i,:t],reduction='none')
            if mode=='full':
                obj=sum(loss[k:min(k+64,j)].sum()*float(coef[i,k//64]) for k in range(0,j,64))
            else:
                obj=loss@torch.from_numpy(np.repeat(coef[i],64)[:t].astype('f'))
            obj.backward()
        g.append(torch.cat([p.grad.flatten() for p in net.parameters()]).double())
    errors=[float((x-g[0]).norm()/g[0].norm()) for x in g[1:]]
    print(errors)
    assert max(errors)<1.e-4
    write_json(DEST/'smoke.json',dict(errors=errors,segments=ii.tolist(),seed=33,draws=360))
def save_one(path,g,r):
    serialize(path,gradient=g,columns=list(r),values=[str(v) for v in r.values()])
def load_one(path):
    with np.load(path) as z:
        a=dict(zip(z['columns'].tolist(),z['values'].tolist()))
        r={k:(v if k=='policy' else float(v)) for k,v in a.items()}
        return z['gradient'],r

def tune():
    d,net=setup('extra')
    rng=np.random.default_rng(46666)
    plans={f:Schedule(d,f) for f in ('nested','equal')}
    dest=DEST/'tune'
    dest.mkdir(exist_ok=True)
    rows=[]
    for s in TUNE:
        order=[(a,*cfg) for a in plans for cfg in OPTS]
        rng.shuffle(order)
        seen={}
        for a,pad,b in order:
            path=dest/f'{a}_{s}_{pad}_{b}.npz'
            if not path.exists():
                g,r=execute(net,plans[a],s,pad,b)
                save_one(path,g,r)
            g,r=load_one(path)
            seen.setdefault(a,g)
            err=np.linalg.norm((g-seen[a]).astype('f8'))/np.linalg.norm(g)
            assert err<.0002
            rows.append(dict(**r,rel_err=err,sha=hash_of(path)))
            print('tune',s,a,pad,b,r['seconds'],err,flush=True)
    def best(a,exact):
        def score(opt):
            z=[r['seconds'] for r in rows if r['policy']==a and (r['pad'],r['tile'])==opt]
            assert len(z)==len(TUNE)
            return np.mean(z)
        return min((z for z in OPTS if not exact or z[0]==1),key=score)
    choices={a:[best(a,False),best(a,True)] for a in plans}
    print(choices)
    write_table(DEST/'tune.csv',rows)
    write_json(DEST/'locked.json',dict(choices=choices,source=hash_of(__file__),scores=hash_of(DEST/'tune.csv')))
def runs():
    lock=read_json(DEST/'locked.json')
    assert lock['source']==hash_of(__file__) and lock['scores']==hash_of(DEST/'tune.csv')
    d,net=setup('test')
    dest=DEST/'paired'
    dest.mkdir(exist_ok=True)
    plans={f:Schedule(d,f) for f in BUDGETS}
    rng=np.random.default_rng(68193)
    def opname(a,which):return lock['choices']['nested' if a=='nested' else 'equal'][which]
    tasks=[(a,*opname(a,0)) for a in BUDGETS]
    for a in ['nested','easier']:
        t=(a,*opname(a,1))
        if t not in tasks:tasks.append(t)
    target=DEST/'census.npz'
    if not target.exists():
        g,r=execute(net,Schedule(d,'equal',True),4000,1,2048,validate=True)
        save_one(target,g,r)
    truth,_=load_one(target)
    truth=truth.astype(float)
    rows=[]
    for s in SEEDS:
        jobs=tasks.copy();rng.shuffle(jobs)
        for j,(a,pad,b) in enumerate(jobs):
            path=dest/f'{a}_{s}_{pad}_{b}.npz'
            if not path.exists():
                g,r=execute(net,plans[a],s,pad,b)
                save_one(path,g,r)
            g,r=load_one(path)
            v=(g-truth)@(g-truth)
            rows.append(dict(**r,order=j,mse=v,sha=hash_of(path)))
            print('run',s,j,a,pad,b,r['seconds'],v,flush=True)
    write_table(DEST/'paired.csv',rows)
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('mode',choices=['smoke','tune','runs'])
    DEST.mkdir(exist_ok=True)
    opts=args.parse_args()
    globals()[opts.mode]()
