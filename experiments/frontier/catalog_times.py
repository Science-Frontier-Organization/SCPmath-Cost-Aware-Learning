"""Independent reconstruction and paired CPU inference for the finite-corpus gradient estimator."""
import numpy as np
from math import log
from utils import write_table,write_json,read_json,hash_of,table
from stats_pair import critical,sup,holm,binom
from catalog_execute import (BASE,DEST,Schedule,Segments,UNIT,W,load_one,BUDGETS,SEEDS,
                              torch,serialize,OPTS,TUNE,flops)
from quotas import risk
import argparse
NBOOT=16000
RESAMPLE=68194

def prepare():
    from adam_exact import cache
    d=Segments('test')
    live=d.valid>0
    G=cache()
    assert live.sum()==len(G)
    names=['census']+list(BUDGETS)
    rows=[];weights=[];theory=[]
    main=read_json(BASE/'primary.json')
    with np.load(BASE/'scatter_causal.npz') as z:
        centered=z['all_fine_centered']
        group=z['all_fine_group']
    for f in names:
        plan=Schedule(d,'equal' if f=='census' else f,all_rows=f=='census')
        assert np.array_equal(plan.g,group)
        p=plan.p
        p.moments(centered)
        v=risk(p.raw[0],plan.n,p.N)
        work=float((plan.n*p.prices['expected']).sum())
        extra=0.
        if f=='nested':
            assert abs(v-main['mse'])<1.e-12 and abs(work-main['expected'])<1.e-7
            extra=main['extra_mse_bound']
        theory.append(dict(policy=f,expected=work,euclidean=v,extra_bound=extra,
              diagonal=risk(p.raw[1],plan.n,p.N),direction=risk(p.raw[2],plan.n,p.N)))
        for seed in ([4000] if f=='census' else SEEDS):
            length,coef,rescue,planned,paid=plan.draw(seed,independent=True)
            used=np.arange(d.valid.shape[1])*W<length[:,None]
            h=coef*d.L[:,None]*used
            if f=='census':assert np.max(abs(h-d.targ[:,None]*live))<1.e-13
            weights.append(h[live])
            rows.append([f,seed,planned/UNIT,paid/UNIT,int(length.sum()),int(rescue)])
    assert theory[2]['euclidean']>theory[3]['euclidean']>theory[1]['euclidean']+theory[1]['extra_bound']
    assert theory[4]['euclidean']<theory[1]['euclidean']
    print(theory)
    # This matrix is computed before actual timing. The scheduler does not read any reconstruction.
    co=torch.tensor(np.stack(weights),dtype=torch.float64)
    targets=torch.zeros((len(co),G.shape[1]),dtype=torch.float64)
    for step in range(0,len(G),256):
        targets.addmm_(co[:,step:step+256],torch.tensor(G[step:step+256],dtype=torch.float64))
        if step%2048==0:print(step,flush=True)
    from adam_exact import ROOT as REF
    with np.load(REF/'state.npz') as z:assert np.linalg.norm(targets[0].numpy()-z['g'])<1.e-10
    serialize(DEST/'replay.npz',values=np.array(rows),reference=targets.numpy(),weights=co.numpy(),
              names=['policy','seed','planned','paid','valid','rescue'],source=hash_of('catalog_execute.py'))
    write_table(DEST/'expected.csv',theory)

def intervals(arrays,comps):
    rng=np.random.default_rng(RESAMPLE)
    n=len(SEEDS)
    w=rng.multinomial(n,np.full(n,1./n),size=NBOOT)/n
    mx=np.zeros((NBOOT,3))
    rows=[]
    for h,j,kind in comps:
        a,b=arrays[h],arrays[j]
        for col,fam in [('seconds',0),('once',0),('cpu_sec',0),('paid',1),('charged',1),('dense_GF',1),
                        ('valid',1),('actual_tokens',1),('throughput_cost',1),('mse',2)]:
            x,y=a[col],b[col]
            center=np.log(x.mean()/y.mean())
            boot=np.log((w@x)/(w@y))
            se,v=sup(np.array([center]),boot[:,None])
            mx[:,fam]=np.maximum(mx[:,fam],v)
            less=int(np.sum(x<y))
            greater=int(np.sum(x>y))
            # Count ties against either alternative. Two-sided exact sign tests.
            pv=min(1.,2*binom(n,max(less,greater)))
            rows.append(dict(kind=kind,candidate=h,baseline=j,measure=col,family=fam,
                 mean_est=x.mean(),mean_control=y.mean(),gain=1.-np.exp(center),
                 log_ratio=center,log_se=se[0],wins=less,losses=greater,p=pv))
    c=critical(mx.max(1))
    for fam in range(3):
        qs=[r for r in rows if r['family']==fam]
        cs=critical(mx[:,fam])
        for r,padj in zip(qs,holm([r['p'] for r in qs])):
            theta,s=r['log_ratio'],r['log_se']
            r.update(holm_family=padj,lo=1.-np.exp(theta+cs*s),hi=1.-np.exp(theta-cs*s),
                     lo_all=1.-np.exp(theta+c*s),hi_all=1.-np.exp(theta-c*s))
    for r,p in zip(rows,holm([r['p'] for r in rows])):r['holm_all']=p
    return rows,dict(seed=RESAMPLE,B=NBOOT,all=c,time=critical(mx[:,0]),operations=critical(mx[:,1]),mse=critical(mx[:,2]))

def report():
    lock=read_json(DEST/'locked.json')
    assert lock['source']==hash_of('catalog_execute.py') and lock['scores']==hash_of(DEST/'tune.csv')
    tuning=table(DEST/'tune.csv')
    measured=table(DEST/'paired.csv')
    assert len(tuning)==len(TUNE)*len(OPTS)*2
    for stage,rows in [('tune',tuning),('paired',measured)]:
        for v in rows:
            path=DEST/stage/('{policy}_{seed}_{pad}_{tile}.npz'.format(**{k:(v[k] if k=='policy' else int(float(v[k]))) for k in ('policy','seed','pad','tile')}))
            assert hash_of(path)==v['sha']
    with np.load(DEST/'replay.npz') as z:
        assert z['source'].item()==lock['source']
        refs={(r[0],int(r[1])):(g,np.array(r[2:],float)) for r,g in zip(z['values'],z['reference'])}
    truth,cbill=load_one(DEST/'census.npz')
    base=refs['census',4000][0]
    err=np.linalg.norm(truth-base)/np.linalg.norm(base)
    assert err<1.e-4
    arms={};by_seed=[];ts=[];comp=[]
    uses=lock['choices']
    for a in ('nested','equal'):
        for which in range(2):
            def score(o):
                s=[float(r['seconds']) for r in tuning if r['policy']==a and tuple(int(float(r[k])) for k in ['pad','tile'])==o]
                assert len(s)==2
                return np.mean(s)
            assert tuple(uses[a][which])==min((o for o in OPTS if which==0 or o[0]==1),key=score)
    def name(f,which):
        x=uses['nested' if f=='nested' else 'equal'][which]
        return f+'_'+str(x[0])+'_'+str(x[1])
    def entry(f,which):
        label=name(f,which)
        if label in arms:return label
        pad,b=uses['nested' if f=='nested' else 'equal'][which]
        rs=[]
        for seed in SEEDS:
            path=DEST/'paired'/f'{f}_{seed}_{pad}_{b}.npz'
            g,v=load_one(path)
            ref,compare=refs[f,seed]
            assert np.max(abs(compare-np.array([v[k] for k in ('planned','paid','valid','rescue')])))<1.e-9
            re=np.linalg.norm(g-ref)/np.linalg.norm(ref)
            assert re<1.e-4
            mse=np.sum((g.astype(float)-truth)**2)
            r=dict(**v,mse=mse,gradient_replay_rel=re,once=v['seconds']+v['setup_once'],
                   throughput_cost=v['seconds']/v['valid'])
            digest=hash_of(path)
            s=next(x for x in measured if x['sha']==digest)
            for key in v:
                if key!='policy':assert float(s[key])==v[key]
            assert abs(float(s['mse'])-mse)<1.e-10
            assert int(v['seed'])==seed and v['policy']==f
            by_seed.append(dict(**r,arm=label,order=s['order']))
            rs.append(r)
        x=arms[label]={key:np.array([y[key] for y in rs]) for key in rs[0] if key!='policy'}
        expect=next(q for q in table(DEST/'expected.csv') if q['policy']==f)
        stat={key:v.mean() for key,v in x.items() if key!='seed'}
        ts.append(dict(arm=label,**stat,expected_mse=float(expect['euclidean']),upper_mse=float(expect['euclidean'])+float(expect['extra_bound']),
                    max_replay_rel=x['gradient_replay_rel'].max(),pooled_tokens_sec=x['valid'].sum()/x['seconds'].sum(),
                    stage_fraction=x['draw_sec'].sum()/x['seconds'].sum(),total_rescue=int(x['rescue'].sum())))
        return label
    for f in ('equal','easier','harder'):
        comp.append((entry('nested',0),entry(f,0),'chosen'))
    x,y=entry('nested',1),entry('easier',1)
    if (x,y) not in [t[:2] for t in comp]:comp.append((x,y,'no_padding'))
    assert len(measured)==len(by_seed)
    out,crit=intervals(arms,comp)
    for r in out:
        if r['measure'] in ('seconds','paid','charged','once'):
            print(r['kind'],r['baseline'],r['measure'],np.round([r[k] for k in ('gain','lo','hi','holm_family')],6))
    cost={a:sum(float(z['seconds']) for z in tuning if z['policy']==a) for a in ('nested','equal')}
    for name,rr in [('validated',by_seed),('summary',ts),('ratios',out)]:write_table(DEST/f'{name}.csv',rr)
    write_json(DEST/'stats.json',dict(critical=crit,checks=len(by_seed),source=hash_of('catalog_times.py'),
                census_error=err,census=cbill,dev_seconds=cost,paired=hash_of(DEST/'paired.csv')))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('task',choices=('prepare','report'))
    opt=a.parse_args()
    globals()[opt.task]()
