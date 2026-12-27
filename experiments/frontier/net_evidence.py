"""Additional simultaneous tests. Point estimates never choose a new training configuration.
Run after the original report has been sealed. Uses only immutable score files and run logs.
"""
import numpy as np
import argparse,itertools
from stats_pair import CUTS,METRICS,risk,sup,critical,holm,binom
from utils import ROOT,OUT,hash_of,read_json,table,write_table,write_json

TRACK=('lm','causal','effects','marginal')
COST=('cap','main_gflops','dense_gflops','train_sec','process_sec')
NBOOT=6000
SEP=.975
def load_stage(track):
    base=OUT/('lm' if track=='lm' else 'causal')
    old=read_json(base/'locked.json')
    path=base if track in ('lm','causal') else (base/track)
    report=path/'report'
    spec=read_json(report/'inference.json')
    refs=spec['references']
    primary=(track,track+'_full') if track in ('effects','marginal') else (old['primary'],old['strong'])
    if track=='lm':
        pool='full thin few fixed flat crop iid is rr lazy'.split()
        complete='full thin few is'.split()
        choices='auto resid ipw'.split()
    else:
        pool=spec['pool']
        complete=list(dict.fromkeys(old['aliases'].get(k,k) for k in ('uniform','thin','full','few','length','history')))
        choices=['joint','residual','ipw']
        if track in ('effects','marginal'):
            complete.append('effects_full')
            choices.insert(0,'effects')
        if track=='marginal':
            complete.append('marginal_full')
            choices.insert(0,'marginal')
    with np.load(report/'bootstrap.npz') as x:
        names,caps,seeds=map(lambda key:x[key].tolist(),('names','caps','seeds'))
        ctr,by,b,sw=(x[k] for k in ('mean','by_seed','replicates','sw'))
    caps=list(map(int,caps))
    main=int(spec['main'])
    assert len(seeds)==24 and len(sw)==NBOOT
    assert all(v in names for v in pool+complete+choices+refs+list(primary))
    assert primary[1] in refs
    assert set(pool+choices)==set(names) and set(complete)<=set(pool)
    assert len(set(names))==len(names)
    grid=list(itertools.product(names,caps))
    ids={ij:t for t,ij in enumerate(grid)}
    T=len(grid)
    out=report/'evidence'
    meta=dict(track=track,main=main,primary=primary,strong=old['strong'],pool=pool,complete=complete,
              choices=choices,names=names,caps=caps,refs=refs,grid=grid,ids=ids,seeds=seeds)
    return report,out,meta,ctr.reshape(T,5),by.reshape(T,len(seeds),5),b.reshape(T,NBOOT,5),sw

def direct_tests(meta,ctr,by,b):
    ids,main,grid=meta['ids'],meta['main'],meta['grid']
    a,o=(ids[(f,main)] for f in meta['primary'])
    primary=risk(ctr[a],ctr[o])
    se,v=sup(primary,risk(b[a],b[o]))
    rows=[]
    tags=[('single',.95),('four',1.-.05/4)]
    if meta['track']!='marginal':tags.insert(1,('three',1.-.05/3))
    if meta['track'] in ('lm','causal'):tags.insert(1,('two',.975))
    for tag,q in tags:
        z=critical(v,q)
        lower=primary-z*se;upper=primary+z*se
        for j,metric in enumerate(METRICS):
            rows.append(dict(family=tag,level=q,critical=z,method=grid[a][0],reference=grid[o][0],metric=metric,
                        delta=primary[j],lo=lower[j],hi=upper[j],D=primary.max(),D_lo=lower.max(),D_hi=upper.max()))
    # Use every contrast of the original report to form the expanded quality band.
    pairs=set()
    for i,(f,k) in enumerate(grid):
        for g in meta['refs']:
            pairs.add((i,ids[g,k]))
            pairs.add((i,ids[g,main]))
        if k==main:
            for g in meta['names']:pairs.add((i,ids[g,k]))
    mx=np.zeros(len(v));diff=[]
    for a,o in sorted(pairs):
        point=risk(ctr[a],ctr[o])
        se,u=sup(point,risk(b[a],b[o]))
        mx=np.maximum(mx,u)
        diff.append((a,o,point,se))
    z=critical(mx,SEP)
    bands={}
    detail=[]
    for a,o,d,se in diff:
        f,k=grid[a];g,q=grid[o]
        if g not in meta['refs'] or q!=main:continue
        value=((d-z*se).max(),d.max(),(d+z*se).max())
        bands[a,g]=value
        detail.append(dict(method=f,cap=k,reference=g,lo=value[0],D=value[1],hi=value[2],
                driver=METRICS[np.argmax(d)],upper_driver=METRICS[np.argmax(d+z*se)],
                **{metric:d[v] for v,metric in enumerate(METRICS)}))
    assert len(bands)==len(grid)*len(meta['refs'])
    return rows,bands,detail,dict(global95=critical(mx),global975=z,primary95=critical(v),total_pairs=len(pairs))

def arrays(meta,report,sw):
    data=table(report/'runs.csv')
    saved=table(report/'summary.csv')
    summary={(r['method'],int(r['cap'])):r for r in saved}
    by={(r['stage'],r['method'],int(r['cap']),int(r['seed'])):r for r in data}
    assert len(data)==len(by)
    grid=meta['grid']
    timed=sorted({int(r['seed']) for r in data if r['stage']=='time'})
    if len(timed)==4:
        seq=np.array(list(itertools.product(range(4),repeat=4)))
        tw=np.eye(4)[seq].mean(1)
    else:
        assert len(timed)==12
        tw=np.random.default_rng(570805).multinomial(12,np.ones(12)/12,size=NBOOT)/12.
    out={}
    for c in COST[1:]:
        work=c.endswith('_gflops')
        ids=meta['seeds'] if work else timed
        w=sw/len(ids) if work else tw
        stage='confirm' if work else 'time'
        x=np.array([[float(by[stage,f,k,i][c]) for f,k in grid] for i in ids])
        if c!='process_sec':
            name=c if work else 'serial_sec'
            y=np.array([float(summary[q][name]) for q in grid])
            assert np.max(abs(x.mean(0)/y-1))<1.e-10
        assert np.all(x>0)
        out[c]=(x,x.mean(0),w@x)
    return out,timed

def time_cost(meta,arrays):
    grid,ids,main=meta['grid'],meta['ids'],meta['main']
    N=len(grid)
    bounds={}
    nominal=np.array([k for f,k in grid])
    bounds['cap']=np.tile(nominal,(3,1))
    cost_rows=[];test_rows=[]
    notes={}
    for tag in ('work','clock'):
        vals=[];direct=[]
        # Bonferroni over work and time families. Within each, all prices and log ratios are joint.
        for c,(x,y,b) in arrays.items():
            if (tag=='work')!=c.endswith('_gflops'):continue
            if not vals:mx=np.zeros(len(b))
            tau=np.log(y)
            roll=np.log(b)
            s,z=sup(tau,roll)
            mx=np.maximum(mx,z)
            vals.append((c,y,s))
            for f in meta['refs']:
                for k in meta['caps']:
                    ref=ids[f,k]
                    group=np.arange(N) if k==main else np.array([i for i,(_,cap) in enumerate(grid) if cap==k])
                    use=group[group!=ref]
                    ratio=tau[use]-tau[ref]
                    se,z=sup(ratio,roll[:,use]-roll[:,[ref]])
                    mx=np.maximum(mx,z)
                    for j,t in enumerate(use):
                        a,cap=grid[t]
                        ok=int(np.sum(x[:,t]<x[:,ref]))
                        lose=int(np.sum(x[:,t]>x[:,ref]))
                        pv=min(1.,2*binom(len(x),max(ok,lose)))
                        direct.append(dict(cost=c,method=a,cap=cap,reference=f,target=k,n=len(x),
                                mean=y[t],reference_mean=y[ref],log_ratio=ratio[j],log_se=se[j],
                                wins=ok,losses=lose,p=pv,group=tag))
        q=1.-(1.-SEP)/2.
        z=critical(mx,q)
        notes[tag]=dict(critical=z,level=q,comparisons=len(direct),B=len(mx))
        for c,y,s in vals:
            bounds[c]=np.array([np.exp(-z*s)*y,y,np.exp(z*s)*y])
            for t,(a,cap) in enumerate(grid):
                low,point,hi=bounds[c][:,t]
                cost_rows.append(dict(cost=c,method=a,cap=cap,lo=low,point=point,hi=hi,log_se=s[t]))
        for r,p in zip(direct,holm([v['p'] for v in direct])):
            d,v=r['log_ratio'],r['log_se']
            r.update(holm_within=p,gain=1.-np.exp(d),lo=1.-np.exp(d+z*v),hi=1.-np.exp(d-z*v))
            test_rows.append(r)
    for r,p in zip(test_rows,holm([v['p'] for v in test_rows])):r['holm']=p
    return bounds,cost_rows,test_rows,notes

def envelope(info,bands,cost):
    grid=info['grid'];refs=info['refs']
    every=np.arange(len(grid))
    rows=[];allcost=[]
    for g in refs:
        quality=np.array([bands[i,g] for i in every]).T
        for delta in CUTS:
            for c,U in cost.items():
                def best(pool):
                    mask=np.array([a in pool for a,_ in grid])
                    out=[]
                    for j in range(3):
                        valid=every[mask&(quality[j]<=delta)]
                        if not len(valid):
                            out.append((None,None,None))
                            continue
                        winner=valid[np.argmin(U[j,valid])]
                        a,k=grid[winner]
                        out.append((a,k,U[j,winner]))
                    if out[1][2] is not None:assert out[0][2]<=out[1][2]+1.e-9
                    if out[2][2] is not None:assert out[1][2]<=out[2][2]+1.e-9
                    return out
                def header(out,side):
                    return {side+'_'+j+'_'+k:v for j,s in zip(('possible','point','certified'),out)
                                            for k,v in zip(('arm','cap','price'),s)}
                selected={a:best([a]) for a in info['names']}
                common=dict(reference=g,target=info['main'],threshold=delta,cost=c)
                for a,trial in selected.items():
                    allcost.append(dict(method=a,**common,**header(trial,'trial')))
                for a in info['choices']:
                    trial=selected[a]
                    pools=dict(complete=info['complete'],protocol=info['pool'],
                               all=[b for b in info['names'] if b!=a])
                    for label,pool in pools.items():
                        other=best(pool)
                        def gain(j):
                            x=trial[2-j][2];y=other[j][2]
                            return (1-x/y) if x is not None and y is not None else None
                        low,mid,high=map(gain,range(3))
                        if low is not None and mid is not None:assert low<=mid+1.e-9
                        if high is not None and mid is not None:assert mid<=high+1.e-9
                        rows.append(dict(method=a,**common,pool=label,lower=low,point=mid,upper=high,
                             **header(trial,'trial'),**header(other,'other')))
    return allcost,rows
def run(track):
    report,out,meta,ctr,by,b,sw=load_stage(track)
    primary,bands,detail,q=direct_tests(meta,ctr,by,b)
    frozen=read_json(report/'inference.json')
    assert abs(q['global95']-frozen['all'])<1.e-8 and abs(q['primary95']-frozen['primary'])<1.e-8
    assert q['total_pairs']==frozen['comparisons']
    X,timed=arrays(meta,report,sw)
    prices,rows,tests,w=time_cost(meta,X)
    allcost,net=envelope(meta,bands,prices)
    out.mkdir(exist_ok=False)
    for name,rr in [('primary',primary),('quality',detail),('prices',rows),('comparison',tests),
                 ('cost',allcost),('net',net)]:write_table(out/f'{name}.csv',rr)
    write_json(out/'summary.json',dict(**{k:v for k,v in meta.items() if k not in ('grid','ids')},quality=q,cost=w,
        source=hash_of(__file__),time_seeds=timed,timing_seed=(None if len(timed)==4 else 570805),
        inputs={f:hash_of(report/f) for f in ('inference.json','runs.csv','summary.csv','bootstrap.npz')},
        plan=hash_of(ROOT/'docs'/'净收益与计时约定.md')))
    for r in primary[::5]:print(track,r['family'],np.round([r[x] for x in ('D','D_lo','D_hi')],5))
    for v in net:
        if v['reference']==meta['primary'][1] and v['method']==meta['primary'][0] and v['pool']=='all' and v['cost']=='cap':
            print(v['threshold'],[v[x] for x in ('lower','point','upper')])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('track',choices=TRACK)
    run(a.parse_args().track)
