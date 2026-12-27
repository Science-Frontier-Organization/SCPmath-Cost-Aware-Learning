"""Secondary study, reusing exactly the same 512 story/seed bootstrap for every arm."""
from utils import write_table,write_json,hash_of,table,read_json,ROOT
from marginal_audit import OUT,ARMS,P,SEQ,locked,Segments
from chain import UNIT
from causal_audit import masks,locked as locked_base
from causal_summary import details
from lm_summary import avg
from stats_pair import Cross,contrasts_for,grids,inference,METRICS,save_cross
import numpy as np
def combine(r):
    return {k:(v if k in ('method','stage') else int(float(v)) if k in ('cap','seed','cell') else float(v)) for k,v in r.items()}
def summarize():
    new=locked();old=locked_base()
    dest=OUT/'report'
    if dest.exists():raise FileExistsError(dest)
    path=SEQ/'effects'/'report'
    o=read_json(path/'inference.json')
    seeds=P.SEED_TEST;time=P.SEED_TIME
    caps=P.GRID;main=P.MAIN
    names=tuple(old['choices'])+('effects','effects_full')+ARMS
    full=tuple(dict.fromkeys([old['strong'],old['complete'],'uniform',old['aliases'].get('thin','thin'),'effects_full','marginal_full']))
    pool=tuple(o['pool'])+('marginal_full',)
    tr=Segments('train')
    d,long,hard=masks('test2')
    cross=Cross(len(seeds),long,hard,nboot=6000,seed=6518560)
    array=[]
    with np.load(path/'bootstrap.npz') as z:
        assert tuple(z['names'])==names[:-2] and tuple(z['caps'])==caps and tuple(z['seeds'])==seeds
        assert np.array_equal(np.rint(cross.sw*len(seeds)),z['sw'])
        assert np.array_equal(np.rint(cross.ew*d.N),z['ew'])
        for k in ('mean','by_seed','replicates'):
            a=z[k]
            array.append(np.concatenate([a,np.zeros((2,*a.shape[1:]))],0))
    charge=table(path/'charge.csv')
    runs=[combine(r) for r in table(path/'runs.csv')]
    control=[]
    for f in ARMS:
        v=[];i=names.index(f)
        c=new['choices'][f]
        for stage,ids in [('confirm',seeds),('time',time)]:
            checks={r['file']:r['sha256'] for r in table(ROOT/'audit'/f'marginal_{stage}.csv')}
            for seed in ids:
                file=OUT/stage/f'{f}-{c:02d}-{seed}.npz'
                assert checks[file.name]==hash_of(file)
                with np.load(file) as z:
                    stats=details(z,tr,f,stage,seed,c)
                    if stage=='confirm':v.append(z['scores'])
                    for r in stats:
                        n=r['steps']
                        st=z['updates'][:n]
                        ep=z['episodes'][:int(st[-1,2])]
                        ids=ep[:,0].astype(int)
                        mass=(ep[:,7:]*tr.valid[ids]).sum(1)
                        err=np.max(abs(np.add.reduceat(mass,np.r_[0,st[:-1,2].astype(int)])-1.))
                        assert err<1.e-8
                        control.append(dict(method=f,stage=stage,seed=seed,cap=r['cap'],steps=n,
                                    singletons=int(np.sum(st[:,4]==1)),min_mass=mass.min(),max_mass=mass.max(),
                                    mean_mass=mass.mean(),error=err,negative_mass=np.maximum(-mass,0).sum()))
                    runs.extend(stats)
        obs=np.stack(v)
        for j,k in enumerate(caps):
            for group,a in zip(array,cross.estimate(obs[:,j])):group[i,j]=a
        print('paired additional',f,flush=True)
    pairs=contrasts_for(names,caps,full,main)
    crit,risk,metrics,values,exact=inference(names,caps,array,main,ARMS,pairs)
    arms=[combine(r) for r in table(path/'summary.csv')]
    level={(r['method'],r['cap'],r['metric']):r['mean'] for r in values}
    for f in ARMS:
        i=names.index(f)
        for j,k in enumerate(caps):
            rr=[r for r in runs if r['method']==f and r['cap']==k]
            a=avg([r for r in rr if r['stage']=='confirm'])
            sr=[r for r in rr if r['stage']=='time']
            t=avg(sr)
            a.update(serial_sec=t['train_sec'],serial_token_sec=t['token_sec'],serial_episodes_sec=t['episodes_sec'],
                serial_paid=t['paid'],serial_blocks_sec=t['blocks_sec'],serial_setup_sec=t['setup_sec'],
                serial_plan_sec=t['plan_sec'],serial_proxy_sec=t['proxy_sec'],serial_overhead_share=t['setup_plan_proxy_share'],
                serial_steps=t['steps'],serial_min=min(z['train_sec'] for z in sr),serial_max=max(z['train_sec'] for z in sr))
            a.update({z:level[f,k,z] for z in METRICS})
            a.update(nll=array[0][i,j,0],tail_nll=array[0][i,j,2],long_nll=array[0][i,j,3],hard_nll=array[0][i,j,4])
            assert a.keys()==arms[0].keys()
            arms.append(a)
        tt=[r for r in table(OUT/'tuning_by_seed.csv') if r['family']==f]
        charge.append(dict(method=f,stage='tune',runs=len(tt),paid=sum(float(r['paid_flops'])/UNIT for r in tt),
             train_worker_sec=sum(float(r['train_sec']) for r in tt),eval_worker_sec=sum(float(r['evaluation_sec']) for r in tt)))
        for stage in ('confirm','time'):
            rr=[r for r in runs if r['method']==f and r['cap']==caps[-1] and r['stage']==stage]
            charge.append(dict(method=f,stage=stage,runs=len(rr),paid=sum(r['paid'] for r in rr),
               train_worker_sec=sum(r['train_sec'] for r in rr),eval_worker_sec=sum(r['eval_sec_cumulative'] for r in rr)))
    for e in charge:e['main_tflops']=float(e['paid'])*UNIT/1.e12
    for r in arms:
        for key in METRICS:assert r[key]==level[r['method'],r['cap'],key]
    thresholds,net=grids(names,full,risk,arms,main,pool,('marginal',))
    _,net_all=grids(names,full,risk,arms,main,names,('marginal',))
    crit.update(main=main,references=full,pool=pool,aliases=o['aliases'],seed=cross.seed,n=len(seeds),test=d.N,
             long=int(long.sum()),hard=int(hard.sum()),all_tokens=int(d.story_lengths.sum()),
             original_lock=hash_of(SEQ/'locked.json'),locked=hash_of(OUT/'locked.json'),
             original_report=hash_of(path/'bootstrap.npz'))
    for row in risk:
        if row['band']=='primary':print(row,flush=True)
    for container in (arms,runs,charge):
        assert all(r.keys()==container[0].keys() for r in container)
    dest.mkdir(exist_ok=False)
    for name,rows in [('runs',runs),('summary',arms),('charge',charge),('control',control),('risk',risk),
               ('metrics',metrics),('absolute',values),('sign',exact),('thresholds',thresholds),('net',net),('net_all',net_all)]:
        write_table(dest/f'{name}.csv',rows)
    write_json(dest/'inference.json',crit)
    save_cross(dest,cross,array,names=names,caps=caps,seeds=seeds)
if __name__=='__main__':summarize()
