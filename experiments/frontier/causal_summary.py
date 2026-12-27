"""Paired seed and story inference for the predeclared 512-position experiment."""
import numpy as np
from utils import write_table,read_json,write_json,table,ROOT,hash_of
from chain import UNIT
from causal_audit import P,SEQ,Segments,masks,locked
from stats_pair import Cross,inference,contrasts_for,grids,save_cross,METRICS
from lm_summary import avg

def details(z,d,fam,stage,seed,cell):
    u,e,m=z['updates'],z['episodes'],z['marks']
    results=[]
    for val in m:
        cap,bill,n,k=map(int,val[:4])
        B=bill/UNIT
        ep=e[:n];st=u[:k]
        ids=ep[:,0].astype(int)
        positions=ep[:,3]
        count=int(positions.sum())
        owners=d.owner[ids]
        long=d.story_lengths[owners]>=512
        tagged=ep[:,1]==ep[:,2]
        sec=val[5]
        fees=np.array([val[7],st[:,9].sum(),st[:,10].sum()])
        dense=bill+3*3*2*64*np.sum(positions*(positions-1.))
        weights=ep[:,7:][np.arange(8)<ep[:,2,None]]
        tail_positions=d.story_lengths[owners]*2//3
        reach=np.sum(np.maximum(0.,d.offset[ids]+positions-np.maximum(tail_positions,d.offset[ids])))
        results.append(dict(method=fam,stage=stage,cell=cell,seed=seed,cap=cap,paid=B,unused=cap-B,
              paid_flops=bill,episodes=n,unique_stories=len(np.unique(owners)),unique_segments=len(np.unique(ids)),
              steps=k,tokens=count,pad_ratio=0.,mean_batch=n/k,length_batches=int(st[:,6].sum()),
              full_segment_fraction=tagged.mean(),uncut_token_cost=d.L[ids].sum(),
              long_complete=tagged[long].mean() if long.any() else 0.,
              long_token_fraction=positions[long].sum()/count,tail_token_fraction=reach/count,
              negative_weights=(weights<0).mean(),max_abs_weight=abs(weights).max(),
              min_inclusion=(ep[:,5]*ep[:,6]).min(),train_sec=sec,process_sec=val[6],
              eval_sec_cumulative=m[m[:,0]<=cap,8].sum(),setup_sec=fees[0],plan_sec=fees[1],proxy_sec=fees[2],
              other_sec=sec-fees.sum(),setup_plan_proxy_share=fees.sum()/sec,blocks_sec=B/sec,token_sec=count/sec,
              episodes_sec=n/sec,steps_sec=k/sec,main_gflops=bill*1.e-9,dense_gflops=dense*1.e-9,
              adam_cells=k*169152,proxy_dense_values=int(st[:,12].sum())*512,objective_step_mean=st[:,8].mean()))
    return results

def summarize():
    lock=locked()
    dest=SEQ/'report'
    if dest.exists():raise FileExistsError(dest)
    names=tuple(lock['choices'])
    def origin(f):return lock['aliases'].get(f,f)
    caps,main=P.GRID,P.MAIN
    seeds,serial=P.SEED_TEST,P.SEED_TIME
    tr=Segments('train')
    d,long,hard=masks('test2')
    cross=Cross(len(seeds),long,hard,nboot=6000,seed=6518560)
    refs=tuple(dict.fromkeys(map(origin,(lock['strong'],lock['complete'],'uniform','full','thin'))))
    pool=tuple(dict.fromkeys(map(origin,P.PRACTICAL+P.EXTRAS)))
    shape=(len(names),len(caps))
    array=(np.empty((*shape,5)),np.empty((*shape,len(seeds),5)),np.empty((*shape,cross.nboot,5)))
    runs=[]
    for i,fam in enumerate(names):
        c=lock['choices'][fam]
        v=[]
        for stage,ids in [('confirm',seeds),('time',serial)]:
            files={a['file']:a['sha256'] for a in table(ROOT/'audit'/f'causal_{stage}.csv')}
            for seed in ids:
                p=SEQ/stage/f'{fam}-{c:02d}-{seed}.npz'
                assert hash_of(p)==files[p.name]
                with np.load(p) as z:
                    runs.extend(details(z,tr,fam,stage,seed,c))
                    if stage=='confirm':v.append(z['scores'])
        obs=np.stack(v)
        for j,cap in enumerate(caps):
            for x,a in zip(array,cross.estimate(obs[:,j])):x[i,j]=a
        print('paired',fam,flush=True)
    pairs=contrasts_for(names,caps,refs,main)
    critical,risk,metrics,values,exact=inference(names,caps,array,main,(lock['primary'],lock['strong']),pairs)
    level={(r['method'],r['cap'],r['metric']):r['mean'] for r in values}
    arms=[]
    for i,f in enumerate(names):
        for j,k in enumerate(caps):
            allruns=[r for r in runs if r['method']==f and r['cap']==k]
            a=avg([r for r in allruns if r['stage']=='confirm'])
            serials=[r for r in allruns if r['stage']=='time']
            sm=avg(serials)
            a.update(serial_sec=sm['train_sec'],serial_token_sec=sm['token_sec'],
                     serial_episodes_sec=sm['episodes_sec'],serial_paid=sm['paid'],serial_blocks_sec=sm['blocks_sec'],
                     serial_setup_sec=sm['setup_sec'],serial_plan_sec=sm['plan_sec'],serial_proxy_sec=sm['proxy_sec'],
                     serial_overhead_share=sm['setup_plan_proxy_share'],serial_steps=sm['steps'],
                     serial_min=min(r['train_sec'] for r in serials),serial_max=max(r['train_sec'] for r in serials))
            a.update({z:level[f,k,z] for z in METRICS})
            a.update(nll=array[0][i,j,0],tail_nll=array[0][i,j,2],
                     long_nll=array[0][i,j,3],hard_nll=array[0][i,j,4])
            arms.append(a)
    byrole=[]
    for role in P.FAMILIES+P.EXTRAS:
        byrole.extend(dict(role=role,**a) for a in arms if a['method']==origin(role))
    thresholds,net=grids(names,refs,risk,arms,main,pool,P.PROPOSALS)
    tune=table(SEQ/'tuning_by_seed.csv')
    charge=[]
    for f in P.FAMILIES:
        tt=[r for r in tune if r['family']==f]
        charge.append(dict(method=f,stage='tune',runs=len(tt),paid=sum(float(r['paid_flops'])/UNIT for r in tt),
                       train_worker_sec=sum(float(r['train_sec']) for r in tt),
                       eval_worker_sec=sum(float(r['evaluation_sec']) for r in tt)))
    for f in names:
        for stage in ('confirm','time'):
            rr=[r for r in runs if r['method']==f and r['stage']==stage and r['cap']==caps[-1]]
            charge.append(dict(method=f,stage=stage,runs=len(rr),paid=sum(r['paid'] for r in rr),
                        train_worker_sec=sum(r['train_sec'] for r in rr),eval_worker_sec=sum(r['eval_sec_cumulative'] for r in rr)))
    for r in charge:r['main_tflops']=r['paid']*UNIT/1.e12
    print('critical',critical)
    print([r for r in risk if r['band']=='primary'])
    for r in risk:
        if r['reference']==lock['strong'] and r['cap']==r['target']==main and r['band']=='simultaneous':
            print(r['method'],np.round([100*r[x] for x in ('D','lo','hi')],3),r['limiting'])
    testinit=np.load(SEQ/'initial_test2.npy')
    critical.update(main=main,references=refs,pool=pool,aliases=lock['aliases'],locked=hash_of(SEQ/'locked.json'),
             seed=cross.seed,n=len(seeds),test=d.N,long=long.sum(),hard=hard.sum(),
             all_tokens=np.sum(d.story_lengths),initial_ppl=np.exp(testinit[:,0].astype(float).mean()),
             initial_accuracy=testinit[:,1].astype(float).mean())
    dest.mkdir(exist_ok=False)
    for name,v in [('runs',runs),('summary',arms),('by_role',byrole),('charge',charge),('risk',risk),
                   ('metrics',metrics),('absolute',values),('sign',exact),('thresholds',thresholds),('net',net)]:
        write_table(dest/f'{name}.csv',v)
    write_json(dest/'inference.json',critical)
    save_cross(dest,cross,array,names=names,caps=caps,seeds=seeds)
if __name__=='__main__':summarize()
