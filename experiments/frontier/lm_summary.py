"""Primary TinyStories analysis for the locked policies, all arms, caps and paired risk margins."""
import numpy as np
from pathlib import Path
import policy as P
from utils import write_table,table,write_json,hash_of,ROOT,OUT
from corpus import Stories,W
from lm_audit import R,BLOCK,chosen,masks
from stats_pair import Cross,inference,contrasts_for,grids,save_cross,METRICS

def details(z,d,fam,stage,seed,cell):
    u,e,blocks,m=z['updates'],z['episodes'],z['blocks'],z['marks']
    rowid=blocks[:,0].astype(int)
    ix=e[:,0].astype(int)
    results=[]
    for val in m:
        cap,B,n,k=map(int,val[:4])
        w=blocks[:B,1]
        rows=rowid[:B]
        size=e[:n,1]
        real=e[:n,2]
        count=d.valid[rows].sum()
        sec=val[5]
        steps=u[:k]
        # A nominal FMA=2. Include logits, ideal causal attention triangle, fwd + bwd.
        # Dense-square alternative for attention masking.
        overhead=np.array([val[7],steps[:,7].sum(),steps[:,8].sum()])
        # Fraction of words in the observed inner records, regardless of weights.
        long=d.lengths[ix[:n]]>=512
        cost_long=d.lengths[d.owner[rows]]>=512
        expected=n*0.
        total=int(size.sum())
        out=dict(method=fam,stage=stage,cell=cell,seed=seed,cap=cap,paid=B,unused=cap-B,episodes=n,
                 unique_stories=len(np.unique(ix[:n])),unique_blocks=len(np.unique(rows)),
                 steps=k,tokens=int(count),pad_ratio=1-count/(B*W),mean_batch=n/k,
                 full_story_fraction=(real==size).mean(),full_blocks_of_drawn=total,
                 tail_reach=(real[long]==size[long]).mean() if long.any() else 0.,
                 long_block_fraction=cost_long.mean(),negative_weights=(w<0).mean(),
                 max_abs_weight=np.max(abs(w)),train_sec=sec,process_sec=val[6],eval_sec_cumulative=m[m[:,0]<=cap,8].sum(),
                 setup_sec=overhead[0],plan_sec=overhead[1],proxy_sec=overhead[2],
                 other_sec=sec-overhead.sum(),setup_plan_proxy_share=overhead.sum()/sec,
                 blocks_sec=B/sec,token_sec=count/sec,episodes_sec=n/sec,steps_sec=k/sec,
                 main_gflops=B*BLOCK/1.e9,dense_gflops=B*(BLOCK+3*3*2*64*W*(W-1))/1.e9,
                 adam_cells=k*169152,proxy_dense_values=B*W*512*int(fam in P.ADAPTIVE),
                 objective_step_mean=steps[:,5].mean())
        results.append(out)
    return results
def avg(inputs,fields=('cap','method')):
    base={k:inputs[0][k] for k in fields}
    for k in inputs[0]:
        if k in fields or k in ('stage','seed'):continue
        base[k]=np.mean([x[k] for x in inputs])
    return base

def summarize():
    lock=chosen()
    dest=R/'report'
    if dest.exists():raise FileExistsError(dest)
    names=P.FAMILIES
    caps=P.MILESTONES
    main=P.SELECT
    seeds=P.CONFIRM_SEEDS
    serial=tuple(range(1301,1305))
    tr=Stories('train')
    d,long,hard=masks('test')
    cross=Cross(len(seeds),long,hard,nboot=6000,seed=8099391)
    refs=tuple(dict.fromkeys((lock['strong'],'full','thin')))
    shape=(len(names),len(caps))
    array=(np.empty((*shape,5)),np.empty((*shape,len(seeds),5)),np.empty((*shape,cross.nboot,5)))
    runs=[]
    for i,fam in enumerate(names):
        c=lock['choices'][fam]
        v=[]
        for stage,ids in [('confirm',seeds),('time',serial)]:
            files={a['file']:a['sha256'] for a in table(ROOT/'audit'/f'lm_{stage}.csv')}
            for seed in ids:
                p=R/stage/f'{fam}-{c:02d}-{seed}.npz'
                assert hash_of(p)==files[p.name]
                with np.load(p) as z:
                    runs.extend(details(z,tr,fam,stage,seed,c))
                    if stage=='confirm':v.append(z['scores'])
        obs=np.stack(v)
        for j,cap in enumerate(caps):
            for x,a in zip(array,cross.estimate(obs[:,j])):x[i,j]=a
        print('cross',fam,flush=True)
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
            a.update({k1:level[f,k,k1] for k1 in METRICS})
            a.update(nll=array[0][i,j,0],tail_nll=array[0][i,j,2],
                     long_nll=array[0][i,j,3],hard_nll=array[0][i,j,4])
            arms.append(a)
    thresholds,net=grids(names,refs,risk,arms,main,P.SIMPLE+('rr','lazy'),P.CANDIDATES)
    tune=table('lm/tuning_by_seed.csv')
    charge=[]
    for f in names:
        tt=[r for r in tune if r['family']==f]
        charge.append(dict(method=f,stage='tune',runs=len(tt),paid=sum(int(float(r['end_blocks'])) for r in tt),
                       train_worker_sec=sum(float(r['end_sec']) for r in tt),eval_worker_sec=sum(float(r['eval_sec_all']) for r in tt)))
        for stage in ('confirm','time'):
            rr=[r for r in runs if r['method']==f and r['stage']==stage and r['cap']==caps[-1]]
            charge.append(dict(method=f,stage=stage,runs=len(rr),paid=sum(r['paid'] for r in rr),
                        train_worker_sec=sum(r['train_sec'] for r in rr),eval_worker_sec=sum(r['eval_sec_cumulative'] for r in rr)))
    for r in charge:r['main_tflops']=r['paid']*BLOCK/1.e12
    print('critical',critical)
    print([r for r in risk if r['band']=='primary'])
    for g in refs:
        print(g,'at',main)
        for r in risk:
            if r['reference']==g and r['cap']==r['target']==main and r['band']=='simultaneous':
                print(r['method'],np.round([100*r[x] for x in ('D','lo','hi')],3),r['limiting'])
    testinit=np.load(R/'initial_test.npy')
    critical.update(main=main,references=refs,locked=hash_of(R/'locked.json'),
             seed=cross.seed,n=len(seeds),test=d.N,long=long.sum(),hard=hard.sum(),
             all_tokens=np.sum(d.lengths),initial_ppl=np.exp(testinit[:,0].astype(float).mean()),
             initial_accuracy=testinit[:,1].astype(float).mean())
    dest.mkdir(exist_ok=False)
    for name,v in [('runs',runs),('summary',arms),('charge',charge),('risk',risk),('metrics',metrics),
                   ('absolute',values),('sign',exact),('thresholds',thresholds),('net',net)]:
        write_table(dest/f'{name}.csv',v)
    write_json(dest/'inference.json',critical)
    save_cross(dest,cross,array,names=names,caps=caps,seeds=seeds)
if __name__=='__main__':summarize()
