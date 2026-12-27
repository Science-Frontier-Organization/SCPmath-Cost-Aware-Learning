"""Point estimates from the fully locked confirmations, never used for selection or inference."""
from pathlib import Path
import sys,statistics,csv,collections,math
from follow import B,R,P,ledger
from common import require,read,check_one,digest,atomic,stamp,now
def summarize():
    import numpy as np
    commit=read(R/'confirm.done')
    if commit.get('count')!=408 or commit['source']!=digest(R/'confirm_jobs.json'):raise ValueError('not complete')
    z=R/'new/frontier/results/causal'
    lock=read(z/'locked.json')
    require(lock['primary']=='joint' and lock['strong']=='fixed' and lock['aliases']=={'thin':'uniform'},'expected lock')
    grid=(1024,2048,3072,3584,3840,3904,3968,4000,4032,4064,4096,4224,4352,4608,5120)
    scores=collections.defaultdict(dict)
    for q in ledger():
        k=q['path']
        raw=R/'new/frontier'/k;rec=read(R/'fits'/q['kind']/'confirm'/(raw.stem+'.json'))
        require(rec['row']==q and rec['gate']==digest(R/'check1/parity.json'),'gate')
        check_one(raw,[rec['size'],rec['sha']])
        with np.load(raw,allow_pickle=False) as f:
            marks=f['marks'];labels=f['mark_cols'].tolist()
            require(tuple(marks[:,0])==grid and np.isfinite(marks).all() and labels[-5:]==['ce','acc','tail_ce','long_ce','hard_ce'],k)
            require(q['seed'] not in scores[q['family']],'duplicate seed')
            scores[q['family']][q['seed']]=marks
    require(len(scores)==17 and all(set(v)==set(range(1901,1925)) for v in scores.values()),'unbalanced')
    mean={k:np.stack([u[s] for s in sorted(u)]).mean(0) for k,u in scores.items()}
    def levels(y):
        v=np.exp(y);v[1]=y[1]
        return v
    def risk(A,B):
        v=np.expm1(A-B);v[1]=1-A[1]/B[1]
        return v
    out=P/('points-'+stamp());out.mkdir(parents=True)
    main=grid.index(4096)
    metrics=['ppl','accuracy','tail_ppl','long_ppl','hard_ppl']
    rows=[];pairs=[]
    for name,arm in mean.items():
        for i,cap in enumerate(grid):
            y=arm[i,-5:]
            rows.append(dict(method=name,cap=cap,paired_seeds=24,billed_flops=arm[i,1],updates=arm[i,3],**dict(zip(metrics,levels(y)))))
            for ref in ['fixed','uniform','length','effects_full','marginal_full']:
                loss=risk(y,mean[ref][main,-5:])
                pairs.append(dict(method=name,cap=cap,reference=ref,target=4096,max_risk=max(loss),limiting=metrics[int(np.argmax(loss))],**dict(zip(metrics,loss))))
    for k,t in [('points',rows),('paired_risk',pairs)]:
        with (out/(k+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            dst=csv.DictWriter(f,fieldnames=list(t[0]));dst.writeheader();dst.writerows(t)
    atomic(out/'scope.json',dict(utc=now(),confirmation=digest(R/'confirm.done'),lock=digest(z/'locked.json'),point_only=True,
        note='Descriptive reconstruction from saved checkpoint means. No change to frozen experiments. Simultaneous bands and final costs come from the full reports.'))
    print(out)
    for a,b in [('joint','fixed'),('joint','uniform'),('joint','length'),('residual','fixed'),('ipw','fixed'),('effects','effects_full'),('marginal','marginal_full')]:
        d=next(r for r in pairs if (r['method'],r['reference'],r['cap'])==(a,b,4096))
        print(a,b,d['limiting'],'max %',round(100*d['max_risk'],4),'metrics %',[round(100*d[m],3) for m in metrics])
    return out
if __name__=='__main__':summarize()
