"""Preregistered comparisons. Costs and quality are measured on the same ordered seeds."""
from archive import *
from design import *
import math,io,csv
import numpy as np
from functools import lru_cache
from audit import verify
COSTS=('budget','flops','tokens','train_total')
FGRID=('F50','F75','F90','F95','F100','F105','F110','F125')
COLUMNS=('ce','long_ce','tail_ce','negative_log_accuracy','query_ce')
def write_csv(out,name,rows):
    s=io.StringIO(newline='')
    fields=dict.fromkeys(k for row in rows for k in row)
    w=csv.DictWriter(s,list(fields),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    atom(out/name,s.getvalue().encode('utf-8-sig'))
def ttail(t,df):
    # Two-sided Student probability via the integral of cos(theta)^(df-1).
    x=math.atan(abs(t)/math.sqrt(df))
    def integ(t):
        a,b=t,math.sin(t)
        for j in range(2,df):a,b=b,(math.sin(t)*math.cos(t)**(j-1)+(j-1)*a)/j
        return a if df==1 else b
    return max(0.,1-integ(x)/integ(math.pi/2))
@lru_cache(None)
def critical(n):
    a=.04/(2*6*11*10*9)
    lo,hi=0.,150.
    for _ in range(58):
        z=(lo+hi)/2
        if ttail(z,n-1)>a:lo=z
        else:hi=z
    return hi
def band(x):
    x=np.asarray(x,float)
    mean=x.mean(0)
    r=critical(len(x))*x.std(0,ddof=1)/np.sqrt(len(x))
    return np.stack([mean-r,mean,mean+r])
def contrast(x):
    x=np.array(x)
    m=x.mean()
    se=x.std(ddof=1)/np.sqrt(len(x))
    return dict(effect=m,se=se,n=len(x),p=ttail(m/se,len(x)-1) if se>0 else float(m==0))
def holm(tests):
    top=0.
    for j,row in enumerate(sorted(tests,key=lambda x:x['p'])):
        top=max(top,min(1.,(32-j)*row['p']))
        row.update(holm=top,reject=bool(top<=.01))
def rawpoint(job):
    p=path(job);r=meta(p)
    by={}
    with np.load(p,allow_pickle=False) as z:
        for tag,m in r['marks'].items():
            y=z['rows_'+str(m['steps'])].astype(float)
            a=dict(**m,train_peak=r['train_peak'],peak=r['peak'],reserved=r['reserved'],
                  setup=r['setup'],evaluation=r['eval_seconds'],data=r['data'],experiment=r['experiment_seconds'])
            if tag.startswith('F'):a['budget']=m['cap']
            extra=6 if job[1]=='keys' else 4
            if extra==6:a.update(query_ce=y[:,:,4].mean(),query_acc=y[:,:,5].mean())
            if tag=='F100':
                a.update(dropped_tail_ce=y[:,:,extra].mean(),dropped_tail_accuracy=y[:,:,extra+1].mean())
                if extra==6:a.update(dropped_query_ce=y[:,:,8].mean(),dropped_query_acc=y[:,:,9].mean())
                tr=r['trace'][:m['steps']]
                g,h,i=np.array([d for t in tr for d in t[-1]]).T
                a.update(p_full=np.mean(G[g]==h),p_long=np.mean(g==1),mean_paid=np.mean(h)*(job[2]//8),
                  mean_true=np.mean(G[g])*(job[2]//8),long_complete=np.mean((g==1)&(h==8)),
                  refreshes=sum(q['n']<=r['rule']['n'] for q in r['history']))
            a.pop('unit')
            assert a['accuracy']>0
            a['negative_log_accuracy']=-np.log(a['accuracy'])
            a['tokens_sec']=a['tokens']/a['train_total']
            a['charged_fraction']=1.-a['under']/a['cap']
            a['extra_share']=(a['calibration']+a['proxy_seconds']+a['sampling'])/a['train_total']
            by[tag]=a
    return by
def make_points(domain,L):
    d=parse(OUT/'design'/f'{L}.json');s=parse(OUT/'selection'/f'{L}.json')
    ref=s['reference'][domain]
    data={};seedrows=[];out=[]
    for a in ARMS:
        c=s['pick'][domain][a]
        raw=[rawpoint(('test',domain,L,a,c,k)) for k in d['test']]
        for tag in raw[0]:
            for seed,r in zip(d['test'],raw):
                seedrows.append(dict(domain=domain,L=L,arm=a,cell=c,seed=seed,tag=tag,**r[tag]))
            data[a,tag]={k:np.array([z[tag][k] for z in raw]) for k in raw[0][tag]}
    bench=data[ref,'F100']
    for (a,tag),m in data.items():
        r=dict(domain=domain,L=L,arm=a,cell=s['pick'][domain][a],tag=tag,reference=ref,n=d['n'],K=d['K'])
        for k,x in m.items():r[k]=x.mean()
        for k in ['ce','long_ce','tail_ce','query_ce','dropped_query_ce','dropped_tail_ce']:
            if k in r:r[k.replace('ce','ppl')]=np.exp(r[k])
        if 'dropped_tail_ce' in r:r['tail_ablation_delta']=r['dropped_tail_ce']-r['tail_ce']
        if 'dropped_query_ce' in r:r['query_ablation_delta']=r['dropped_query_ce']-r['query_ce']
        delta=[]
        for k in COLUMNS:
            if k not in m:continue
            u=band(m[k]-bench[k])
            z=-np.expm1(-u) if k=='negative_log_accuracy' else np.expm1(u)
            for suffix,val in zip(('_lo','','_hi'),z):r['loss_'+k+suffix]=val
            delta.append(z)
        for suffix,v in zip(('_lo','','_hi'),np.max(delta,0)):r['D'+suffix]=v
        r['limiting']=COLUMNS[int(np.argmax(np.array(delta)[:,1]))]
        for cost in COSTS:
            if cost not in m:continue
            z=band(m[cost])
            r[cost+'_lo']=max(0.,z[0]);r[cost+'_hi']=z[2]
        out.append(r)
    return out,seedrows,data,ref
def boundary(rows,domain,L):
    grid=[r for r in rows if r['tag'] in FGRID]
    for cost in COSTS:
        for margin in MARGINS:
            v=dict(domain=domain,L=L,cost=cost,margin=margin,reference=grid[0]['reference'])
            for joint,name in [(False,'baseline'),(True,'joint')]:
                pool=[r for r in grid if (r['arm']=='joint')==joint]
                for end in ('_lo','','_hi'):
                    ok=[r for r in pool if r['D'+end]<=margin]
                    hit=min(ok,key=lambda r:r[cost+end]) if ok else None
                    v[name+end]=hit[cost+end] if hit else None
                    if not end:
                        v[name+'_arm']=hit['arm'] if hit else None
                        v[name+'_tag']=hit['tag'] if hit else None
                        v[name+'_D']=hit['D'] if hit else None
            def at(a,b):return None if a is None or not b else 1.-a/b
            v.update(S_lo=at(v['joint_hi'],v['baseline_lo']),S=at(v['joint'],v['baseline']),
                     S_hi=at(v['joint_lo'],v['baseline_hi']))
            v['status']=('certified_saving' if v['S_lo'] is not None and v['S_lo']>0 else
               'certified_loss' if v['S_hi'] is not None and v['S_hi']<0 else
               'no_joint_point' if v['S'] is None else 'inconclusive')
            yield v
def front(rows):
    for cost in ['flops','train_total']:
        for metric in ['ppl','D']:
            best=float('inf')
            for r in sorted((x for x in rows if x['tag'] in FGRID),key=lambda r:(r[cost],r[metric])):
                if r[metric]<best:
                    best=r[metric]
                    yield dict(domain=r['domain'],L=r['L'],cost_type=cost,metric=metric,
                          arm=r['arm'],tag=r['tag'],cost=r[cost],quality=r[metric])
def gradients(domain,L):
    seeds=parse(OUT/'design'/f'{L}.json')['test'][:2]
    for seed in seeds:
        r=meta(path(('grad',domain,L,seed)))
        for kind in ['exact','proxy']:
            x=r[kind]
            for arm,m in x['methods'].items():
                y={k:v for k,v in m.items() if k not in ('residual','normalized_residual')}
                yield dict(domain=domain,L=L,seed=seed,kind=kind,arm=arm,**y,
                    R_short_half=m['normalized_residual'][0][1],R_long_half=m['normalized_residual'][1][3],
                    ls_long_half=x['normalized_min_residual'][1][3],long_half_price=x['half_price'][1],
                    long_second=x['S'][1],short_second=x['S'][0],mean_norm2=x['mean_norm2'],
                    long_w=x['joint_w'][1],long_q=x['joint_q'][1][-1])
def interaction(e):
    result=[]
    for dom in DOMAINS:
        for other in ['fixed','thin','length','dev_reference']:
            paired=np.array([e[dom,L,other] for L in LENGTHS[:4]])
            slope=np.array([-1.5,-.5,.5,1.5])@paired/5.
            for name,x in zip(['slope','512-1024','1024-2048','2048-4096'],[slope,*np.diff(paired,axis=0)]):
                result.append(dict(domain=dom,other=other,contrast=name,**contrast(x)))
    assert len(result)==32
    holm(result)
    return result
def run(lengths,out,final=True):
    audit=verify(lengths,final)
    atom(out/'checks.json',audit)
    pts=[];seeds=[];edges=[];net=[];grads=[];e={}
    for L in lengths:
        for dom in DOMAINS:
            p,z,a,ref=make_points(dom,L)
            pts+=p;seeds+=z;edges.extend(front(p));net.extend(boundary(p,dom,L))
            grads.extend(gradients(dom,L))
            for other in ['fixed','thin','length','dev_reference']:
                e[dom,L,other]=a['joint','F100']['ce']-a[ref if other=='dev_reference' else other,'F100']['ce']
    tests=interaction(e) if all(L in lengths for L in LENGTHS[:4]) else []
    for name,tab in [('points',pts),('seeds',seeds),('savings',net),('pareto',edges),
                     ('gradient_checks',grads),('interaction',tests)]:
        if tab:write_csv(out,name+'.csv',tab)
    return audit,pts,net,edges,grads,tests
