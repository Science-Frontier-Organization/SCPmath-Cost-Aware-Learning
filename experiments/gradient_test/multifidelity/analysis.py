"""Frozen development selection, paired quality checks, and cost tables. NumPy only."""
import argparse
from pathlib import Path
from functools import lru_cache
import json
import csv
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
RAW=OUT/'runs'
SEEDS=range(401,407)
ONLINE=['full','thin','correct','proxy','online_fwd']
PROMPT=ONLINE+['reuse2','reuse4','teacher1','teacher4','teacher_fwd','teacher_hard']
TEXT=['text','text_correct','text_proxy','labels']
ALL=PROMPT+TEXT
SCOPES={'online':ONLINE,'prompt':PROMPT,'text':TEXT}
LIMITS={'no_drop':0.,'within5':.05}
COLS=['kl','ce','acc','tail_ce','tail_kl']


def save(path,rows):
    with path.open('w',encoding='utf8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@lru_cache(None)
def log(name,seed):
    with (RAW/f'{name}_{seed}.csv').open(encoding='utf8') as f:
        return {int(row['step']):{k:float(v) for k,v in row.items() if k not in ('name','seed','step')}
                for row in csv.DictReader(f)}


def weights(reps,stories,seed):
    rng=np.random.default_rng(seed)
    sw=rng.multinomial(6,np.ones(6)/6,size=reps)/6
    tw=rng.multinomial(stories,np.ones(stories)/stories,size=reps)/stories
    return sw,tw


def read(name,step,split):
    z=np.stack([np.load(RAW/f'{name}_{k}_{step}_{split}.npy') for k in SEEDS]).astype(float)
    assert z.shape==(6,256 if split=='dev' else 1024,5) and np.isfinite(z).all()
    return z


def stats(x,w):
    sw,tw=w
    return np.column_stack([np.sum((tw@x[:,:,j].T)*sw,axis=1) for j in (1,3,2)])


def risk(point,ref):
    # Each quantity is bad when positive. CE is first converted to a PPL ratio.
    return np.column_stack([np.expm1(point[:,0]-ref[:,0]),np.expm1(point[:,1]-ref[:,1]),
                            1-point[:,2]/ref[:,2]])


def compare(x,b,w,br):
    point=x.mean((0,1))
    ref=b.mean((0,1))
    vals=risk(point[None,[1,3,2]],ref[None,[1,3,2]])[0]
    sim=risk(stats(x,w),br)
    worst=sim.max(1)
    upper=np.quantile(worst,.95)
    row=dict(zip(COLS,point))
    row.update(ppl=np.exp(point[1]),tail_ppl=np.exp(point[3]),acc_diff_pp=(point[2]-ref[2])*100)
    for j,k in enumerate(('ppl_rise','tail_rise','acc_loss')):
        row[k]=vals[j]
        row[k+'_u95']=np.quantile(sim[:,j],.95)
    row.update(worst=vals.max(),u95=upper,zero_means=vals.max()<=0,zero_pass=upper<=0,
               five_means=vals.max()<=.05,five_pass=upper<=.05)
    return row


def cost(name,k,w):
    baseline=[log('full',j)[96] for j in SEEDS]
    rows=[log(name,j)[k] for j in SEEDS]
    d={}
    for key in ('flop_proxy','train_sec','cpu_sec','student_ops','teacher_ops','generated','new_samples','full_rows','setup_ops','setup_sec'):
        a=np.array([r[key] for r in rows])
        b=np.array([r[key] for r in baseline])
        d[key]=a.mean()
        if key.startswith('setup'):
            continue
        d[key+'_saved']=1-a.mean()/b.mean()
        if key=='train_sec':
            sw=w[0]
            lo,hi=np.quantile(1-(sw@a)/(sw@b),[.025,.975])
            d.update(sec_save_lo=lo,sec_save_hi=hi)
    return d


def freeze():
    w=weights(2000,256,73771)
    ref=read('full',96,'dev')
    br=stats(ref,w)
    rows=[]
    first={}
    evaluate={}
    for method in ALL:
        steps=sorted(log(method,401))
        assert all(sorted(log(method,seed))==steps for seed in SEEDS)
        first[method]={key:None for key in LIMITS}
        for k in steps:
            x=read(method,k,'dev')
            for j,seed in enumerate(SEEDS):
                assert abs(x[j,:,1].mean()-log(method,seed)[k]['dev_ce'])<3e-6
            row=dict(method=method,step=k,**compare(x,ref,w,br),**cost(method,k,w))
            rows.append(row)
            for label,lim in LIMITS.items():
                if row['u95']<=lim and first[method][label] is None:
                    first[method][label]=k
        evaluate[method]=sorted({96,steps[-1]}|{k for k in first[method].values() if k})
    winners={}
    for scope,names in SCOPES.items():
        winners[scope]={}
        for label in LIMITS:
            pool=[r for r in rows if r['method'] in names and r['step']==first[r['method']][label]]
            win=min(pool,key=lambda r:r['flop_proxy']) if pool else None
            winners[scope][label]=[win['method'],win['step']] if win else None
    report=dict(first=first,winners=winners,evaluate=evaluate)
    save(OUT/'development.csv',rows)
    (OUT/'frozen.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(report,flush=True)


def analyze():
    f=json.loads((OUT/'frozen.json').read_text())
    w=weights(5000,1024,21119)
    ref=read('full',96,'test')
    br=stats(ref,w)
    rows=[]
    detail=[]
    for method,steps in f['evaluate'].items():
        for k in steps:
            arr=read(method,k,'test')
            labels=[label for label,j in f['first'][method].items() if k==j]
            row=dict(method=method,step=k,gate='+'.join(labels),**compare(arr,ref,w,br),**cost(method,k,w))
            rows.append(row)
            for seed,x in zip(SEEDS,arr):
                detail.append(dict(method=method,seed=seed,step=k,**dict(zip(COLS,x.mean(0))),
                                   time=log(method,seed)[k]['train_sec']))
            print(method,k,row['gate'],np.round(100*np.array([row[c] for c in ('ppl_rise','tail_rise','acc_loss','u95','flop_proxy_saved','train_sec_saved')]),3))
    save(OUT/'test.csv',rows)
    save(OUT/'by_seed.csv',detail)
    winners=[]
    for scope,entries in f['winners'].items():
        for label,choice in entries.items():
            if not choice:continue
            r=next(r for r in rows if [r['method'],r['step']]==choice)
            winners.append(dict(scope=scope,limit=label,confirmed=r['u95']<=LIMITS[label],**r))
    save(OUT/'candidates.csv',winners)
    # Measure the actual effect of changing the supervision at fixed batch size and update count.
    pairs=[]
    for name,base in [('correct','thin'),('correct','proxy'),('text_correct','text'),
                      ('text_correct','text_proxy'),('teacher4','teacher1'),('reuse2','thin'),
                      ('reuse4','thin'),('labels','text'),('teacher_fwd','teacher1'),
                      ('teacher_hard','teacher_fwd'),('online_fwd','thin')]:
        a,b=read(name,96,'test'),read(base,96,'test')
        ca,cb=cost(name,96,w),cost(base,96,w)
        pairs.append(dict(method=name,ref=base,step=96,**compare(a,b,w,stats(b,w)),
                          compute_saved=1-ca['flop_proxy']/cb['flop_proxy'],
                          seconds_saved=1-ca['train_sec']/cb['train_sec']))
    save(OUT/'ablation.csv',pairs)


def previous():
    d=ROOT.parent/'results'/'runs'
    def old(method,step):
        return np.stack([np.load(d/f'{method}_{i}_step{step}.npy') for i in range(301,307)]).astype(float)
    w=weights(5000,512,90177)
    b=old('full',96)
    br=stats(b,w)
    rows=[]
    with (d.parent/'comparison.csv').open(encoding='utf8') as f:
        for e in csv.DictReader(f):
            m,k=e['mode'],int(e['step'])
            rows.append(dict(method=m,step=k,**compare(old(m,k),b,w,br),
                             flop_saved=e['flop_proxy_saved'],time_saved=e['train_sec_saved']))
    save(OUT/'old_5pct.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['freeze','analyze','previous'])
    {'freeze':freeze,'analyze':analyze,'previous':previous}[p.parse_args().phase]()
