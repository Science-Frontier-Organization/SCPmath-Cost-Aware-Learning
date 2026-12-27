"""Paired comparisons on saved held-out scores and train-only timing (NumPy only)."""
from pathlib import Path
import csv
import json
import numpy as np

R=Path(__file__).resolve().parent/'results'
D=R/'runs'
SEEDS=range(301,307)
MODES=('full','quota','thin','short','uncorrected')
NAMES=['kl','ce','acc','tail_ce','tail_kl']
NREP=5000
rng=np.random.default_rng(90177)
sw=rng.multinomial(6,np.ones(6)/6,size=NREP)/6
tw=rng.multinomial(512,np.ones(512)/512,size=NREP)/512


def write(name, rows):
    with (R/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def traj(mode,seed):
    with (D/f'{mode}_{seed}.csv').open() as f:
        return {int(r['step']):{k:float(v) for k,v in r.items() if k!='mode'} for r in csv.DictReader(f)}


def metrics(mode,step):
    vals=np.stack([np.load(D/f'{mode}_{i}_step{step}.npy') for i in SEEDS]).astype(float)
    assert vals.shape==(6,512,len(NAMES)) and np.isfinite(vals).all()
    return vals


def compare(mode,step,ref,refstep,curve):
    m=metrics(mode,step)
    dif=m-metrics(ref,refstep)
    v=curve[mode,step]
    c=curve[ref,refstep]
    row=dict(mode=mode,step=step,reference=ref,reference_step=refstep)
    for cost in ('generated','positions','flop_proxy','train_sec','process_sec'):
        row[cost]=v[cost]
        row[cost+'_saved']=1-v[cost]/c[cost]
    times=np.array([traj(mode,i)[step]['train_sec'] for i in SEEDS])
    ref_times=np.array([traj(ref,i)[refstep]['train_sec'] for i in SEEDS])
    intervals=1-(sw@times)/(sw@ref_times)
    row['time_saved_low'],row['time_saved_high']=np.quantile(intervals,[.025,.975])
    row['dev_ce']=v['ce']
    for j,name in enumerate(NAMES):
        d=dif[:,:,j]
        ba=np.sum((tw@d.T)*sw,axis=1)
        row[name]=m[:,:,j].mean()
        row[name+'_delta']=d.mean()
        row[name+'_low'],row[name+'_high']=np.quantile(ba,[.025,.975])
    row['mean_ok']=bool(row['ce_delta']<=.01 and row['tail_ce_delta']<=.01 and row['acc_delta']>=-.005)
    row['interval_ok']=bool(row['ce_high']<=.01 and row['tail_ce_high']<=.01 and row['acc_low']>=-.005)
    row['strict_mean_ok']=bool(row['ce_delta']<=0 and row['tail_ce_delta']<=0 and row['acc_delta']>=0)
    return row


def main():
    curves={}
    per_seed=[]
    all_steps=[]
    for mode in MODES:
        ds=[traj(mode,i) for i in SEEDS]
        for step in sorted(ds[0]):
            assert all(d[step]['positions']==step*(1728 if mode=='full' else 1152) for d in ds)
            row={k:np.mean([d[step][k] for d in ds]) for k in ds[0][step] if k not in ('seed','step')}
            curves[mode,step]=row
            all_steps.append(dict(mode=mode,step=step,**row))
    write('dev_curves.csv',all_steps)
    match=json.loads((R/'selected.json').read_text())
    print('Development selection:',match)
    rows=[]
    for mode in MODES:
        for step in sorted({96,144 if mode!='full' else 96,match[mode] or 96}):
            rows.append(compare(mode,step,'full',96,curves))
            for i,scores in zip(SEEDS,metrics(mode,step).mean(1)):
                stats=traj(mode,i)[step]
                per_seed.append(dict(mode=mode,step=step,seed=i,seconds=stats['train_sec'],
                                     cpu_seconds=stats['process_sec'],**dict(zip(NAMES,scores))))
    write('comparison.csv',rows)
    write('test_by_seed.csv',per_seed)
    controls=[compare('quota',k,m,k,curves) for k in (96,144) for m in ('thin','short','uncorrected')]
    write('controls.csv',controls)
    for r in rows+controls:
        print('%s,%s vs %s cost %.3f time %.3f ce %.4f gap %.4f [%.4f %.4f] late %.4f [%.4f %.4f] acc %.4f [%.4f %.4f] %s/%s'%(
            r['mode'],r['step'],r['reference'],r['flop_proxy_saved'],r['train_sec_saved'],r['ce'],
            r['ce_delta'],r['ce_low'],r['ce_high'], r['tail_ce_delta'],r['tail_ce_low'],r['tail_ce_high'],
            r['acc_delta'],r['acc_low'],r['acc_high'],r['mean_ok'],r['interval_ok']))


if __name__=='__main__':
    main()
