"""Planning scenarios, not measured GPU speeds. Replace assumptions with a cloud probe via --gate."""
import argparse,csv,io,statistics,math,json
from pathlib import Path
from common import BASE,read,require,atomic
TRAIN_UNITS=1045*4096+408*5120
EVAL_ROWS=1045*512+408*15*2048
N=1453
U=3*(3*(2*64*(64*192+3*64*172)+2*64*64*65)+2*64*64*512)
# Assumed rates across all simultaneous workers on a single VM. No tensor-core extrapolation.
# RAM and device utilization must be measured before choosing actual slot count.
CONFIG=[
    ('T4','n1-standard-4 + T4',.54,'1-2',300,1100,180,750),
    ('L4','g2-standard-4',.706832276,'1-2',400,1500,300,1250),
    ('L4','g2-standard-8',.853624312,'1-4',600,2200,450,1750),
    ('RTX PRO 6000 1/8','g4-standard-6',.64688,'1-2',250,950,150,700),
    ('A100 40 GB','a2-highgpu-1g',3.673385,'1-4',650,2500,500,2200),
    ('H100 80 GB Flex-start','a3-highgpu-1g',5.73,'1-6',700,3000,550,2700)]
def scenarios(name,machine,price,slots,ul,uh,sl,sh):
    require(0<ul<=uh and 0<sl<=sh and 0<price and math.isfinite(price),'invalid positive range')
    lower=TRAIN_UNITS/uh/3600+EVAL_ROWS/sh/3600
    upper=TRAIN_UNITS/ul/3600+EVAL_ROWS/sl/3600
    fast=lower*1.10+3.0
    slow=upper*1.30+7.5
    return dict(device=name,vm=machine,usd_h=price,slots=slots,assumed_train_units_per_s_low=ul,
        assumed_train_units_per_s_high=uh,assumed_eval_stories_per_s_low=sl,assumed_eval_stories_per_s_high=sh,
        parallel_h_low=lower,parallel_h_high=upper,effective_fits_per_h_low=N/upper,effective_fits_per_h_high=N/lower,
        estimated_h_low=fast,estimated_h_high=slow,estimated_usd_low=price*fast,estimated_usd_high=price*slow)
def baseline():
    with (BASE/'local_audit/causal_existing.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==1115,'CPU history')
    mean=lambda k:statistics.fmean(float(r[k]) for r in rows)
    a=mean('units')/mean('train_s')
    b=mean('eval_rows')/mean('evaluation_s')
    history=dict(records=len(rows),tune_train_s_mean=mean('train_s'),tune_eval_s_mean=mean('evaluation_s'),
                 train_units_s=a,eval_stories_s=b,tokens_s=mean('tokens')/mean('train_s'),
                 mean_groups=mean('batches'),mean_steps=mean('steps'))
    work=dict(train_units=TRAIN_UNITS,unit_matrix_flops=U,train_main_flops_cap=U*TRAIN_UNITS,
              eval_story_passes=EVAL_ROWS,eval_batches_of_512=EVAL_ROWS/512,
              cpu_worker_equivalent_train_h=TRAIN_UNITS/a/3600,cpu_worker_equivalent_eval_h=EVAL_ROWS/b/3600)
    return dict(local_cpu=history,planned_parallel_work=work)
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--gate',type=Path)
    a.add_argument('--usd-hour',type=float)
    a.add_argument('--out',type=Path)
    o=a.parse_args()
    z=baseline()
    rows=[scenarios(*q) for q in CONFIG]
    if o.gate:
        g=read(o.gate)
        require(g['passed'] and o.usd_hour,'pass a valid parity.json and --usd-hour')
        v=g['estimate']
        u,s=v['units_per_s'],v['stories_per_s']
        z['short_probe_only']=v
        rows=[scenarios('short train-only probe','selected',o.usd_hour,len(g['records']),u,u,s,s)]
    print(json.dumps(z,indent=1))
    for r in rows:
        print(r['vm'],*(round(r[k],2) for k in list(r)[8:]))
    if o.out:
        out=io.StringIO(newline='')
        w=csv.DictWriter(out,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
        atomic(o.out/'price_scenarios.csv',out.getvalue().encode('utf8'))
        atomic(o.out/'workload.json',z)
if __name__=='__main__':main()
