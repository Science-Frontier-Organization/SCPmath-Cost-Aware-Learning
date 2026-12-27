"""Verify every equal-budget development run and freeze once. No test2 outcome is read."""
from utils import write_json,write_table,hash_of,ROOT,table
from causal_audit import P,protocol,validate,SEQ,Segments,masks
import numpy as np

def choose(cells):
    assert len(cells)==P.CELLS*len(P.FAMILIES)
    top={}
    def score(x):return float(x['criterion']),int(x['cell'])
    for f in P.FAMILIES:
        a=[r for r in cells if r['family']==f]
        assert sorted(int(r['cell']) for r in a)==list(range(P.CELLS))
        top[f]=min(a,key=score)
    for f,bb in zip(P.EXTRAS,[(1,2,3,4),(6,8),(12,16)]):
        top[f]=min((r for r in cells if r['family']=='uniform' and int(r['batch']) in bb),key=score)
    def best(pool):return min(pool,key=lambda f:float(top[f]['criterion']))
    ca={f:int(row['cell']) for f,row in top.items()}
    aliases={f:'uniform' for f in P.EXTRAS if ca['uniform']==ca[f]}
    assert len(aliases)==1
    unique={f:c for f,c in ca.items() if f not in aliases}
    assert len(unique)==13 and len(ca)==14
    return dict(primary='joint',strong=best(P.PRACTICAL),complete=best(P.FULL_ONLY),
                choices=unique,aliases=aliases,all_choices=ca)
def main():
    protocol()
    assert not (SEQ/'locked.json').exists()
    dm=masks('pilot2')
    tr=Segments('train')
    assert len(list((SEQ/'tune').glob('*.npz')))==P.CELLS*len(P.FAMILIES)*len(P.SEED_DEV)
    rows=[];cells=[]
    for f in P.FAMILIES:
        for c in range(P.CELLS):
            batch,lr,schedule,a=P.config(f,c)
            base=dict(family=f,cell=c,batch=batch,lr=lr,schedule=schedule,parameter=a)
            marks=[]
            for s in P.SEED_DEV:
                p=SEQ/'tune'/f'{f}-{c:02d}-{s}.npz'
                with np.load(p) as z:
                    validate(z,tr,'tune',f,c,s,dm,False)
                    fields=z['mark_cols'].tolist()
                    marks.append(z['marks'][0])
                rows.append(dict(**base,seed=s,sha256=hash_of(p),**dict(zip(fields,marks[-1]))))
            cells.append(dict(**base,**dict(zip(fields,np.mean(marks,0)))))
    selection=choose(cells)
    for f,c in selection['all_choices'].items():
        row=next(r for r in cells if r['family']==('uniform' if f in P.EXTRAS else f) and r['cell']==c)
        print(f,c,P.config(f,c),round(row['criterion'],7),flush=True)
    write_table(SEQ/'tuning_by_seed.csv',rows)
    write_table(SEQ/'tuning.csv',cells)
    lock=dict(protocol=hash_of(ROOT/'audit'/'causal_protocol.csv'),source=hash_of(__file__),
              audit=hash_of(ROOT/'causal_audit.py'),raw_table=hash_of(SEQ/'tuning_by_seed.csv'),
              summary=hash_of(SEQ/'tuning.csv'),development=list(P.SEED_DEV),fixed_budget=P.MAIN,
              criterion='minimum mean score at 4096, smaller cell first on ties',**selection)
    print(lock)
    write_json(SEQ/'locked.json',lock)
if __name__=='__main__':main()
