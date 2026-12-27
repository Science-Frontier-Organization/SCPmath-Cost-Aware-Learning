"""Reconcile a fresh verification with the five historical rational certificates.
Run the five checkers to separate sibling subdirectories first; see docs/38*.
"""
from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np
if not __debug__: raise RuntimeError("Keep runtime assertions enabled")
base=Path('results/causal/effects/balance/relaxed/global/proof')
mapping={'certificate_check':'checked','switch_check':'switch/checked','mesh_check':'mesh/checked',
         'positive_check':'positive/checked','positive_repair':'positive/repair'}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def normalized(p):
    if p.suffix=='.json':
        z=json.loads(p.read_bytes())
        z.pop('seconds',None)
        return z
    if p.suffix=='.csv':
        with p.open(encoding='utf-8',newline='') as f:
            rows=list(csv.DictReader(f))
        for row in rows:row.pop('seconds',None)
        return rows
    raise ValueError(p)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--path',type=Path,default=Path('audit/second-verification'))
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    j=base/'witness.json'
    a=Path('tmp/blocks/train_lengths.npy')
    L=np.load(a,allow_pickle=False)
    assert L.shape==(9500,) and int(L.sum())==4078929 and int(((L+511)//512).sum())==11460
    assert np.array_equal(np.array(np.unique(L,return_counts=True)).T,json.loads(j.read_bytes())['lengths'])
    log={'lengths':digest(a),'input':digest(j),'rows':int(L.size),'tokens':int(L.sum()),
          'ignore':['seconds'],'pairs':[]}
    for stage,tgt in mapping.items():
        new,old=args.path/stage,base/tgt
        assert new.resolve()!=old.resolve()
        items=sorted(x.name for x in old.iterdir() if x.is_file())
        assert items and items==sorted(x.name for x in new.iterdir() if x.is_file())
        for name in items:
            x,y=old/name,new/name
            assert normalized(x)==normalized(y),(stage,name)
            log['pairs'].append({'stage':stage,'item':name,'original':digest(x),'replay':digest(y)})
    assert len(log['pairs'])==23
    if args.write:
        with (args.path/'match.json').open('x',encoding='utf-8') as f:json.dump(log,f,indent=2)
    print('Verified',len(log['pairs']),'files across five certificate families. Original length frequencies matched.')
if __name__=='__main__':main()
