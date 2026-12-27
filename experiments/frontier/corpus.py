"""Rebuild natural-length, exact-target story blocks. Reads, never edits the earlier result tree."""
from pathlib import Path
import hashlib, json, sys, os
import numpy as np
ROOT=Path(__file__).resolve().parent
ORIG=ROOT.parent/'gradient_test'
CACHE=ROOT/'tmp'/'blocks'
OUT=ROOT/'results'
W=64
STRIDE=1
def import_original():
    sys.path.insert(0,str(ORIG))
    import model
    return model
def digest(x):
    return hashlib.sha256(x).hexdigest()
def build():
    import sentencepiece as sp
    model=import_original()
    src=model.read(model.CORPUS)
    tok=sp.SentencePieceProcessor(model_proto=model.read(model.TOK))
    text=list(dict.fromkeys(v.strip() for v in src.decode().split('<|endoftext|>') if v.strip()))
    perm=np.random.default_rng(7841).permutation(len(text))
    examples=tok.encode([text[i] for i in perm],add_bos=True,num_threads=4)
    # First 16,500 reserved in preceding projects. Holdouts never sampled from that range.
    seen=set(tuple(v[:129]) for v in examples[:16500])
    fresh=[]
    for i,v in enumerate(examples[16500:],16500):
        key=tuple(v[:129])
        if key not in seen:
            fresh.append(i)
            seen.add(key)
    spec={'train':list(range(9500)), 'probe':fresh[:512], 'dev':fresh[512:768],
          'test':fresh[768:2304], 'pilot2':fresh[2304:2816], 'test2':fresh[2816:4864],
          'extra':fresh[4864:]}
    assert len(spec['test2'])==2048 and len(spec['test'])==1536 and len(spec['train'])==9500
    assert len(set(tuple(examples[i][:129]) for rows in spec.values() for i in rows))==sum(map(len,spec.values()))
    sizes={}
    CACHE.mkdir(parents=True,exist_ok=True)
    for split,indices in spec.items():
        if not indices:continue
        seq=[examples[i] for i in indices]
        lengths=np.array([len(v)-1 for v in seq],np.int64)
        assert lengths.min()>0
        counts=(lengths+W-1)//W
        starts=np.cumsum(counts)-counts
        valid=np.minimum(W,np.repeat(lengths,counts)-(np.arange(counts.sum())-np.repeat(starts,counts))*W)
        blocks=np.zeros((counts.sum(),W+1),dtype=np.int16)
        for n,v in enumerate(seq):
            for j in range(counts[n]):
                sl=v[j*W:(j+1)*W+1]
                blocks[starts[n]+j,:len(sl)]=sl
            assert blocks[starts[n]:starts[n]+counts[n],1:].flatten()[:len(v)-1].tolist()==v[1:]
        assert np.array_equal(lengths,np.add.reduceat(valid,starts))
        # Cache contains the local source tokens, not part of the export.
        content={'blocks':blocks,'lengths':lengths,'counts':counts,'valid':valid,'starts':starts,'indices':np.array(indices)}
        for k,v in content.items():
            p=CACHE/(split+'_'+k+'.npy')
            if p.exists(): assert np.array_equal(v,np.load(p))
            else: np.save(p,v)
        sizes[split]={'n':len(indices),'tokens':int(lengths.sum()),'blocks':int(counts.sum()),
                      'hashes':{k:digest(v.tobytes()) for k,v in content.items()}}
        if split in ('train','dev','probe'):print(split,np.quantile(counts,[0,.25,.5,.75,.9,.99,1]),sizes[split]['tokens'])
    manifest=dict(block=W,sha256=digest(src),seed=7841,train_count=9500,max_old_exclusive=16500,
                  fresh_count=len(fresh),indices=spec,metadata=sizes)
    tgt=ROOT/'audit'/'splits.json'
    if tgt.exists(): assert json.loads(tgt.read_text())==manifest
    else:tgt.write_text(json.dumps(manifest,indent=1),encoding='utf8')
    print('unique splits',{k:len(v) for k,v in spec.items()})
class Stories:
    def __init__(self,name):
        self.name=name
        meta=json.loads((ROOT/'audit'/'splits.json').read_text())['metadata'][name]
        for key,sha in meta['hashes'].items():
            arr=np.load(CACHE/f'{name}_{key}.npy')
            assert digest(arr.tobytes())==sha
            setattr(self,key,arr)
        self.N=len(self.lengths)
        self.j=np.arange(len(self.blocks))-np.repeat(self.starts,self.counts)
        self.owner=np.repeat(np.arange(self.N),self.counts)
        self.max_cost=int(self.counts.max())
if __name__=='__main__':build()
