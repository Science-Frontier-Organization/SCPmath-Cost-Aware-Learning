"""Fixed comparisons against the stronger baseline. Requires NumPy only."""
from analysis import OUT,weights,stats,compare,save,np,csv
DATA=OUT/'strong'
SEEDS=range(501,507)
GROUPS=[('full16',96),('full16',88),('full16',80),
        ('quota',96),('thin12',96),('short48',96),('flat',96)]
W=weights(5000,512,67804)


def summarize():
    logs={}
    for i in SEEDS:
        with (DATA/f'{i}.csv').open(encoding='utf8') as stream:
            for e in csv.DictReader(stream):
                logs[e['method'],int(e['step']),i]=e
    def data(m,k):
        x=np.stack([np.load(DATA/f'{m}_{i}_{k}.npy') for i in SEEDS]).astype(float)
        assert x.shape==(6,512,5) and np.isfinite(x).all()
        return x
    def compare_at(a,b):
        x=data(*a)
        z=data(*b)
        result=dict(method=a[0],step=a[1],ref=b[0],ref_step=b[1],**compare(x,z,W,stats(z,W)))
        for field in ['generated','flop_proxy','train_sec','cpu_sec']:
            y,v=[np.array([float(logs[m,k,i][field]) for i in SEEDS]) for m,k in [a,b]]
            result[field]=y.mean()
            result[field+'_saved']=1-y.mean()/v.mean()
            if field=='train_sec':
                lo,hi=np.quantile(1-(W[0]@y)/(W[0]@v),[.025,.975])
                result.update(sec_save_lo=lo,sec_save_hi=hi)
        print(a,b,np.round(100*np.array([result[j] for j in ['ppl_rise','tail_rise','acc_loss','u95',
                                  'flop_proxy_saved','train_sec_saved','sec_save_lo','sec_save_hi']]),3))
        return result
    rows=[compare_at(g,GROUPS[0]) for g in GROUPS]
    pairs=[compare_at(('quota',96),(g,96)) for g in ['thin12','short48','flat']]
    save(OUT/'strong.csv',rows)
    save(OUT/'strong_pairs.csv',pairs)


if __name__=='__main__':
    summarize()
