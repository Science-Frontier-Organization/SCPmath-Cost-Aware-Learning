"""Lightweight algebra, closure and address tests. No optimizer, training or GPU work."""
from pathlib import Path
from design import *
from gradients import calc
def run():
    rng=np.random.default_rng(3)
    errs=[]
    for L in LENGTHS:
        for cell in CELLS:
            policies={}
            for name in ARMS:
                a=Plan(name,L,cell,13)
                if a.adapt:
                    for j in range(12):
                        z=np.zeros((8,256))
                        z[:G[j%2]]=rng.normal(size=(G[j%2],256))
                        a.observe(j%2,z);a.n+=1
                    a.refresh()
                policies[name]=dict(w=a.w,q=a.q,beta=a.beta,batch=a.batch)
            b=rng.normal(size=(2,4,8,6));b[0,:,4:]=0.
            v=calc(b,policies,L)
            errs.append(max(r.get("formula_error",0.) for r in v['methods'].values()))
        for g in range(2):
            t=L//(2-g)
            x,r=key_batch('diagnostic',g,t)
            first=x[:,:t//4].reshape(len(x),-1,4)
            last=x[:,-t//4:].reshape(len(x),-1,4)
            def order(a):
                pos=(a[:,:,1].astype('i4')-32)*32+a[:,:,2]-64
                assert np.all(np.sort(pos,1)==np.arange(t//16))
                return np.take_along_axis(a[:,:,3],pos.argsort(1),axis=1)
            assert (first[:,:,0]==201).all() and (last[:,:,0]==202).all()
            assert (order(first)==order(last)).all()
    print('PASS',len(errs),'cells, maximum variance discrepancy',max(errs))
    return max(errs)
if __name__=='__main__':run()
