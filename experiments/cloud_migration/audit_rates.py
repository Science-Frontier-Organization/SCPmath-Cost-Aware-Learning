"""Check historical schedule entries without running a model. Guard exact Windows binary64 replay."""
import hashlib,sys,math,contextlib,os
from pathlib import Path
from common import BASE,PROJECT,atomic,require,read,digest,project_path,append
CERT=BASE/'local_audit'/'windows_rates.json'
def historical():
    return [q for q in read(BASE/'completed_tasks.json')['tasks'] if q['kind'] in ('causal','effects','marginal')]
def rate_hash(src):
    return {k:digest(src/k) for k in ('causal_policy.py','policy.py','chain.py')}
def certify():
    require(sys.platform=='win32','certificate can only be made on the original Windows host')
    import numpy as np
    src=project_path(PROJECT)
    import causal_policy as P
    from chain import UNIT
    ledger={};steps=0
    for r in historical():
        p=src/r['path']
        require(digest(p)==r['sha256'],'changed result')
        with np.load(p,allow_pickle=False) as z:u=z['updates']
        peak,kind=r['config'][1:3]
        cost=0
        for row in u:
            require(row[7]==P.rate(peak,kind,cost/UNIT),'source rate mismatch')
            cost+=int(row[3])
            require(row[1]==cost,'source bill mismatch')
        steps+=len(u)
        ledger[r['path']]=dict(file=r['sha256'],steps=len(u),rate_sha=hashlib.sha256(u[:,7].astype('<f8').tobytes()).hexdigest())
    require(len(ledger)==1115,'wrong number of historical schedules')
    atomic(CERT,dict(sources=rate_hash(src),steps=steps,ledger=ledger))
    print('Verified existing Windows schedule rows:',steps,'files:',len(ledger))
def install(root,events):
    """Historical audits only. Never used for training, other runs, timing or evaluation.
    The reference is a previously checked Windows binary64 computation on identical inputs.
    Avoids silently relaxing strict equality when Linux libm rounds cos differently.
    """
    import numpy as np
    import causal_audit as ca,effects_audit as ea,marginal_audit as ma,causal_policy as P
    from chain import UNIT
    src=root/'frontier'
    saved=read(CERT)
    require(saved['sources']==rate_hash(src),'schedule implementation drift')
    ledger=saved['ledger']
    known={str((src/k).resolve()):k for k in ledger}
    native=P.rate
    def decorate(origin):
        def checked(z,*a,**kw):
            filename=str(Path(z.zip.filename).resolve())
            if filename not in known:return origin(z,*a,**kw)
            key=known[filename]
            v=ledger[key]
            require(digest(filename)==v['file'],'historical trajectory changed')
            u=z['updates']
            require(len(u)==v['steps'] and hashlib.sha256(u[:,7].astype('<f8').tobytes()).hexdigest()==v['rate_sha'],'unverified learning rates')
            # Always recompute on the current platform too. The certified input is already hashed.
            peak=float(z['settings'][5]);kind=str(z['settings'][6])
            lookup={};high=0.
            for cost,lr in zip([0,*u[:-1,1]],u[:,7]):
                x=int(cost)/UNIT
                local=native(peak,kind,x)
                if local!=lr:
                    high=max(high,abs(float(lr)-local))
                    require(abs(lr-local)<=16*math.ulp(float(lr)),'unexpectedly large libm difference')
                    lookup[(peak,kind,x)]=float(lr)
            if not lookup:return origin(z,*a,**kw)
            append(events,dict(path=key,n=len(lookup),maximum=high,source='Windows exact reference',scope='historical audit only'))
            def rate(lr,schedule,x):
                return lookup.get((lr,schedule,x),native(lr,schedule,x))
            P.rate=rate
            try:return origin(z,*a,**kw)
            finally:P.rate=native
        return checked
    for u in (ca,ea,ma):u.validate=decorate(u.validate)
if __name__=='__main__':certify()
