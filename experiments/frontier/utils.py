"""Shared IO for immutable numerical results."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from corpus import ROOT,OUT

def write_table(file,rows):
    if isinstance(file,str):file=OUT/file
    file.parent.mkdir(exist_ok=True,parents=True)
    rows=list(rows)
    if not rows:raise ValueError(file)
    with file.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def write_json(file,obj):
    if isinstance(file,str):file=OUT/file
    file.parent.mkdir(exist_ok=True,parents=True)
    with file.open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False,
                  default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))
def table(file):
    if isinstance(file,str):file=OUT/file
    with file.open(encoding='utf8') as f:return list(csv.DictReader(f))
def read_json(file):
    if isinstance(file,str):file=OUT/file
    return json.loads(file.read_text(encoding='utf8'))
def hash_of(file):
    with Path(file).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def weighted_corr(x,y,p=None):
    if p is None:p=np.ones_like(x)/len(x)
    xc=x-x@p
    yc=y-y@p
    den=np.sqrt((xc**2@p)*(yc**2@p))
    return (xc*yc)@p/den if den>1.e-15 else 0.
def ratio(q,s,r):return (1-s+s*q)*(1-r+r/q)
def best(s,r,minimum=.00001):
    if r>=s or s<1e-14:return 1.,1.
    q=float(np.clip(np.sqrt(max(0,(1-s)*r)/(s*(1-r))),minimum,1))
    return q,ratio(q,s,r)
def pava(v,c):
    """Nonincreasing ratios, pooled with cost weights."""
    stack=[]
    for i,(a,b) in enumerate(zip(v,c)):
        stack.append([i,i+1,a,b])
        while len(stack)>=2 and stack[-2][2]*stack[-1][3]<stack[-1][2]*stack[-2][3]:
            _,j,a,b=stack.pop()
            stack[-1][1]=j
            stack[-1][2]+=a
            stack[-1][3]+=b
    return stack
