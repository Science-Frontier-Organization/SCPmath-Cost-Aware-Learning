"""Optional source audit. Fetch public academic pages only. No model or experiment data is sent."""
import urllib.request,urllib.parse,concurrent.futures,ssl,json,hashlib,time,re
from pathlib import Path
import argparse
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'tmp'/'pdfs'
OUT.mkdir(exist_ok=True,parents=True)
URLS={'kahale':'https://arxiv.org/pdf/1909.02876','stopd':'https://arxiv.org/pdf/2610.21337',
      'beatson':'https://proceedings.mlr.press/v97/beatson19a/beatson19a.pdf',
      'activepage':'https://proceedings.mlr.press/v235/zrnic24a.html',
      'active':'https://arxiv.org/pdf/2403.03208',
      'prangle':'https://arxiv.org/pdf/1405.7867',
      'rhee':'https://arxiv.org/pdf/1207.2452',
      'mlmc':'https://arxiv.org/pdf/1512.01022',
      'sgd':'https://proceedings.mlr.press/v80/katharopoulos18a/katharopoulos18a.pdf',
      'tallec':'https://arxiv.org/pdf/1705.08209'}
QUERIES={'nested':'multistage optimal continuation sampling conditional variance residual cost randomised unbiased estimation',
         'cut':'randomized truncation optimal cost variance survival gradients',
         'lazy':'Lazy ABC continuation probability efficiency Prangle',
         'optimal':'optimal two phase sampling asymptotic efficiency residual variance costs',
         'strata':'Neyman allocation stratified sampling integer allocation unequal costs optimal',
         'simulation':'exact finite budget stopped sample simulation estimator sum quota sampling unbiased',
         'mlopt':'minimax lower bound cost multilevel monte carlo optimization allocation multi fidelity estimators',
         'adaptive':'adaptive randomized truncation estimator conditional continuation resampling multilevel Prescott Baker',
         'multistage':'optimal multifidelity Monte Carlo sampling estimator cost variance control variates allocation'}
for tag,q in QUERIES.items():
    URLS['ref_'+tag]='https://api.crossref.org/works?'+urllib.parse.urlencode({'query.bibliographic':q,'rows':8,'select':'title,DOI,published'})
def fetch(item):
    name,url=item
    ext='.json' if name.startswith('ref_') else ('.html' if '.html' in url else '.pdf')
    file=OUT/(name+ext)
    if file.exists():
        data=file.read_bytes()
    else:
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (compatible; AcademicResearch/1.0)'})
            with urllib.request.urlopen(req,timeout=22) as f:data=f.read(15_000_000)
            if ext=='.pdf' and not data.startswith(b'%PDF'): raise IOError('unexpected format')
            if ext=='.json':json.loads(data)
            with file.open('xb') as f:f.write(data)
        except Exception as error:return dict(key=name,url=url,status='error',detail=str(error)[:180])
    return dict(key=name,url=url,status='ok',n=len(data),sha256=hashlib.sha256(data).hexdigest())
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--only',nargs='+',choices=URLS)
    args=ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for result in pool.map(fetch,[(k,URLS[k]) for k in (args.only or URLS)]):
            print(result['key'],result['status'],result.get('detail',result.get('n')),flush=True)
            with (ROOT/'audit'/'sources.jsonl').open('a',encoding='utf8') as f:
                f.write(json.dumps(result,ensure_ascii=False)+'\n')
