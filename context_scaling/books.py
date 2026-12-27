"""Archive untouched public-domain text files separately from the numeric input."""
from pathlib import Path
import hashlib,json,re,subprocess,time
from urllib.parse import urlparse
D=Path(__file__).resolve().parent/'books'
INDEX={
    1400:('train','Great-Expectations'),158:('train','Emma'),345:('train','Dracula'),
    98:('dev','A-Tale-of-Two-Cities'),84:('dev','Frankenstein'),
    1342:('test','Pride-and-Prejudice'),2701:('test','Moby-Dick--Or-The-Whale')}
def sha(b):return hashlib.sha256(b).hexdigest()
def extract(data):
    s=data.decode('utf-8-sig').replace('\r','')
    ss=re.search(r'(?im)^\s*\*{3}\s*START OF (?:THIS|THE) PROJECT GUTENBERG.*$',s)
    ee=re.search(r'(?im)^\s*\*{3}\s*END OF (?:THIS|THE) PROJECT GUTENBERG.*$',s)
    if not ss or not ee:raise ValueError('boundary')
    text=s[ss.end():ee.start()].strip()
    assert len(text)>200000
    return text.encode()
def load(split=None):
    tab=json.loads((D/'manifest.json').read_text())
    if split is not None:tab=[b for b in tab if b['split']==split]
    for b in tab:
        raw=(D/b['path']).read_bytes()
        assert sha(raw)==b['raw'] and sha(extract(raw))==b['body']
    return tab
def fetch():
    D.mkdir(exist_ok=True)
    records=[]
    for n,(split,title) in INDEX.items():
        path=D/(str(n)+'.txt')
        state=D/(str(n)+'.json')
        if state.exists():
            meta=json.loads(state.read_text())
            assert sha(path.read_bytes())==meta['raw']
            records.append(meta);continue
        for suffix in ['-0','']:
            url='https://raw.githubusercontent.com/GITenberg/'+title+'_'+str(n)+'/master/'+str(n)+suffix+'.txt'
            assert urlparse(url).hostname=='raw.githubusercontent.com'
            time.sleep(1)
            r=subprocess.run(['curl','-fsSL','--max-time','24',url],capture_output=True)
            if r.returncode:
                print(n,suffix,'fetch',r.returncode);continue
            raw=r.stdout
            try:body=extract(raw)
            except (ValueError,UnicodeError):
                print(n,suffix,'bad boundaries or encoding');continue
            meta=dict(n=n,title=title,split=split,path=path.name,source=url,
              catalogue=f'https://www.gutenberg.org/ebooks/{n}',raw=sha(raw),body=sha(body),bytes=len(body))
            if not path.exists():
                with path.open('xb') as f:f.write(raw)
            assert path.read_bytes()==raw
            with state.open('x',encoding='ascii') as f:json.dump(meta,f,indent=2)
            print(n,len(body));records.append(meta);break
    assert len(records)==len(INDEX)
    p=D/'manifest.json'
    if not p.exists():
        with p.open('x',encoding='ascii') as f:json.dump(records,f,indent=2)
    assert records==load()
if __name__=='__main__':fetch()
