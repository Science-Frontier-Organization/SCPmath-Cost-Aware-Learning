"""Inventory the previous experiments without writing to their directories."""
from pathlib import Path
import hashlib, json, zipfile, argparse
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OLD=BASE/'gradient_test'
PAPER=BASE.parent/'theory'/'Xiao_Huang_2026_Minimax_Mean_Estimation_Manuscript.pdf'
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def inventory():
    oldfiles=[p for p in OLD.rglob('*') if p.is_file() and ('tmp' not in p.relative_to(OLD).parts or 'mf_states' in p.parts)]
    oldfiles.extend(p for p in BASE.glob('*') if p.is_file())
    for d in ['results','data']:
        oldfiles.extend(p for p in (BASE/d).rglob('*') if p.is_file())
    files={p.relative_to(BASE).as_posix():[p.stat().st_size,digest(p)] for p in sorted(oldfiles)}
    if PAPER.exists(): files['MANUSCRIPT']=[PAPER.stat().st_size,digest(PAPER)]
    return files
def run(mode):
    files=inventory()
    dest=HERE/'audit'/'prior_sha256.json'
    if mode=='init':
        with dest.open('x',encoding='utf8') as f:
            json.dump(files,f,ensure_ascii=False,indent=1)
        with zipfile.ZipFile(OLD/'Teacher-budget-study.zip') as z:
            assert z.testzip() is None
            mismatch=[p for p in z.namelist() if hashlib.sha256(z.read(p)).hexdigest()!=files[p][1]]
            assert not mismatch,mismatch
            print(len(z.namelist()),'matching archived files')
    else:
        orig=json.loads(dest.read_text(encoding='utf8'))
        diff=[k for k in sorted(set(orig)|set(files)) if orig.get(k)!=files.get(k)]
        assert not diff, diff[:15]
    assert sum('tmp/mf_states' in k for k in files)==246
    print('files and bytes',len(files),sum(n for n,_ in files.values()),files.get('MANUSCRIPT'))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['init','check'])
    run(parser.parse_args().mode)
