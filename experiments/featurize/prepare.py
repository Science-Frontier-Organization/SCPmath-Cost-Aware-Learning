"""Pack frozen inputs by dependency order, never rerun a study."""
import zipfile,hashlib,json,os,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
SRC=BASE.parent/'cloud_migration'
OUT=BASE/'outbox'
OUT.mkdir(exist_ok=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def group(s):
    if (s.endswith('.py') or s.startswith(('frontier/tmp/blocks/train_', 'frontier/audit/splits.',
            'frontier/results/causal/replication/causal-4096.npz','frontier/results/lm/snapshots/full-04-800-4096.npz',
            'gradient_test/assets/stories260K/'))):return 'p00'
    if '/tune/' in s and 'results/causal/' in s or '/initial_pilot2.npy' in s or s.startswith(('frontier/audit/','frontier/docs/','frontier/tmp/blocks/pilot2_')):return 'p01'
    if s.startswith('frontier/results/calibration/'):return 'p04'
    if s.startswith('frontier/results/causal/replication/'):return 'p03'
    return 'p02'
manifest=json.loads((SRC/'project_manifest.json').read_bytes())
for g in ['p00','p01','p02','p03','p04']:
    path=OUT/(g+'.zip')
    if path.exists():continue
    items={'project/'+k:SRC/'project'/k for k in sorted(manifest) if group(k)==g}
    if g=='p00':
        for k in ['completed_tasks.json','pending_tasks.json','project_manifest.json','local_audit/cpu_first_steps.json',
                  'local_audit/windows_rates.json','local_audit/source_environment.json','local_audit/causal_existing.csv',
                  'requirements.txt','environment.sh','parity.py','cuda_adapter.py','verify.py','audit_rates.py']:
            items[k]=SRC/k
    with zipfile.ZipFile(path.with_suffix('.building'),'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for k,p in items.items():
            if k.startswith('project/'):assert sha(p)==manifest[k[8:]][1]
            z.write(p,k)
    path.with_suffix('.building').rename(path)
    path.with_suffix('.sha').write_text(sha(path),encoding='ascii')
    print(g,len(items),path.stat().st_size,path.with_suffix('.sha').read_text(),flush=True)
