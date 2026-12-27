"""Create a portable local archive. Include scores, no corpus or model parameters."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import csv
import json
import ast

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OUTPUT=BASE/'Teacher-budget-study.zip'
files=[]
def add(path):
    assert path.is_file(),path
    if path.suffix=='.py':
        ast.parse(path.read_text(encoding='utf8'))
    files.append(path)


for p in ['experiment.py','model.py','梯度推导.md','results/comparison.csv']:
    add(BASE/p)
with (BASE/'results/comparison.csv').open(encoding='utf8') as stream:
    for r in csv.DictReader(stream):
        for i in range(301,307):
            add(BASE/'results/runs'/f"{r['mode']}_{i}_step{r['step']}.npy")
for suffix in ['*.py','*.md']:
    for f in sorted(HERE.glob(suffix)):
        add(f)
for name in ['README.md','复现.md','数学与成本.md','DESIGN.md','STRONG.md']:
    assert HERE/name in files
R=HERE/'results'
for f in sorted(R.rglob('*')):
    if f.is_file() and f.suffix in ['.csv','.npy','.png','.json']: add(f)
assert (R/'quality_cost.png').is_file()
assert len(list((R/'runs').glob('*_test.npy')))==246
assert len(list((R/'runs').glob('*_dev.npy')))==1488
assert len(list((R/'runs').glob('*.csv')))==90
assert len(list((R/'strong').glob('*.npy')))==42
assert len(list((R/'replicate').glob('*.npy')))==36
for k,n in [('test',41),('timing',44),('strong',7),('replication',5),('by_seed',246),
            ('candidates',6),('pilot',12),('development',248),('ablation',11)]:
    with (R/(k+'.csv')).open() as f:
        assert len(list(csv.DictReader(f)))==n,k
assert len(set(files))==len(files)
with ZipFile(OUTPUT,'w',ZIP_DEFLATED,compresslevel=5) as z:
    for f in files:
        z.write(f,Path('gradient_test')/f.relative_to(BASE))
with ZipFile(OUTPUT) as z:
    assert z.testzip() is None and len(z.infolist())==len(files)
print(OUTPUT,len(files),OUTPUT.stat().st_size)
