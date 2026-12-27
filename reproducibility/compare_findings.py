"""Require exactly the original length-study finding files and bytes."""
from pathlib import Path
import sys
from artifacts import REPO, rows, check, safe

def main():
    if len(sys.argv)!=2:
        raise SystemExit('Usage: compare_findings.py REBUILT_DIRECTORY')
    base = Path(sys.argv[1]).resolve()
    prefix = 'context_scaling/findings/'
    expect = {r['path'][len(prefix):]:r for r in rows('repository.csv') if r['path'].startswith(prefix)}
    if base == (REPO/'context_scaling/findings').resolve():
        raise ValueError('Supply independently rebuilt files')
    actual = {x.relative_to(base).as_posix() for x in base.rglob('*') if x.is_file()}
    if not expect or actual != set(expect):
        raise ValueError(sorted(actual ^ set(expect)))
    for name, row in expect.items():
        check(safe(base,name),row)
    print('Exact match',len(actual),'files, including',sum(k.endswith('.svg') for k in actual),'SVGs')
if __name__ == '__main__':
    main()
