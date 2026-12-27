"""Verify or reconstruct a selection from the v1.0.0 companion volumes. Standard library only."""
from pathlib import Path, PurePosixPath
from collections import defaultdict
from contextlib import ExitStack
import argparse, csv, hashlib, shutil, zipfile, os
REPO = Path(__file__).resolve().parents[1]
INDEX = REPO/'archive_manifest'

def rows(name):
    with (INDEX/name).open(encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)

def safe(root, name):
    p = PurePosixPath(name)
    if (not name or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name
            or p.as_posix() != name or any(x in ('.git','.ssh') for x in p.parts)):
        raise ValueError('Unsafe path')
    path = root.joinpath(*p.parts)
    if not path.resolve().is_relative_to(root) or path.is_symlink():
        raise ValueError('Unexpected link')
    return path

def check(p, row):
    if not p.is_file() or p.stat().st_size != int(row['bytes']):
        raise ValueError(f"Missing file or wrong size {p.name}")
    with p.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != row['sha256']:
            raise ValueError(f"Digest mismatch {p.name}")

def target(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    return p.open('xb')

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('download', type=Path, help='Directory containing artifacts/')
    ap.add_argument('--groups', nargs='+', required=True, help='One or more volume groups, or all')
    ap.add_argument('--out', type=Path, help='Fresh directory outside the checkout and download')
    ap.add_argument('--aliases', action='store_true', help='Copy also the recovered duplicate source paths')
    ap.add_argument('--git-files', action='store_true', help='Overlay all byte-identical source files from Git')
    ap.add_argument('--portable', action='store_true', help='Include explicitly adapted Git copies for the other paths')
    a = ap.parse_args()
    download = a.download.resolve()
    out = a.out.resolve() if a.out else None
    if a.portable and not a.git_files:
        ap.error('--portable requires --git-files')
    if not out and (a.aliases or a.git_files):
        ap.error('Use --out for reconstruction')
    if out and (out.exists() or out.is_relative_to(REPO) or out.is_relative_to(download)):
        ap.error('Choose a new separate output directory')
    volumes = {x['path']:x for x in rows('volumes.csv')}
    groups = set(a.groups)
    if groups == {'all'}:
        groups = {x['group'] for x in volumes.values()}
    if groups - {x['group'] for x in volumes.values()}:
        ap.error('Unknown group')
    selected = {k for k,v in volumes.items() if v['group'] in groups}
    files = {x['source']:x for x in rows('assets.csv')}
    members, names = defaultdict(list), defaultdict(set)
    for x in rows('members.csv'):
        key = x['volume']
        if key not in selected:
            continue
        if x['member'] in names[key] or files[x['source']]['disposition'] != 'hub':
            raise ValueError('Invalid member map')
        members[x['source']].append(x)
        names[key].add(x['member'])
    for key in sorted(selected):
        p = safe(download,key)
        check(p,volumes[key])
        with zipfile.ZipFile(p) as z:
            if (set(z.namelist()) != names[key] or len(z.namelist()) != len(names[key])
                    or len(names[key]) != int(volumes[key]['members'])):
                raise ValueError(key)
    if out:
        out.mkdir(parents=True)
    # Group by first supplying volume. Stream all fragments in increasing offset order.
    opened = {}
    with ExitStack() as pool:
        for s,pieces in sorted(members.items(),key=lambda t:t[1][0]['volume']):
            total, whole = 0, hashlib.sha256()
            with ExitStack() as stack:
                sink = stack.enter_context(target(safe(out,s))) if out else None
                for x in sorted(pieces,key=lambda e:int(e['offset'])):
                    vol = x['volume']
                    if vol not in opened:
                        opened[vol] = pool.enter_context(zipfile.ZipFile(safe(download,vol)))
                    z = opened[vol]
                    if int(x['offset']) != total or z.getinfo(x['member']).file_size != int(x['bytes']):
                        raise ValueError(s)
                    digest = hashlib.sha256()
                    with z.open(x['member']) as f:
                        while b := f.read(2**20):
                            total += len(b)
                            whole.update(b)
                            digest.update(b)
                            if sink:
                                sink.write(b)
                    if digest.hexdigest() != x['sha256']:
                        raise ValueError(x['member'])
            if total != int(files[s]['bytes']) or whole.hexdigest() != files[s]['sha256']:
                raise ValueError(s)
    counts = defaultdict(int)
    if out:
        portable = {x['archive_path']: x['archive_sha256'] for x in rows('provenance.csv')}
        for s,x in files.items():
            kind = x['disposition']
            if a.aliases and kind == 'hub-alias' and x['canonical_source'] in members:
                p = safe(out,x['canonical_source'])
            elif a.git_files and (kind == 'git' or a.portable and kind == 'adapted'):
                p = safe(REPO,x['github_copy'])
            else:
                continue
            if kind == 'adapted':
                check(p,dict(bytes=p.stat().st_size,sha256=portable[x['github_copy']]))
            else:
                check(p,x)
            with p.open('rb') as f,target(safe(out,s)) as g:
                shutil.copyfileobj(f,g)
            counts[kind] += 1
    print('Verified volumes',len(selected),'unique files',len(members),'additional copies',dict(counts))

if __name__=='__main__':
    main()
