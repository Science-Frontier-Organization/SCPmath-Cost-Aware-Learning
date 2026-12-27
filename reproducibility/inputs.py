"""Optional upstream retrieval to a disposable reconstruction. Check terms before use."""
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlsplit
from artifacts import REPO, rows, safe, check
import argparse, hashlib, json

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('kind',choices=['books','stories','evaluation'])
    ap.add_argument('reconstruction',type=Path)
    args = ap.parse_args()
    base = args.reconstruction.resolve()
    if not base.is_dir() or base.is_relative_to(REPO):
        ap.error('Use a separate reconstructed directory')
    inventory = {r['source']:r for r in rows('assets.csv')}
    sources = {}
    if args.kind == 'books':
        for b in json.loads((REPO/'context_scaling/books/manifest.json').read_bytes()):
            k = 'context_length_scaling/books/'+b['path']
            if b['raw'] != inventory[k]['sha256']:
                raise ValueError(k)
            sources[k]=b['source']
    elif args.kind == 'stories':
        model = 'https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/'
        for item in ('tok512.model','stories260K.bin'):
            sources['gradient_test/assets/stories260K/'+item] = model+item
        sources['gradient_test/assets/TinyStories-valid.txt'] = (
            'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStories-valid.txt')
    else:
        for k,src,h in [
            ('tmp/math_samples.csv.gz','https://raw.githubusercontent.com/ely2ba/reasoning-durability/0793184b3507b75e0ceace7f5e60b547eab054c2/outputs/math_samples.csv.gz',
             '1d140c4373c837efb0e5761b55773dd51b3aea4745befa47a96d30ef20eaa364'),
            ('tmp/qwen/data/generations-00000-of-00001.parquet','https://huggingface.co/datasets/lyadalachanchu/qwen3-4b-instruct-aime25-generations/resolve/aad010d3453360dd8e4524838507bbfd37a1ba7f/data/generations-00000-of-00001.parquet',
             '7a626d7932bc2561407f54905c47d592d21af662d97cd23de90935a6dfa970b1')]:
            sources[k]=src
            inventory[k]={'sha256':h}
    for k,src in sources.items():
        u = urlsplit(src)
        if u.scheme != 'https' or u.hostname not in ('raw.githubusercontent.com','huggingface.co'):
            raise ValueError('Unexpected upstream')
        p, rec = safe(base,k),inventory[k]
        if not p.exists():
            try:
                with urlopen(src,timeout=90) as f:
                    body = f.read(int(rec.get('bytes',256*2**20))+1)
            except Exception as exc:
                raise SystemExit(f'Cannot obtain {k} ({type(exc).__name__}). Supply the frozen version locally.') from None
            if hashlib.sha256(body).hexdigest() != rec['sha256']:
                raise ValueError(f'Upstream content differs for {k}. Supply the frozen version locally.')
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as dest:
                dest.write(body)
        rec.setdefault('bytes',p.stat().st_size)
        check(p,rec)
        print('Verified', k)
if __name__=='__main__':
    main()
