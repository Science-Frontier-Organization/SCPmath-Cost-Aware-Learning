"""Verify or materialise archived inputs in a fresh offline workspace. Never runs the experiments."""
from pathlib import Path, PurePosixPath
import argparse,csv,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def resolve(base,name):
    p=PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or ":" in name or "\\" in name:
        raise ValueError("Invalid manifest path")
    target=(base/p).resolve()
    target.relative_to(base)
    return target
def choose(name,scope):
    if scope=="bundles":
        return name in ["Context-Length-Scaling.zip","featurize/Featurize-20261226T210912120110Z.zip",
                        "cloud_migration/cloud_migration_full.zip"]
    if scope=="context":
        return name.startswith("context_length_scaling/") and name!="context_length_scaling/relay.py"
    if scope=="certificates":
        return name.startswith(("frontier/docs/","frontier/results/causal/effects/balance/relaxed/global/proof/",
                               "frontier/audit/second-verification/")) or name=="frontier/tmp/blocks/train_lengths.npy" or (
                               name.startswith("frontier/") and name.count("/")==1 and name.endswith(".py"))
    if scope=="historical":
        return name.startswith(("frontier/","gradient_test/","results/","data/")) or name in (
               "README.md","replay.py","prepare.py","方法与证明.md","复现.md")
    if scope=="continuation":
        return name.startswith(("cloud_migration/project/","featurize/returns/r1/record/","featurize/audits/",
                                "featurize/continuation/")) or (
             name.startswith(("featurize/","cloud_migration/")) and name.count("/")==1 and
             name.endswith((".md",".py",".json",".sh",".txt")) and name.split("/")[-1] not in (
             "connect.py","aux_pull.py","receiver.py","live_return.py","ssd_pull.py"))
    raise ValueError(scope)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scope",choices=["bundles","context","certificates","historical","continuation"])
    ap.add_argument("--source",type=Path,help="Read-only original research root")
    ap.add_argument("--out",type=Path,help="New private directory outside the checkout. Omit for a read-only check.")
    args=ap.parse_args()
    source=args.source.resolve() if args.source else None
    out=args.out.resolve() if args.out else None
    if out and (out.exists() or out.is_relative_to(ROOT) or (source and out.is_relative_to(source))):
        raise ValueError("Choose a fresh path outside both input trees")
    selections={}
    for file in ("local_only.csv","provenance.csv"):
        with (ROOT/"archive_manifest"/file).open(encoding="utf8",newline="") as f:
            for r in csv.DictReader(f):
                k=r["source"]
                if choose(k,args.scope):
                    selections[k]=r
    if not selections:
        raise ValueError("Empty selection")
    files=[];missing=[]
    for k,r in selections.items():
        p=(resolve(ROOT,r["archive_path"]) if r["handling"]=="exact" else
            resolve(source,k) if source else None)
        if p is None or not p.is_file():
            missing.append(k)
            continue
        if p.stat().st_size!=int(r["bytes"]) or digest(p)!=r["sha256"]:
            raise ValueError("Digest mismatch for "+k)
        files.append((k,p,r["sha256"]))
    print("Verified",len(files),"missing",len(missing),"bytes verified",sum(p.stat().st_size for _,p,_ in files))
    if missing:
        print("First missing entries",missing[:4])
        raise SystemExit("Supply a complete authorised offline source. No files written.")
    if out:
        out.mkdir(parents=True,exist_ok=False)
        for name,p,expected in files:
            dest=resolve(out,name)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open("xb") as w,p.open("rb") as src:
                shutil.copyfileobj(src,w)
            if digest(dest)!=expected:
                raise ValueError("Copied file differs for "+name)
        print("Verified private working copy. No algorithms executed.")
if __name__=="__main__":
    main()
