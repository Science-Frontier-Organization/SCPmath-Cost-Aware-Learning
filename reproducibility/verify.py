"""Read-only archive checks. No training, networking, model deserialisation or third-party imports."""
from pathlib import Path
from collections import Counter, defaultdict
from functools import cache
import hashlib, csv, json, math, statistics, ast, sys

if not __debug__:
    raise RuntimeError("Run with assertions enabled")
ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "archive_manifest"
E = ROOT / "experiments"
X = ROOT / "context_scaling"
F = X / "findings"
L = E / "featurize/returns/r1/record"
BASE = E / "cloud_migration"
FR = E / "frontier"
SIZES = (512,1024,2048,4096,8192,16384)
COSTS = ("budget","flops","tokens","train_total")
GRID = ("F50","F75","F90","F95","F100","F105","F110","F125")
QUANTITIES = ("ce","long_ce","tail_ce","negative_log_accuracy","query_ce")

def obj(p):
    return json.loads(p.read_bytes())

def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

def lines(p):
    with p.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def approx(x, y):
    if y is None:
        assert x in ("",None), (x,y)
    else:
        assert math.isclose(float(x), y, rel_tol=2e-9, abs_tol=2e-10), (x,y)

def integrity():
    manifest = A / "repository.csv"
    expected = {r["path"]:(int(r["bytes"]),r["sha256"]) for r in rows(manifest)}
    actual = {p.relative_to(ROOT).as_posix():p for p in ROOT.rglob("*")
              if p.is_file() and p!=manifest and not set(p.relative_to(ROOT).parts)&{".git","__pycache__"}}
    assert set(expected)==set(actual), sorted(set(expected)^set(actual))[:10]
    for k,p in actual.items():
        assert not p.is_symlink() and (p.stat().st_size,digest(p))==expected[k], k
        if p.suffix==".py":
            ast.parse(p.read_bytes(),filename=k)
    print("Repository files verified excluding the checksum register",len(actual))
    sources = {}
    for file in ["provenance.csv","local_only.csv"]:
        for r in rows(A/file):
            src=r["source"]
            assert not src.startswith("/") and ".." not in src.split("/") and ":" not in src
            value=[int(r["bytes"]),r["sha256"]]
            assert sources.setdefault(src,value)==value
            if "archive_path" in r:
                assert expected[r["archive_path"]][1]==r["archive_sha256"]
                if r["handling"]=="exact":
                    assert value==list(expected[r["archive_path"]])
    rec=obj(A/"reconciliation.json")
    study={k:v for k,v in sources.items() if not k.startswith("manuscript/")}
    assert len(study)==rec["source_files"] and sum(x[0] for x in study.values())==rec["source_bytes"]
    for name,base in [("cloud_migration/project_manifest.json","cloud_migration/project/"),
                      ("featurize/returns/r1/record/seals/20261226T210521469501Z.json","featurize/returns/r1/record/"),
                      ("context_length_scaling/results/sealed.json","context_length_scaling/results/"),
                      ("context_length_scaling/frozen.json","context_length_scaling/")]:
        p = X/name.split("/",1)[1] if name.startswith("context_") else E/name
        d = obj(p)
        items=d.get("files",d)
        assert rec["checks"][name]==dict(members=len(items),mismatches=[],sha256=digest(p))
        for k,pair in items.items():
            value=sources[base+k]
            assert (value[1] if isinstance(pair,str) else value)==pair,k
    print("Indexed source hashes agree with four historical inventories. Offline bytes were not read.")
    return sources

def crosswalk(sources):
    lock=obj(A/"dataset.json")
    assert lock["tag"]=="v1.0.0"
    for name,h in lock["manifests"].items():
        assert digest(A/name)==h
    files={r["source"]:r for r in rows(A/"assets.csv")}
    assert len(files)==25488
    assert {s:[int(r["bytes"]),r["sha256"]] for s,r in files.items() if r["origin"]!="nested"}==sources
    volumes={r["path"]:r for r in rows(A/"volumes.csv")}
    assert len(volumes)==115 and sum(int(r["bytes"]) for r in volumes.values())==16901105176
    counts=Counter()
    chunks=defaultdict(list)
    for r in rows(A/"members.csv"):
        counts[r["volume"]]+=1
        chunks[r["source"]].append(r)
    assert counts=={k:int(v["members"]) for k,v in volumes.items()} and sum(counts.values())==18193
    assert set(chunks)=={s for s,v in files.items() if v["disposition"]=="hub"}
    assert len(chunks)==len({files[s]["sha256"] for s in chunks})==18166
    for s,v in files.items():
        assert (ROOT/v["github_source"]).is_file()
        kind=v["disposition"]
        if kind=="git":
            assert digest(ROOT/v["github_copy"])==v["sha256"]
        if kind in ("hub","hub-alias"):
            canonical=v["canonical_source"]
            assert canonical in chunks and files[canonical]["sha256"]==v["sha256"]
            assert files[canonical]["bytes"]==v["bytes"]
            assert v["first_volume"]==min(chunks[canonical],key=lambda x:int(x["offset"]))["volume"]
    for s,bits in chunks.items():
        offset=0
        for r in sorted(bits,key=lambda x:int(x["offset"])):
            assert int(r["offset"])==offset
            offset+=int(r["bytes"])
        assert offset==int(files[s]["bytes"])
        if len(bits)==1:
            assert bits[0]["sha256"]==files[s]["sha256"]
    n=0
    for v in rows(A/"container_members.csv"):
        z=files[v["equivalent_source"]]
        assert v["outer"] in files and z["sha256"]==v["sha256"] and z["bytes"]==v["bytes"]
        n+=1
    assert n==39558
    print("Cross-references agree for 25,488 paths, 115 volumes and 39,558 historical members. No volume downloaded.")

def proofs():
    claims=obj(ROOT/"theory/propositions.json")
    lookup={r["id"]:r for r in claims}
    assert len(lookup)==len(claims) and len(claims)==74
    def check(i,trail):
        assert i not in trail
        for key in lookup[i]["dependencies"]:
            check(key,trail+[i])
    for i,r in lookup.items():
        check(i,[])
        for k in ["definition","assumptions","statement","locator","proof_location","verification_scope",
                  "counterexample_or_limit","overlap_risk","open_question","paper_potential"]:
            assert r[k],(i,k)
        for fn in [r["source"]]+r["numerical_records"]:
            assert (ROOT/fn).is_file(),fn
        if r["kind"]=="numbered":
            assert r["source_block"] in (ROOT/r["source"]).read_text("utf-8-sig"),i
    assert {i for i in lookup if lookup[i]["kind"]=="numbered"}=={f"P{x:02d}" for x in range(1,48)}
    base=FR/"results/causal/effects/balance/relaxed/global/proof"
    replay=FR/"audit/second-verification"
    table=obj(replay/"match.json")
    assert table["input"]==digest(base/"witness.json")
    freq=obj(base/"witness.json")["lengths"]
    assert sum(n for x,n in freq)==9500 and sum(x*n for x,n in freq)==4078929
    assert sum(((x+511)//512)*n for x,n in freq)==11460
    mapping={"certificate_check":"checked","switch_check":"switch/checked","mesh_check":"mesh/checked",
             "positive_check":"positive/checked","positive_repair":"positive/repair"}
    def normal(p):
        if p.suffix==".json":
            data=obj(p)
            data.pop("seconds",None)
            return data
        return [{k:v for k,v in r.items() if k!="seconds"} for r in rows(p)]
    for pair in table["pairs"]:
        a=base/mapping[pair["stage"]]/pair["item"]
        b=replay/pair["stage"]/pair["item"]
        assert (digest(a),digest(b))==(pair["original"],pair["replay"])
        assert normal(a)==normal(b), pair["item"]
    assert len(table["pairs"])==23
    print("Claim references and 23 original/replay file pairs checked. No proof checker was run.")

def legacy(sources):
    manuscript=next((ROOT/"theory").glob("*.pdf"))
    assert obj(FR/"audit/prior_sha256.json")["MANUSCRIPT"]==[manuscript.stat().st_size,digest(manuscript)]
    for name in ("protocol","causal_protocol","holdout_protocol"):
        for r in rows(FR/"audit"/(name+".csv")):
            assert digest(E/r["Path"])==r["Hash"].lower()
    for family in ("effects","marginal"):
        for key,h in obj(FR/"audit"/(family+"_protocol.json")).items():
            # Locked references to a path-bearing CSV point to the offline original.
            assert sources["frontier/"+key][1]==h
            if key!="audit/causal_protocol.csv":
                assert digest(FR/key)==h
    final=obj(L/"seals/20261226T210521469501Z.json")
    for key,h in final["sources"].items():
        assert any(sources.get(prefix+key,[None,None])[1]==h for prefix in ("featurize/","cloud_migration/"))
    print("Manuscript, five protocol lists and sealed source digests checked")
    prior=obj(BASE/"completed_tasks.json")
    pending=obj(BASE/"pending_tasks.json")
    prior_ids=set()
    for job in prior["tasks"]:
        assert sources["cloud_migration/project/frontier/"+job["path"]]==[job["bytes"],job["sha256"]]
        prior_ids.add(job["id"])
    assert len(prior_ids)==len(prior["tasks"])==2297
    plan=pending["tune_jobs"]+obj(L/"confirm_jobs.json")
    planned={x["id"]:x for x in plan}
    assert len(planned)==len(plan)==1453 and not prior_ids.intersection(planned)
    results={}
    for item in lines(ROOT/"results/legacy_receipts.jsonl"):
        r=item["receipt"]
        j=r["row"]
        key=j["id"]
        assert j==planned[key] and key not in results, key
        assert sources["featurize/returns/r1/record/new/frontier/"+j["path"]]==[r["size"],r["sha"]]
        results[key]=r["sha"]
    assert results=={r["id"]:r["sha256"] for r in rows(E/"featurize/audits/final-20261226T210556184535Z/gpu_fits.csv")}
    assert set(planned)==set(results)
    groups=defaultdict(set)
    for j in plan:
        if j["stage"]=="confirm":
            groups[j["kind"],j["family"]].add(j["seed"])
    assert len(groups)==17 and len(set(map(frozenset,groups.values())))==1 and len(next(iter(groups.values())))==24
    early=E/"gradient_test"
    counts=[len(list(p.glob("*.csv"))) for p in (early/"results/runs",early/"multifidelity/results/runs",
                                                 early/"multifidelity/results/strong",early/"multifidelity/results/replicate")]
    assert counts==[30,90,6,6],counts
    for stage,n in (("strong",30),("replicate",24)):
        pairs={(row["method"],row["seed"]) for path in (early/"multifidelity/results"/stage).glob("*.csv") for row in rows(path)}
        assert len(pairs)==n, pairs
    print("Earlier CPU series 30 plus 90+30+24 runs")
    print("Pre-migration 2297, development 1045, confirmation 408, matching IDs and receipt hashes")

def context():
    protocol=digest(X/"frozen.json")
    check=obj(F/"checks.json")
    seal=obj(X/"results/sealed.json")
    returned=obj(X/"analysis/receipt_audit.json")
    assert check["frozen"]==protocol==seal["protocol"]
    assert digest(X/"results/sealed.json")==returned["seal"]==check["seal"]
    assert returned["matching"]==len(seal["files"])+1==8154 and not returned["active_delivery_errors"]
    jobs={}; designs={}; choices={}
    for length in SIZES:
        d,s,c=[obj(X/"results"/k/f"{length}.json") for k in ("design","selection","complete")]
        assert d["protocol"]==c["protocol"]==protocol
        assert c["choice"]==digest(X/"results/selection"/f"{length}.json")
        assert c["design"]==s["base"]==digest(X/"results/design"/f"{length}.json")
        assert d["n"]==len(d["test"])==(12 if length==16384 else 24)
        assert not set(d["dev"])&set(d["test"])
        assert len(d["arms"])==11 and len(d["cells"])==4 and len(d["dev"])==2
        assert not set(jobs)&set(c["jobs"])
        jobs.update(c["jobs"]); designs[str(length)]=d; choices[str(length)]=s
    seen=set();counts=Counter()
    for item in lines(ROOT/"results/context_receipts.jsonl"):
        r=item["receipt"]; j=r["job"]; stage,dom,length=j[:3]
        name=item["source"].split("results/fits/")[1][:-5]
        assert name not in seen and r["h"]==jobs[name] and r["protocol"]==protocol
        assert seal["files"]["fits/"+name+".npz"]==[r["n"],r["h"]]
        if stage!="grad":
            a,config,seed=j[3:]
            assert seed in designs[str(length)][stage]
            if stage=="test":
                assert choices[str(length)]["pick"][dom][a]==config
            else:
                assert choices[str(length)]["dev_hashes"][name]==r["h"]
        counts[stage]+=1
        seen.add(name)
    assert seen==set(jobs) and counts==dict(dev=1056,test=2904,grad=24)
    print("Context job locks, receipts and archived digests",dict(counts))
    return designs,choices

@cache
def critical(n):
    # Independently integrate the incomplete beta power series for small two-sided tails.
    a=(n-1)/2
    def tail(t):
        x=(n-1)/(n-1+t*t)
        total=term=1.0
        for j in range(1,300):
            term*=x*(j-.5)/j*(a+j-1)/(a+j)
            total+=term
            if term<1e-17:break
        return total*math.exp(a*math.log(x)-math.log(a)+math.lgamma(a+.5)-math.lgamma(a)-math.lgamma(.5))
    lo,hi=3.,100.
    for _ in range(60):
        mid=(lo+hi)/2
        if tail(mid)>.04/(2*6*11*10*9):
            lo=mid
        else:
            hi=mid
    return hi

def band(values):
    avg=statistics.fmean(values)
    half=critical(len(values))*statistics.stdev(values)/math.sqrt(len(values))
    return [avg-half,avg,avg+half]

def comparison(designs,choices):
    grouped=defaultdict(dict)
    for row in rows(F/"seeds.csv"):
        key=tuple(row[k] for k in ("domain","L","arm","tag"))
        d,length,a,tag=key
        assert int(row["cell"])==choices[length]["pick"][d][a]
        seed=int(row["seed"])
        assert seed not in grouped[key]
        grouped[key][seed]=row
    points=defaultdict(list)
    all_points=list(rows(F/"points.csv"))
    assert len(grouped)==len(all_points)==1320
    for row in all_points:
        dom,length,a,tag=(row[k] for k in ("domain","L","arm","tag"))
        group=grouped[dom,length,a,tag]
        ref=choices[length]["reference"][dom]
        assert ref==row["reference"] and ref!="joint"
        anchor=grouped[dom,length,ref,"F100"]
        seeds=designs[length]["test"]
        assert set(group)==set(anchor)==set(seeds) and len(seeds)==int(row["n"])
        if tag not in GRID:continue
        points[dom,length].append(row)
        vals=[[],[],[]]
        for key in QUANTITIES:
            if key=="query_ce" and dom=="book":continue
            delta=[float(group[i][key])-float(anchor[i][key]) for i in seeds]
            for k,(suffix,value) in enumerate(zip(("_lo","","_hi"),band(delta))):
                loss=-math.expm1(-value) if key=="negative_log_accuracy" else math.expm1(value)
                approx(row["loss_"+key+suffix],loss)
                vals[k].append(loss)
        for k,suffix in enumerate(("_lo","","_hi")):
            approx(row["D"+suffix],max(vals[k]))
        for cost in COSTS:
            for suffix,v in zip(("_lo","","_hi"),band([float(group[i][cost]) for i in seeds])):
                approx(row[cost+suffix],v)
    tally=defaultdict(Counter)
    coverage=set()
    for row in rows(F/"savings.csv"):
        dom,length,unit,margin=(row[k] for k in ("domain","L","cost","margin"))
        coverage.add((dom,length,unit,float(margin)))
        assert len(points[dom,length])==88
        minima={}
        for which in ("joint","baseline"):
            for suffix in ("_lo","","_hi"):
                pool=[v for v in points[dom,length] if (v["arm"]=="joint")== (which=="joint")
                      and float(v["D"+suffix])<=float(margin)]
                best=min((float(v[unit+suffix]) for v in pool),default=None)
                minima[which+suffix]=best
                approx(row[which+suffix],best)
                if suffix=="" and best is not None:
                    assert any(float(v[unit])==best and (v["arm"],v["tag"])==
                               (row[which+"_arm"],row[which+"_tag"]) for v in pool)
        saving={}
        for label,top,bottom in [("S_lo","joint_hi","baseline_lo"),("S","joint","baseline"),("S_hi","joint_lo","baseline_hi")]:
            a,b=minima[top],minima[bottom]
            saving[label]=None if a is None or not b else 1-a/b
            approx(row[label],saving[label])
        s,lo,hi=saving["S"],saving["S_lo"],saving["S_hi"]
        outcome=("certified_saving" if lo is not None and lo>0 else "certified_loss" if hi is not None and hi<0
                 else "no_joint_point" if s is None else "inconclusive")
        assert row["status"]==outcome
        tally[unit][outcome]+=1
        tally[unit]["missing" if s is None else ("negative" if s<0 else "tie" if s==0 else "positive")]+=1
    assert len(coverage)==192 and set(tally)==set(COSTS)
    for unit in COSTS:
        assert tally[unit]["missing"]==23 and tally[unit]["negative"]==(15 if unit=="budget" else 25)
        assert tally[unit]["tie"]==(10 if unit=="budget" else 0)
        assert tally[unit]["certified_saving"]==0
        print(unit,dict(tally[unit]))
    tests=sorted(rows(F/"interaction.csv"),key=lambda r:float(r["p"]))
    assert len(tests)==32
    top=0.
    for j,r in enumerate(tests):
        top=max(top,min(1,(32-j)*float(r["p"])))
        approx(r["holm"],top)
        assert (top<=.01)==(r["reject"]=="True")
    print("Reconstructed paired bands on the compute grid, 192 saving rows, and Holm adjustment for 32 supplied p-values")

if __name__=="__main__":
    sources=integrity()
    crosswalk(sources)
    proofs()
    legacy(sources)
    comparison(*context())
    print("PASS. This checks the archived summaries and records, not independent raw-data replication.")
