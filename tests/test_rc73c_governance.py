import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import rc73c_statistics as S
import rc73c_governance as G

def test_percentile():
    x=list(range(10000))
    assert S.percentile(x,.025)==pytest.approx(249.975)
    assert S.percentile(x,.975)==pytest.approx(9749.025)
    assert S.bootstrap_ci([2]*192,n_boot=100)["ci95"]==[2,2]

def test_per_direction():
    a={f"wsb_{i:03d}_r{j}":.2 for i in range(192) for j in range(2)}
    b={k:.1 for k in a}
    assert S.per_deltas(a,b)==pytest.approx([.1]*192)
    b.pop(next(iter(b)))
    with pytest.raises(ValueError): S.per_deltas(a,b)

@pytest.mark.parametrize("d",[[],[float("nan")],[float("inf")]])
def test_bad_data(d):
    with pytest.raises(ValueError): S.bootstrap_ci(d)

def test_duplicate_per():
    with pytest.raises(ValueError): S.unique_rows([{"id":"a","per":.1}]*2,"per")

def test_frozen_manifest_baseline():
    x=G.build(G.REPO,G.BASELINE)
    assert all(x["checks"].values())
    assert x["G57"]["status"]=="BLOCKED"
    assert x["gates"]["G35"]["status"]=="BLOCKED_CORRECTED_STATISTICS"
    assert x["gates"]["G50"]["status"]=="BLOCKED_RIGHTS_CLEARANCE"
    assert x["gates"]["G38"]["status"]=="HISTORICAL_ATTESTED"

def test_blob_mutation(tmp_path):
    p=tmp_path/"x"
    p.write_bytes(b"hello\n")
    assert G.git_blob(p)=="ce013625030ba8dba906f756967f9e9ca394464a"
    p.write_bytes(b"hello!")
    assert G.git_blob(p)!="ce013625030ba8dba906f756967f9e9ca394464a"
    p.unlink()
    assert G.git_blob(p) is None

@pytest.mark.parametrize("status",["FAIL","PENDING","NOT_RUN","PARTIAL","HISTORICAL_ATTESTED","BLOCKED_RIGHTS_CLEARANCE"])
def test_missing_mandatory_never_ready(status):
    assert G.decide({"G01":{"status":"PASS"},"G02":{"status":status}})["status"]=="BLOCKED"

def test_ci_contract():
    h="a"*40
    run={"id":7,"head_sha":h,"path":".github/workflows/ci.yml","event":"push","status":"completed","conclusion":"success"}
    jobs=[{"name":n,"head_sha":h,"run_id":7,"status":"completed","conclusion":"success"} for n in sorted(G.REQUIRED_JOBS)]
    def getter(url):
        return {"jobs":jobs} if "/jobs?" in url else {"workflow_runs":[run]}
    assert G.ci_check(h,getter)=="PASS"
    missing=jobs.pop()
    assert G.ci_check(h,getter)=="FAIL"
    jobs.append(missing)
    jobs[0]["head_sha"]="b"*40
    assert G.ci_check(h,getter)=="FAIL"
    jobs[0]["head_sha"]=h
    run["head_sha"]="b"*40
    assert G.ci_check(h,getter)=="PENDING"
