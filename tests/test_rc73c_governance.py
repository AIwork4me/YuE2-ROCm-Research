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

def test_empty_or_incomplete_ledger_never_ready():
    assert G.decide({})["status"]=="BLOCKED"
    all_pass={f"G{i:02d}":{"status":"PASS"} for i in range(1,57)}
    assert G.decide(all_pass)["status"]=="READY"
    for gid in all_pass:
        reduced={k:v for k,v in all_pass.items() if k!=gid}
        assert gid in G.decide(reduced)["blocking_gates"]

def test_each_pinned_gate_rejects_missing_or_modified_evidence(tmp_path):
    import shutil
    lock=json.loads(G.LOCK.read_text())
    for path in lock["blobs"]:
        dest=tmp_path/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(G.REPO/path,dest)
    for gate, paths in lock["gate_files"].items():
        if gate in {"49","50","53","54","55","56"}:
            continue
        path=tmp_path/paths[0]
        original=path.read_bytes()
        for tampered in (None,b"{}"):
            if tampered is None:
                path.unlink()
            else:
                path.write_bytes(tampered)
            result=G.build(tmp_path,G.BASELINE)
            assert result["gates"]["G"+gate]["status"]=="BLOCKED_EVIDENCE"
            assert result["G57"]["status"]=="BLOCKED"
            path.write_bytes(original)
