#!/usr/bin/env python3
"""RC7.3-C conservative governance ledger; historical evidence is not fresh PASS."""
import argparse
import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
LOCK=REPO/"reports/w7900_rc7_3_c/C00_FROZEN_GIT_EVIDENCE.json"
BASELINE="59c349d8fde27bc715b280fcd18a43b1061a3783"
HIST="reports/w7900_rc7_3_b/B10_RECONCILED_GATE_LEDGER.json"
API="https://api.github.com/repos/AIwork4me/YuE2-ROCm-Research"
REQUIRED_JOBS={"cpu","q3o-moe-cpu-numerics"}
def git_blob(path):
    if not path.is_file() or path.is_symlink():
        return None
    data=path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()

def verify_lock(root, lock):
    if lock.get("baseline")!=BASELINE:
        raise ValueError("wrong baseline")
    # Trust the baseline git object, not a mutable local manifest alone.
    for path, sha in lock["blobs"].items():
        actual=subprocess.run(["git","rev-parse",BASELINE+":"+path],cwd=REPO,check=True,capture_output=True,text=True).stdout.strip()
        if actual!=sha:
            raise ValueError("lock disagrees with frozen Git tree: "+path)
    return {p:git_blob(root/p)==sha for p,sha in lock["blobs"].items()}

def ci_check(head, get_json):
    if not re.fullmatch("[0-9a-f]{40}",head):
        return "PENDING"
    runs=get_json(API+"/actions/runs?head_sha="+head+"&per_page=100")["workflow_runs"]
    relevant=[r for r in runs if r.get("head_sha")==head and r.get("path","").split("@")[0]==".github/workflows/ci.yml" and r.get("event") in {"push","pull_request"}]
    if not relevant:
        return "PENDING"
    run=max(relevant,key=lambda x:x["id"])
    if run.get("status")!="completed":
        return "PENDING"
    jobs=get_json(API+"/actions/runs/"+str(run["id"])+"/jobs?filter=latest&per_page=100")["jobs"]
    if run.get("conclusion")!="success":
        return "FAIL"
    selected=[j for j in jobs if j.get("name") in REQUIRED_JOBS]
    if len(selected)!=len(REQUIRED_JOBS) or {j["name"] for j in selected}!=REQUIRED_JOBS:
        return "FAIL"
    if any(j.get("head_sha")!=head or j.get("run_id")!=run["id"] or j.get("status")!="completed" or j.get("conclusion")!="success" for j in selected):
        return "FAIL"
    return "PASS"

def live_json(url):
    req=urllib.request.Request(url,headers={"Accept":"application/vnd.github+json","User-Agent":"rc73c-governance"})
    with urllib.request.urlopen(req,timeout=15) as response:
        if not response.geturl().startswith(API+"/"):
            raise ValueError("unexpected API redirect")
        return json.load(response)

def decide(rows):
    # Strict release policy: no implicit waiver of any unverified gate.
    # A separately authorized, authenticated scope policy is future work.
    required={f"G{i:02d}" for i in range(1,57)}
    blockers=sorted((required-set(rows)) | {g for g in required & set(rows) if rows[g].get("status")!="PASS"})
    return {"status":"BLOCKED" if blockers else "READY","blocking_gates":blockers}

def build(root, head, live=False):
    lock=json.loads(LOCK.read_text())
    checks=verify_lock(root,lock)
    if not checks[HIST]:
        raise ValueError("historical ledger missing or altered")
    old=json.loads((root/HIST).read_text())["gates"]
    rows={}
    for n in range(1,57):
        gid=f"G{n:02d}"
        row=old[gid]
        source_paths=lock["gate_files"].get(gid[1:],[])
        status=row["status"]
        if status in {"PASS","PASS_WITH_FINDINGS"}:
            status=("HISTORICAL_ATTESTED" if source_paths and all(checks[p] for p in source_paths)
                    else "BLOCKED_EVIDENCE")
        rows[gid]={"status":status,"historical_status":row["status"],"requirement":row["requirement"],"pinned_evidence":source_paths}
    rows["G35"]["status"]="BLOCKED_CORRECTED_STATISTICS"
    for gid in ("G49","G50"):
        rows[gid]["status"]="BLOCKED_RIGHTS_CLEARANCE"
    for gid in ("G53","G54","G55"):
        # Local JSON and URL-shaped fields cannot authorize a release.
        rows[gid]["status"]="PENDING_AUTHENTICATED_EXTERNAL_APPROVAL"
    try:
        rows["G56"]["status"]=ci_check(head,live_json) if live else "PENDING"
    except (OSError,ValueError,KeyError,TypeError):
        rows["G56"]["status"]="PENDING"
    if not all(checks.values()):
        rows["G01"]["status"]="BLOCKED_EVIDENCE"
    overall=decide(rows)
    overall["scope_approval"]="NOT_AUTHENTICATED; duration exclusion not authorized by this tool"
    return {"schema":"rc73c/governance/1","baseline":BASELINE,"candidate_head":head,"checks":checks,"gates":rows,"G57":overall}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=REPO)
    p.add_argument("--live-ci",action="store_true")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
    result=build(a.root,head,a.live_ci)
    if a.out:
        with a.out.open("x") as f:
            json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
    return 0 if result["G57"]["status"]=="READY" else 1
if __name__=="__main__":
    raise SystemExit(main())
