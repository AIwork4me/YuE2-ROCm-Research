#!/usr/bin/env python3
"""Build a planned, unscored A/B WildSongBench roster. No lyrics are exported."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

MANIFEST = "859e5225d319912efb64d587d1d5eb6cf0abc9fb162cc3d5f02d1688cff2edc0"

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def check_manifest(path):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST, "wrong manifest bytes")
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    require(len(rows) == 192, "expected 192 prompts")
    for i, row in enumerate(rows):
        require(row["prompt_index"] == i, f"index mismatch at {i}")
        require(row["candidate_ar_seeds"][:2] == [831001+i, 831019+i],
                f"seed mismatch at {i}")

def roster():
    ranks = sorted(range(192), key=lambda i:
                   hashlib.sha256(f"yue2-int8-1.1-wsb-{i}".encode()).digest())
    out = []
    for k in range(12):
        ids = ranks[16*k:16*(k+1)]
        for arm in ("AB" if k % 2 == 0 else "BA"):
            for i in ids:
                for j, seed in enumerate((831001+i, 831019+i)):
                    pair = f"p{i:03d}_c{j}"
                    out.append((len(out)+1, k+1, arm, i, j, seed, pair, arm+"_"+pair))
    return out

def validate(data):
    require(len(data) == 768, "count")
    require(len({x[-1] for x in data}) == 768, "duplicate slot")
    require({(a,i,j) for _,_,a,i,j,*_ in data} ==
            {(a,i,j) for a in "AB" for i in range(192) for j in (0,1)}, "coverage")
    for n, (ordinal,b,a,i,j,s,p,sid) in enumerate(data):
        require(ordinal == n+1 and b == 1+n//64, "order")
        require(s == (831001,831019)[j]+i and p == f"p{i:03d}_c{j}", "pair/seed")
        require(sid == a+"_"+p, "slot id")
    for k in range(12):
        block = data[k*64:k*64+64]
        require("".join(x[2] for x in block) ==
                ("A"*32+"B"*32 if k%2 == 0 else "B"*32+"A"*32), "arm order")
        require([x[6] for x in block[:32]] == [x[6] for x in block[32:]], "pair order")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    planned = roster()
    validate(planned)
    if args.self_test:
        for bad in (planned[:-1], planned[:-1]+planned[:1],
                    [planned[0][:5]+(-1,)+planned[0][6:]]+planned[1:]):
            try:
                validate(bad)
            except ValueError:
                continue
            raise RuntimeError("negative test failed")
        print("PLAN SELF-TEST PASS: 768 slots, 384 pairs, 12 blocks. No experiment executed.")
    else:
        if not args.manifest:
            ap.error("--manifest is required for generating the formal plan")
        check_manifest(args.manifest)
        w = csv.writer(sys.stdout, lineterminator="\n")
        w.writerow(("ordinal","block","arm","prompt_index","candidate_index",
                    "seed","pair_id","slot_id"))
        w.writerows(planned)
