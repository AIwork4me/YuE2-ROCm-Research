#!/usr/bin/env python3
"""RC7.3-C: corrected paired percentile bootstrap; does not overwrite RC7.2/B."""
import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path

def percentile(values, q):
    if not values or not 0 <= q <= 1:
        raise ValueError("invalid percentile")
    i = (len(values) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return values[lo] + (i - lo) * (values[hi] - values[lo])

def bootstrap_ci(deltas, n_boot=10000, seed=20261202):
    d = list(deltas)
    if not d or not all(math.isfinite(x) for x in d) or n_boot < 100:
        raise ValueError("invalid paired data or bootstrap count")
    rng = random.Random(seed)
    n = len(d)
    boots = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(n_boot))
    return {"mean_delta": statistics.mean(d), "ci95": [percentile(boots, .025), percentile(boots, .975)],
            "historical_asymmetric_interval_replay": [boots[49], boots[9750]] if n_boot == 10000 else None,
            "n_pairs": n, "n_boot": n_boot, "seed": seed, "quantiles": [.025, .975]}

def load_selected(path):
    ids = [x["id"] for x in json.loads(path.read_text())["candidates"]]
    if len(ids) != 192 or len(set(ids)) != 192 or {x.split("_")[1] for x in ids} != {f"{i:03d}" for i in range(192)}:
        raise ValueError("expected one selected ID per prompt")
    return sorted(ids)

def q3o_scores(root, ids):
    scores = {}
    for cid in ids:
        score = float(json.loads((root / "receipts" / cid / "q3o.json").read_text())["q3o"]["overall_0_5"])
        if not math.isfinite(score) or not 0 <= score <= 5:
            raise ValueError("Q3O out of bounds")
        scores[cid] = score
    return scores

def unique_rows(rows, field):
    result = {}
    for row in rows:
        cid = row["id"]
        if cid in result:
            raise ValueError("duplicate candidate")
        v = float(row[field])
        if not math.isfinite(v) or v < 0:
            raise ValueError("invalid PER")
        result[cid] = v
    return result

def per_deltas(a, b):
    if set(a) != set(b) or len(a) != 384:
        raise ValueError("expected identical 384 candidate IDs across campaigns")
    d = []
    for p in range(192):
        ids = [c for c in a if c.startswith(f"wsb_{p:03d}_")]
        if len(ids) != 2:
            raise ValueError("expected two candidates per prompt")
        d.append(min(a[c] for c in ids) - min(b[c] for c in ids))
    return d

def calculate(manifest, legacy, corrected, per_a, per_b):
    ids = load_selected(manifest)
    a, b = q3o_scores(legacy, ids), q3o_scores(corrected, ids)
    q = bootstrap_ci([b[i]-a[i] for i in ids])
    q.update(legacy_mean=statistics.mean(a.values()), corrected_mean=statistics.mean(b.values()),
             flips={"up":sum(b[i]>a[i] for i in ids),"down":sum(b[i]<a[i] for i in ids),"unchanged":sum(b[i]==a[i] for i in ids)})
    with per_a.open() as f:
        pa = unique_rows(csv.DictReader(f), "per_corrected_vllm")
    with per_b.open() as f:
        pb = unique_rows((json.loads(l) for l in f if l.strip()), "per")
    p = bootstrap_ci(per_deltas(pa, pb))
    p["direction"] = "RC5.1 minus RC7.1; positive = RC7.1 lower PER (better); units = fraction, not percentage points"
    # Reject wrong campaign inputs. This is a consistency check, not proof of audio identity.
    if round(q["legacy_mean"],6)!=4.363322 or round(q["corrected_mean"],6)!=4.699324 or q["flips"]!={"up":73,"down":14,"unchanged":105} or round(q["mean_delta"],6)!=0.336001 or round(p["mean_delta"],6)!=-0.001223:
        raise ValueError("input scores do not reproduce frozen aggregates")
    for result, expected in [(q,[.188308,.460358]),(p,[-.021009,.010002])]:
        if [round(x,6) for x in result["historical_asymmetric_interval_replay"]] != expected:
            raise ValueError("historical bootstrap did not replay; inspect receipt identity/order")
    return {"schema":"rc73c/paired_statistics/1","scope":"same-audio Q3O and cross-campaign PER, no CUDA equivalence or non-inferiority claim",
            "q3o":q,"per":p,"input_identity":"requires separate frozen manifest verification on licensed source host"}

def main():
    p=argparse.ArgumentParser()
    for name in ("manifest","legacy","corrected","per-a","per-b","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    result=calculate(a.manifest,a.legacy,a.corrected,a.per_a,a.per_b)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
