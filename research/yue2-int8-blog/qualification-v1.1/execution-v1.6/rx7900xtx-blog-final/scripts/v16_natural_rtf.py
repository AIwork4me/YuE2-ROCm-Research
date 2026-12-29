#!/usr/bin/env python3
"""Exploratory natural-song RTF. Reuse F07's primary paired prompt draws."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "analysis" / "f07_v16"
RAW = BASE / "V16_F07_RAW.jsonl"
CI = BASE / "V16_F07_CI.json"
ARMS = ("R_legacy", "B")


def paired(rows):
    if len(rows) != 152 or any(r["status"] != "success" or r["int8_enabled"] is not True
                               or r["quant_dispatch_proof_ok"] is not True for r in rows):
        raise ValueError("Incomplete campaign or unverified dispatch")
    pairs = defaultdict(dict)
    for row in rows:
        if row["group"] != "natural":
            continue
        slot, arm = row["pair_id"], row["arm"]
        if arm not in ARMS or arm in pairs[slot]:
            raise ValueError("Unexpected or duplicate arm")
        pairs[slot][arm] = row
    clusters = defaultdict(dict)
    hashes = {}
    for arms in pairs.values():
        if set(arms) != set(ARMS):
            raise ValueError("Incomplete pair")
        r, b = [arms[a] for a in ARMS]
        if any(r[k] != b[k] for k in ("prompt_index", "prompt_sha256", "seed", "language")):
            raise ValueError("Mismatched pair")
        key, seed = int(r["prompt_index"]), r["seed"]
        if hashes.setdefault(key, r["prompt_sha256"]) != r["prompt_sha256"] or seed in clusters[key]:
            raise ValueError("Inconsistent prompt or duplicate seed")
        values = np.array([a[k] for a in (r, b) for k in ("client_wall_s", "audio_seconds")], float)
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError("Invalid wall time or audio duration")
        clusters[key][seed] = values
    if len(set(hashes.values())) != 12 or len(clusters) != 12 or any(len(c) != 2 for c in clusters.values()):
        raise ValueError("Expected 12 prompts with 2 seeds each")
    ids = sorted(clusters)
    return ids, np.stack([sum(clusters[key].values()) for key in ids])


def stats(values):
    rw, ra, bw, ba = values.T
    r, b = rw / ra, bw / ba
    return dict(elapsed_ratio=rw / bw, rtf_R=r, rtf_B=b, rtf_ratio=r / b,
                rtf_reduction=1 - b / r, rtf_difference=r - b, audio_change=ba / ra - 1)


def compute():
    ids, a = paired([json.loads(line) for line in RAW.read_text().splitlines()])
    rng = np.random.default_rng(np.random.SeedSequence(160726).spawn(18)[12])
    idx = rng.integers(len(a), size=(20000, len(a)))
    samples = stats(a[idx].sum(1))
    point = stats(a.sum(0))
    metrics = {k: {"estimate": round(float(v), 10),
                   "ci95": np.percentile(samples[k], [2.5, 97.5]).round(10).tolist()}
               for k, v in point.items()}
    prior = json.loads(CI.read_text())["groups"]["natural"]
    if (abs(point["elapsed_ratio"] - prior["speedup_ratio_of_sums"]) > 5e-7
            or not np.allclose(metrics["elapsed_ratio"]["ci95"],
                               prior["primary_prompt_clustered"]["ci95_ratio_of_sums"], atol=1e-9, rtol=0)):
        raise ValueError("Pre-registered elapsed-time result did not replicate")
    per = stats(a)
    loo = stats(a.sum(0) - a)["rtf_ratio"]
    columns = ["R_wall_s", "R_audio_s", "B_wall_s", "B_audio_s"]
    result = dict(scope="exploratory post hoc, no gate changes", primary="elapsed_ratio",
                  primary_verdict="INCONCLUSIVE", comparator="R_legacy / B (both INT8)",
                  prompts=len(ids), pairs=24, seeds_per_prompt=2,
                  bootstrap="20000 paired prompt clusters, percentile 95%, F07 child 12 of 18, seed 160726",
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (RAW, CI)},
                  sums=dict(zip(columns, a.sum(0).round(6).tolist())), metrics=metrics,
                  prompts_lower_B_rtf=int((per["rtf_ratio"] > 1).sum()),
                  leave_one_prompt_out_ratio_range=[round(float(v), 10) for v in (loo.min(), loo.max())])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["prompt_index", *columns, *per, "ratio_excluding_prompt"])
    for i, key in enumerate(ids):
        w.writerow([key, *a[i].round(6), *(round(float(vals[i]), 10) for vals in per.values()), round(float(loo[i]), 10)])
    return {"NATURAL_RTF.json": json.dumps(result, indent=2, allow_nan=False) + "\n",
            "NATURAL_RTF_BY_PROMPT.csv": buf.getvalue()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare both outputs without writing")
    args = parser.parse_args()
    for name, output in compute().items():
        path = BASE / name
        if args.check:
            if output != path.read_text():
                raise SystemExit("Mismatch in " + name)
        else:
            path.write_text(output)
    print("Natural RTF and primary CI verified")
