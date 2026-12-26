#!/usr/bin/env python3
"""F04: build INT8_LAYER_ERROR.csv (165 modules) + per-layer summary from diag1."""
import csv
import json
from collections import defaultdict
from pathlib import Path

E = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification")
rows = [json.loads(l) for l in (E / "analysis" / "f04" / "per_activation.jsonl").open()]
mods = defaultdict(list)
for r in rows:
    mods[r["key"]].append(r)

out = []
for key, rs in mods.items():
    r0 = rs[0]
    worst = max(rs, key=lambda z: z["dequant_relative_l2"])
    out.append({
        "layer": r0["layer"], "alias": r0["alias"], "key": key, "K": r0["K"],
        "calls": len(rs), "codes": sum(r["codes"] for r in rs),
        "mismatches": sum(r["mismatch"] for r in rs),
        "code_agreement": 1.0 - sum(r["mismatch"] for r in rs) / sum(r["codes"] for r in rs),
        "calls_with_mismatch": sum(1 for r in rs if r["mismatch"] > 0),
        "code_max_abs_diff": max(r["code_max_abs_diff"] for r in rs),
        "scale_max_rel_diff": max(r["scale_max_rel_diff"] for r in rs),
        "dequant_relative_l2_max": worst["dequant_relative_l2"],
        "rot_bf16_diff": sum(r["rot_bf16_diff"] for r in rs),
        "amax_diff_blocks": sum(r["amax_diff_blocks"] for r in rs),
        "mismatch_rot": sum(r["mismatch_rot"] for r in rs),
        "mismatch_scale_only": sum(r["mismatch_scale_only"] for r in rs),
        "mismatch_other": sum(r["mismatch_other"] for r in rs),
        "sim_c1_exact_rot_truediv_mismatch": sum(r["sim_c1_mismatch"] for r in rs),
        "sim_c2_exact_rot_oldscale_mismatch": sum(r["sim_c2_mismatch"] for r in rs),
        "sim_c3_exact_rot_truediv_mismatch": sum(r["sim_c3_mismatch"] for r in rs),
        "sim_c4_kernelrot_refscale_mismatch": sum(r["sim_c4_mismatch"] for r in rs),
        "exact_vs_ref_bf16_diff": sum(r["exact_vs_ref_diff"] for r in rs),
        "exact_vs_kernel_bf16_diff": sum(r["exact_vs_kernel_diff"] for r in rs),
        "worst_seq": worst["seq"], "worst_phase": worst["phase"],
    })
out.sort(key=lambda z: (z["layer"], z["alias"]))
cols = list(out[0].keys())
with (E / "INT8_LAYER_ERROR.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(out)

# per layer and per alias rollups
import statistics
lay = defaultdict(lambda: {"calls": 0, "codes": 0, "mismatch": 0, "deq": 0.0, "scale": 0.0})
for r in out:
    a = lay[r["layer"]]
    a["calls"] += r["calls"]; a["codes"] += r["codes"]; a["mismatch"] += r["mismatches"]
    a["deq"] = max(a["deq"], r["dequant_relative_l2_max"]); a["scale"] = max(a["scale"], r["scale_max_rel_diff"])
with (E / "analysis" / "f04" / "layer_rollup.csv").open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["layer", "calls", "codes", "mismatch", "code_agreement", "dequant_relative_l2_max", "scale_max_rel_diff"])
    for k in sorted(lay):
        a = lay[k]; w.writerow([k, a["calls"], a["codes"], a["mismatch"], 1 - a["mismatch"] / a["codes"], a["deq"], a["scale"]])
print("wrote INT8_LAYER_ERROR.csv rows", len(out), "sum mismatch", sum(r["mismatches"] for r in out))
print("modules with mismatches", sum(1 for r in out if r["mismatches"] > 0), "of", len(out))
