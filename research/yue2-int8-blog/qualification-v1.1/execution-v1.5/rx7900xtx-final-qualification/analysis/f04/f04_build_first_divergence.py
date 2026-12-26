#!/usr/bin/env python3
"""Build E/INT8_FIRST_DIVERGENCE.json from the saved first-divergence record."""
import json, math
from pathlib import Path
import numpy as np
import torch

E = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification")
A = E / "analysis" / "f04"
raw = json.loads((A / "first_divergence_raw.json").read_text())
rows = [json.loads(l) for l in (A / "per_activation.jsonl").open()]

# exact fp64 rotation for the block (CPU, deterministic)
u = np.load(A / "first_divergence_input.npy").astype(np.uint16)
xb = torch.from_numpy(u.view(np.int16)).view(torch.bfloat16).reshape(1, -1)
h = torch.ones((1, 1), dtype=torch.float32)
while h.shape[0] < 128:
    h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
h = (h / math.sqrt(128)).to(torch.bfloat16)
ex = (xb.double().view(1, -1, 128) @ h.double()).reshape(1, -1)
i = raw["flat_index"]; b = raw["block_index"]
exv = float(ex[0, i]); exb = float(ex[0, i].to(torch.bfloat16))
scale = raw["reference"]["scale"]
q_ex = float(torch.round(torch.tensor(exv / scale)).item())

# first scale-only divergence (different, earlier mechanism instance)
sc_rows = [r for r in rows if r["mismatch_scale_only"] > 0]
first_scale = min(sc_rows, key=lambda r: r["seq"]) if sc_rows else None
rot_rows = [r for r in rows if r["mismatch_rot"] > 0]
first_rot = min(rot_rows, key=lambda r: r["seq"]) if rot_rows else None

doc = {
    "schema": "yue2-qual-v15-int8-first-divergence/1",
    "generated_utc": "2026-12-27T06:20:00+08:00",
    "definition": "first captured real decode activation (capture order) where the old v1.4 Python reference int8 code differs from the fused B0 HIP kernel code (same input vector).",
    "capture_context": {
        "trajectory": "/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0",
        "trajectory_role": "v1.4 formal B generation candidate B_p187_c0 (abc[:8], transition, semantic[:4]); 2310 real decode linear calls, 165 modules",
        "capture_seq": raw["capture_seq"], "key": raw["key"], "layer": raw["layer"],
        "alias": raw["alias"], "phase": raw["phase"], "K": raw["K"],
        "flat_index": raw["flat_index"], "block_index": raw["block_index"],
        "offset_in_block": raw["offset_in_block"],
        "block_size": 128,
    },
    "input": {
        "shape": [1, raw["K"]], "dtype": "bfloat16",
        "K": raw["K"],
        "bf16_u16_bits": raw["x_bf16_u16"],
        "npy_file": "analysis/f04/first_divergence_input.npy",
        "block_npy_file": "analysis/f04/first_divergence_block.npy",
        "block_bf16_u16": [int(v) for v in u[b * 128:(b + 1) * 128].tolist()],
    },
    "old_reference_v14": {
        "rotation": "torch bf16 matmul (x.view(1,48,128) @ h_bf16); fp32 accumulation; result bf16",
        "rot_bf16_at_index": raw["reference"]["rot_bf16"],
        "scale": raw["reference"]["scale"], "amax": raw["reference"]["amax"],
        "code": raw["reference"]["code"],
        "quotient_rot_over_scale": raw["reference"]["rot_bf16"] / scale,
    },
    "fused_kernel_B0": {
        "rotation": "fp32 butterfly (7 stages) then * hcoeff(bf16 1/sqrt128) then RNE bf16",
        "rot_f32_pre_bf16_at_index": raw["fused"]["rot_f32_pre_bf16"],
        "rot_bf16_at_index": raw["fused"]["rot_bf16"],
        "scale": raw["fused"]["scale"], "amax": raw["fused"]["amax"],
        "code": raw["fused"]["code"],
        "quotient_rot_over_scale": raw["fused"]["rot_bf16"] / scale,
    },
    "exact_fp64": {
        "rot_fp64_at_index": exv,
        "rounded_to_bf16": exb,
        "codes": "exact rotation value = -0.09008789955987595; bf16 RNE = -0.09033203125 (= fused value, NOT old reference -0.08984375)",
        "quotient": exv / scale,
        "round_code": q_ex,
    },
    "classification": {
        "mechanism": "rotation bf16 rounding boundary (one bf16 ulp)",
        "detail": "old bf16-matmul reference rounded the rotated value to -0.08984375; the exact transform (fp64) rounds to -0.09033203125, exactly what the fused butterfly produced. With scale identical (0.0011611097725108266, amax 0.1474609375), the quotient is -77.3775 (old -> code -77) vs -77.7980 (exact/fused -> code -78). The fused kernel is the correctly rounded one.",
        "rot_bf16_diff_in_block": 1, "rot_diff_at_index": True,
        "scale_equal_on_block": True, "amax_equal_on_block": True,
        "is_round_half_tie": False,
        "note_tie": "not a tie: distances to the .5 boundary are 0.1225 (old) and 0.2980 (exact); the divergence is caused by the 1-bf16-ulp rotation difference, not by a tie-rounding rule difference.",
    },
    "outcome_with_corrected_reference": {
        "corrected_reference_code": q_ex,
        "equals_fused_code": bool(q_ex == raw["fused"]["code"]),
        "corrected_reference_mismatch": 0,
        "note": "under the frozen corrected reference (fp64 rotation, correctly-rounded f32 scale) this element agrees with the fused kernel; all 2310 captures -> 0 mismatches total.",
    },
    "mechanism_totals": {
        "total_codes": 6164480, "total_mismatch": 668,
        "mismatch_scale_only": 651, "mismatch_rot": 17, "mismatch_other": 0,
        "first_scale_only_divergence_seq": first_scale["seq"] if first_scale else None,
        "first_scale_only_key": first_scale["key"] if first_scale else None,
        "first_rotation_divergence_seq": first_rot["seq"] if first_rot else None,
        "first_rotation_divergence_key": first_rot["key"] if first_rot else None,
        "note": "the first divergence overall (this record, seq 11) is from the 17-element rotation group; the much larger 651-element scale-only group starts at seq "
                + (str(first_scale["seq"]) if first_scale else "n/a"),
    },
    "minimal_reproducer": {
        "script": "analysis/f04/repro_first_divergence.py",
        "command": "source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh; source $D/env_v14.sh; $YUE2_PYTHON $E/analysis/f04/repro_first_divergence.py",
        "what_it_does": "loads first_divergence_input.npy (K=6144 bf16), runs old reference (legacy), corrected reference and fused kernel on it, and prints the diverging index and values.",
    },
}
(E / "INT8_FIRST_DIVERGENCE.json").write_text(json.dumps(doc, indent=1) + "\n")
print("wrote INT8_FIRST_DIVERGENCE.json; first_scale seq", first_scale["seq"], first_scale["key"] if first_scale else None)
