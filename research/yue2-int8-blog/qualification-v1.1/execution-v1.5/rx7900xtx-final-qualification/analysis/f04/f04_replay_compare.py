#!/usr/bin/env python3
"""F04: compare forced-replay arms (corrected R vs B0, old R vs B0, old R vs corrected R)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

E = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification")
ROOT = E / "analysis" / "f04" / "forced_replay"


def load_rfr():
    spec = importlib.util.spec_from_file_location("f04_rfr", str(E / "scripts" / "run_forced_replay.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compact(res):
    """Drop the verbose per-phase block only if huge; keep all summary fields."""
    return res


def main() -> int:
    rfr = load_rfr()
    out = {}
    pairs = [("R", "B", "R_B"), ("R_old", "B", "Rold_B"), ("R_old", "R", "Rold_R")]
    for a, b, tag in pairs:
        pa, pb = ROOT / a, ROOT / b
        if not (pa / "worker_result.json").is_file() or not (pb / "worker_result.json").is_file():
            print("missing", a, b)
            continue
        res = rfr.compare_pair(pa, pb, ROOT / f"compare_{tag}.json")
        out[tag] = res
        print(tag, {k: res.get(k) for k in ("top1_match_rate", "relative_l2_max",
                                             "relative_l2_median", "max_abs_diff",
                                             "first_top1_divergence", "greedy_sequence_equal",
                                             "steps")}, flush=True)

    if "R_B" not in out:
        print("no R_B comparison; abort")
        return 1
    rb = out["R_B"]
    th = {"forced_replay_rb_top1_agreement_min": 0.99,
          "forced_replay_rb_relative_l2_max": 0.01}
    verdict = {
        "thresholds": th,
        "top1_agreement_ok": rb["top1_match_rate"] >= th["forced_replay_rb_top1_agreement_min"],
        "relative_l2_ok": rb["relative_l2_max"] <= th["forced_replay_rb_relative_l2_max"],
    }
    verdict["PASS"] = bool(verdict["top1_agreement_ok"] and verdict["relative_l2_ok"])

    wr = json.loads((ROOT / "R" / "worker_result.json").read_text())
    wb = json.loads((ROOT / "B" / "worker_result.json").read_text())
    wo = json.loads((ROOT / "R_old" / "worker_result.json").read_text())
    doc = {
        "schema": "yue2-qual-v15-forced-replay-R-B/1",
        "campaign": "YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION",
        "trajectory": {"slot": "B_p187_c0", "trajectory_dir": "/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0",
                       "sequence_tokens": wr["sequence_tokens"], "abc_tokens": wr["abc_tokens"],
                       "semantic_tokens": wr["semantic_tokens"],
                       "sequence_sha256": wr["sequence_sha256"], "prefix_sha256": wr["prefix_sha256"]},
        "arms": {
            "R": "corrected Python activation quantization reference: patched int8_h128._quantize_activation (fp64 rotation, correctly-rounded fp32 scale), SGLANG_YUE2_INT8_FUSED_QUANT=0",
            "B": "fused B0 HIP activation quantization kernel quantize_act_h128, SGLANG_YUE2_INT8_FUSED_QUANT=1 (kernel unchanged, ext 12c4e7fc6b19df56)",
            "R_old": "v1.4 reference arithmetic (bf16 matmul rotation + scalar amax/127 reciprocal multiply); old reference evaluated through a local monkeypatch worker only; not a production state",
        },
        "thresholds": th,
        "R_B": rb,
        "verdict": verdict,
        "old_reference_comparisons": {
            "R_old_vs_B": out.get("Rold_B"),
            "R_old_vs_R": out.get("Rold_R"),
        },
        "step_time_median_s": {"R": wr.get("step_time_median_s"), "B": wb.get("step_time_median_s"),
                                "R_old": wo.get("step_time_median_s")},
        "worker_meta": {"R": {k: wr[k] for k in ("load_seconds", "prefill_seconds", "sequence_tokens", "vocab")},
                         "B": {k: wb[k] for k in ("load_seconds", "prefill_seconds", "sequence_tokens", "vocab")},
                         "R_old": {k: wo[k] for k in ("load_seconds", "prefill_seconds", "sequence_tokens", "vocab")}},
    }
    (E / "FORCED_REPLAY_R_B.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(verdict, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
