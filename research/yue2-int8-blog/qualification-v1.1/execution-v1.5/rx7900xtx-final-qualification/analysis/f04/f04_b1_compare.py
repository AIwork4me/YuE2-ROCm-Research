#!/usr/bin/env python3
"""F04 B1: compare B1 replay logits with corrected-R and B0 replay logits."""
import importlib.util
import json
from pathlib import Path

E = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification")
ROOT = E / "analysis" / "f04" / "forced_replay"


def load_rfr():
    spec = importlib.util.spec_from_file_location("f04_rfr2", str(E / "scripts" / "run_forced_replay.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    rfr = load_rfr()
    out = {}
    for a, b, tag in (("R", "B1", "R_B1"), ("B", "B1", "B0_B1")):
        pa, pb = ROOT / a, ROOT / b
        if not (pa / "worker_result.json").is_file() or not (pb / "worker_result.json").is_file():
            print("missing", a, b)
            continue
        res = rfr.compare_pair(pa, pb, ROOT / f"compare_{tag}.json")
        out[tag] = res
        print(tag, {k: res.get(k) for k in ("top1_match_rate", "relative_l2_max", "relative_l2_median",
                                            "max_abs_diff", "first_top1_divergence",
                                            "greedy_sequence_equal", "steps")}, flush=True)
    th = {"forced_replay_rb_top1_agreement_min": 0.99, "forced_replay_rb_relative_l2_max": 0.01}
    if "R_B1" in out:
        rb = out["R_B1"]
        out["R_B1_verdict"] = {
            "thresholds": th,
            "top1_agreement_ok": rb["top1_match_rate"] >= 0.99,
            "relative_l2_ok": rb["relative_l2_max"] <= 0.01,
            "PASS": bool(rb["top1_match_rate"] >= 0.99 and rb["relative_l2_max"] <= 0.01),
        }
    js = json.loads((ROOT / "B1" / "worker_result.json").read_text())
    out["B1_worker_meta"] = {k: js[k] for k in ("arm", "sequence_tokens", "step_time_median_s",
                                                 "greedy_sequence_sha256", "load_seconds")}
    (E / "analysis" / "f04" / "B1_COMPARISON.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out.get("R_B1_verdict"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
