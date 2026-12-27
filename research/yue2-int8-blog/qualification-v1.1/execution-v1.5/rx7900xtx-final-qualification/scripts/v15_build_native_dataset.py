#!/usr/bin/env python3
"""Build the v1.5 native-vLLM PER dataset and re-run selection/aggregates.

Inputs: E/asr_repeats_native_B.jsonl (1536), inherited D v1.4 candidate_scores/metric_results
(non-PER metrics), protocol languages/slots.
Outputs: E/native_v15/{candidate_scores_B.csv, metric_results_B.jsonl, selected_192_B.csv,
         asr_repeats_B.jsonl, generation_runs_B.jsonl} then runs v15_independent_recompute.
"""
import argparse, csv, json, shutil, subprocess, sys, time
from pathlib import Path
from collections import defaultdict

E = Path(__file__).resolve().parents[1]


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-repeats", default=str(E / "asr_repeats_native_B.jsonl"))
    ap.add_argument("--v14-root", default=str(E.parent.parent / "execution-v1.4" / "rx7900xtx-wsl2-int8-only"))
    ap.add_argument("--outdir", default=str(E / "native_v15"))
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    v14 = Path(a.v14_root)
    reps = load(a.native_repeats)
    assert len(reps) == 1536, len(reps)
    byslot = defaultdict(list)
    for r in reps: byslot[r["slot_id"]].append(r)
    assert len(byslot) == 384 and all(len(v) == 4 for v in byslot.values())
    assert all(r.get("status") == "complete" for r in reps), "incomplete native rows"

    def best(ss):
        return min(ss, key=lambda r: (float(r["per"]), int(r["edits"]), abs(int(r["hyp_phonemes"]) - int(r["reference_phonemes"])), int(r["repeat_index"])))

    # --- candidate scores ---
    cand = list(csv.DictReader(open(v14 / "candidate_scores_B.csv")))
    for c in cand:
        b = best(byslot[c["slot_id"]])
        c["asr_best_repeat"] = b["repeat_index"]; c["asr_edits"] = b["edits"]
        c["asr_ref_phonemes"] = b["reference_phonemes"]; c["asr_hyp_phonemes"] = b["hyp_phonemes"]
        c["per"] = repr(float(b["per"]))
        c["evaluator_id"] = c["evaluator_identity"] = "native-vllm-0.36.0+rocm101__wsb_metrics-2026.09.09.2-rocm101-patched-v14"
        c["config_id"] = "qualification-v1.5-native-per"
    byprompt = defaultdict(dict)
    for c in cand: byprompt[int(c["prompt_index"])][int(c["candidate_index"])] = c
    for pi, cc in byprompt.items():
        w = min((cc[0], cc[1]), key=lambda c: (float(c["per"]), int(c["asr_edits"]), abs(int(c["asr_hyp_phonemes"]) - int(c["asr_ref_phonemes"])), int(c["candidate_index"])))
        for j, c in cc.items(): c["selected"] = "True" if c is w else "False"
    with open(out / "candidate_scores_B.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cand[0].keys())); w.writeheader(); w.writerows(cand)

    # --- selected_192 ---
    sel = []
    for pi in sorted(byprompt):
        cc = byprompt[pi]; w = cc[0] if cc[0]["selected"] == "True" else cc[1]
        tup = lambda c: [float(c["per"]), int(c["asr_edits"]), abs(int(c["asr_hyp_phonemes"]) - int(c["asr_ref_phonemes"])), int(c["candidate_index"])]
        row = dict(w)
        row["per_tuple_c0"] = json.dumps(tup(cc[0])); row["per_tuple_c1"] = json.dumps(tup(cc[1]))
        row["winner_candidate_index"] = w["candidate_index"]
        row["selection_id"] = w["selection_id"]
        sel.append(row)
    # write with the same columns as the inherited selected table (superset is fine)
    with open(out / "selected_192_B.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel[0].keys())); w.writeheader(); w.writerows(sel)

    # --- metric results ---
    old = load(v14 / "metric_results_B.jsonl")
    nonper = [m for m in old if m["metric"] != "PER"]
    per_rows = []
    seen_slots = sorted(byslot)
    for sid in seen_slots:
        ss = byslot[sid]
        r = ss[0]
        subs = []
        for x in sorted(ss, key=lambda z: int(z["repeat_index"])):
            subs.append({"edits": int(x["edits"]), "eos": bool(x.get("eos", True)), "generated_tokens": int(x.get("generated_tokens", 0)),
                         "hyp_phonemes": int(x["hyp_phonemes"]), "per": float(x["per"]), "repeat_index": int(x["repeat_index"]),
                         "truncated": bool(x.get("truncated", False))})
        b = best(ss)
        per_rows.append({"arm": "B", "asr_backend": r.get("asr_backend", "native-vllm-rocm101-0.36.0"),
                         "audio_sha256": r["audio_sha256"], "campaign_id": "YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION",
                         "candidate_index": r["candidate_index"], "config_id": "qualification-v1.5-native-per",
                         "content_identity": None, "denominator": int(b["reference_phonemes"]),
                         "evaluator_id": "native-vllm-0.36.0+rocm101__wsb_metrics-2026.09.09.2-rocm101-patched-v14",
                         "evaluator_identity": "native-vllm-0.36.0+rocm101__wsb_metrics-2026.09.09.2-rocm101-patched-v14",
                         "metric": "PER", "numerator": int(b["edits"]), "prompt_index": r["prompt_index"],
                         "runtime_fingerprint": r.get("runtime_fingerprint"),
                         "schema": "yue2-qual-metric-result/1", "seed": r["seed"], "slot_id": sid,
                         "status": "complete",
                         "sub_scores": {"best_repeat": int(b["repeat_index"]),
                                        "first_pass_per": float(sorted(ss, key=lambda z: int(z["repeat_index"]))[0]["per"]),
                                        "repeats": subs},
                         "unit": "ratio", "value": float(b["per"]), "value_percent": 100.0 * float(b["per"])})
    # fix content_identity to deterministic sha of slot+metric+value (documented)
    import hashlib
    for m in per_rows:
        m["content_identity"] = hashlib.sha256(f"{m['slot_id']}|PER|{m['value']}".encode()).hexdigest()
    allm = nonper + per_rows
    with open(out / "metric_results_B.jsonl", "w") as f:
        for m in allm: f.write(json.dumps(m, ensure_ascii=False, sort_keys=True) + "\n")

    # copy repeats + generation runs for the recompute
    shutil.copyfile(a.native_repeats, out / "asr_repeats_B.jsonl")
    shutil.copyfile(v14 / "generation_runs_B.jsonl", out / "generation_runs_B.jsonl")

    # recompute with the independent script
    cmd = [sys.executable, str(E / "scripts" / "v15_independent_recompute.py"),
           "--root", str(out), "--outdir", str(out),
           "--languages", str(v14 / "protocol" / "targets_languages.json"),
           "--slots", str(v14 / "protocol" / "wsb_slots_B_384.csv"), "--allow-partial"]
    print("running recompute:", " ".join(cmd)); sys.stdout.flush()
    rr = subprocess.run(cmd, capture_output=True, text=True)
    print(rr.stdout[-2000:]); print(rr.stderr[-1000:])
    print("recompute rc", rr.returncode)
    print("WROTE", out)


if __name__ == "__main__":
    main()
