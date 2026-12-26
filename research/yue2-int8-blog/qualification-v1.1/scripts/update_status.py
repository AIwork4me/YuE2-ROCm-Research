#!/usr/bin/env python3
"""Update Q/STATUS.json from local ledgers without inventing scores."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


def count_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--print", action="store_true")
    args = ap.parse_args()
    state = args.state_root
    status_path = Q / "STATUS.json"
    status = json.loads(status_path.read_text())
    gen = status["generation"]
    mech_runs = []
    for p in (state / "mechanism_full/ledger/runs.jsonl",
              state / "mechanism_full/ledger/attempts.jsonl"):
        if p.name == "runs.jsonl":
            mech_runs = count_jsonl(p)
    ok_runs = [r for r in mech_runs if r.get("status") == "success"]
    gen["mechanism_completed"] = len(ok_runs)
    gen["mechanism_failed"] = len([r for r in mech_runs if r.get("status") == "failed"])
    warmups = count_jsonl(state / "mechanism_full/ledger/warmups.jsonl")
    gen["warmups_completed"] = sum(1 for w in warmups if w.get("status") == "success")
    # Canonical public generation view is the immutable-shard-derived
    # evidence/generation/runs.jsonl (it preserves historical public slots
    # whose local audio is not on this host, and superseding records are
    # already deduplicated by slot key). Fall back to the local ledger only
    # when no public generation view exists yet.
    public_gen = count_jsonl(Q / "evidence/generation/runs.jsonl")
    if public_gen:
        by_slot = {}
        for r in public_gen:
            by_slot[f"{r.get('arm')}:{r.get('slot_id')}"] = r
        wsb_completed = list(by_slot.values())
    else:
        wsb_completed = count_jsonl(state / "wsb/ledger/completed.jsonl")
    gen["wsb_completed_slots"] = len(wsb_completed)
    gen["wsb_arm_A_completed"] = sum(1 for r in wsb_completed if r.get("arm") == "A")
    gen["wsb_arm_B_completed"] = sum(1 for r in wsb_completed if r.get("arm") == "B")
    bypair = {}
    for r in wsb_completed:
        bypair.setdefault((r.get("prompt_index"), r.get("candidate_index")), set()).add(r.get("arm"))
    gen["wsb_pairs_completed"] = sum(1 for v in bypair.values() if v == {"A", "B"})
    gen["wsb_failed_slots"] = len(count_jsonl(state / "wsb/ledger/failures.jsonl"))
    scoring = status["scoring"]
    asr = count_jsonl(Q / "evidence/scoring/asr_repeats.jsonl")
    mres = count_jsonl(Q / "evidence/scoring/metric_results.jsonl")
    scoring["asr_repeats_completed"] = len(asr)
    valid_mres = [r for r in mres if finite(r.get("value")) and r.get("status") == "complete"]
    scoring["metric_results_completed_total"] = len(valid_mres)
    import csv as _csv
    sel_rows = {}
    for arm in ("A", "B"):
        sp = Q / "evidence/scoring" / f"selected_192_{arm}.csv"
        sel_rows[arm] = list(_csv.DictReader(sp.open())) if sp.is_file() else []
    scoring["selected_A_completed"] = len(sel_rows["A"])
    scoring["selected_B_completed"] = len(sel_rows["B"])
    col_map = {"PER": "per", "SongBench": "songbench", "MuQ-MuLan": "mulan",
               "AllMusicCaps": "allmusiccaps", "Q3O": "q3o"}
    valid_keys = {(r.get("arm"), int(r.get("prompt_index", -1)),
                   int(r.get("candidate_index", -1)), r.get("metric"))
                  for r in valid_mres}

    def _row_metric_ok(arm, row, metric):
        try:
            i = int(row["prompt_index"]); j = int(row["candidate_index"])
        except Exception:
            return False
        col = col_map[metric]
        if row.get(col) in ("", None, "None"):
            return False
        return (arm, i, j, metric) in valid_keys

    selected_total = 0
    selected_all5 = {}
    for metric in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"):
        rows = [r for r in valid_mres if r.get("metric") == metric]
        scoring["metrics"][metric]["completed"] = len(rows)
        sel_done = sum(1 for arm in ("A", "B") for r in sel_rows[arm]
                       if _row_metric_ok(arm, r, metric))
        scoring["metrics"][metric]["selected_completed"] = sel_done
        selected_total += sel_done
        scoring["metrics"][metric]["paired_selected_completed"] = len(
            {int(r["prompt_index"]) for r in sel_rows["A"] if _row_metric_ok("A", r, metric)}
            & {int(r["prompt_index"]) for r in sel_rows["B"] if _row_metric_ok("B", r, metric)})
        for arm in ("A", "B"):
            selected_all5[(arm, metric)] = sum(
                1 for r in sel_rows[arm] if _row_metric_ok(arm, r, metric))
    scoring["selected_results_completed_total"] = selected_total
    scoring["failures"] = len(count_jsonl(Q / "evidence/scoring/failures.jsonl"))
    scoring["selected_complete_five_A"] = sum(
        1 for r in sel_rows["A"]
        if all(_row_metric_ok("A", r, m) for m in col_map))
    scoring["selected_complete_five_B"] = sum(
        1 for r in sel_rows["B"]
        if all(_row_metric_ok("B", r, m) for m in col_map))
    gen_n = gen.get("wsb_completed_slots", 0)
    mech_n = gen.get("mechanism_completed", 0)
    gates = status.setdefault("gates", {})
    gates["GEN_FULL"] = "PASS" if gen_n == 768 else ("PARTIAL" if gen_n > 0 else "BLOCKED")
    standard_full = all(scoring["metrics"][m]["paired_selected_completed"] == 192
                        for m in col_map) and \
        scoring["selected_complete_five_A"] == 192 and scoring["selected_complete_five_B"] == 192
    gates["STANDARD_EVAL"] = "PASS" if standard_full else (
        "PARTIAL" if selected_total > 0 else "BLOCKED")
    ext_full = scoring["metric_results_completed_total"] == 3840 and all(
        scoring["metrics"][m]["completed"] == 768 for m in col_map)
    gates["EXTENDED_EVAL"] = "PASS" if ext_full else (
        "PARTIAL" if scoring["metric_results_completed_total"] > 0 else "BLOCKED")
    kern_ok = all((Q / "evidence/kernel" / f"{a}_summary.json").is_file() for a in ("A", "R", "B"))
    isa_path = Q / "evidence" / "isa" / "verification.json"
    isa_ok = False
    if isa_path.is_file():
        try:
            isa = json.loads(isa_path.read_text())
            isa_ok = bool(isa.get("static_isa", {}).get("dot4_verified") and
                          isa.get("wmma_capability", {}).get("hardware_verified") and
                          isa.get("formal_main_path_wmma_used") is False)
        except Exception:
            isa_ok = False
    gates["KERNEL_ATTRIBUTION"] = "PASS" if (kern_ok and isa_ok) else "PARTIAL"
    # Numerics gate is evidence-based and must disclose known failures.
    num_ok = False
    num_status = "BLOCKED"
    act = Q / "evidence" / "performance" / "activation_numerics.json"
    rep = Q / "evidence" / "performance" / "forced_replay_R_B.json"
    if act.is_file() and rep.is_file():
        try:
            a = json.loads(act.read_text())
            r = json.loads(rep.read_text())
            dequant_ok = bool(a.get("dequant_rel_l2_ok"))
            deq_max = a.get("dequant_rel_l2_max")
            top1 = r.get("top1_agreement")
            top1_ok = isinstance(top1, (int, float)) and top1 >= 0.99
            max_rel_l2 = r.get("max_rel_l2")
            rel_ok = isinstance(max_rel_l2, (int, float)) and max_rel_l2 <= 0.01
            num_ok = bool(dequant_ok and top1_ok and rel_ok)
            num_status = "PASS" if num_ok else "FAIL"
        except Exception:
            num_status = "BLOCKED"
    gates["NUMERICS"] = num_status
    rv_path = state / "publisher" / "remote_verified.json"
    if rv_path.is_file():
        try:
            rv = json.loads(rv_path.read_text())
            if rv.get("commit"):
                status.setdefault("remote", {})["last_verified_remote_sha"] = rv["commit"]
                status["remote"]["last_uploaded_previous_commit"] = rv["commit"]
                status["remote"]["readback_commit_note"] = (
                    f"{rv['commit']} verified by raw GitHub API readback; "
                    f"local_unique={rv.get('local_unique')} remote_unique={rv.get('remote_unique')}")
        except Exception:
            pass
    # Replace stale numeric blocker text with current measured counts.
    q3o_n = scoring["metrics"]["Q3O"]["completed"]
    status["blockers"] = [
        (f"WSB generation/evaluation partial: {gen_n}/768 generation "
         f"(A {gen['wsb_arm_A_completed']}/384, B {gen['wsb_arm_B_completed']}/384), "
         f"{scoring['asr_repeats_completed']}/3072 ASR repeats, "
         f"{scoring['metric_results_completed_total']}/3840 metric results, "
         f"Q3O {q3o_n}/768, selected A={scoring['selected_A_completed']}/192 "
         f"B={scoring['selected_B_completed']}/192; full shards and standard evaluation incomplete."),
        ("Q3O frozen 30B weights (70,530,503,800-byte pinned set) are downloaded and "
         f"SHA-verified; Q3O scoring completed for {q3o_n}/768 candidates."),
        ("Native vLLM 0.19.1 primary PER environment not rebuilt on this host; "
         "the frozen evaluator patch-0007 Transformers ROCm fallback is used and "
         "disclosed in receipts (all candidates must be re-scored if native vLLM is restored)."),
        ("Numerical tolerance exceedances disclosed: dequant relative L2 max 1.674e-3 > 1e-4; "
         "forced replay R/B top-1 0.9489 < 0.99; INT8 not bit-equivalent."),
        ("AR attention fallback on this host's ROCm 7.2.4 PyTorch uses native FlashAttention "
         "on a per-step visible-KV slice (attention=flash_sliced) instead of seqused_k; "
         "NAR uses the in-tree Triton fallback (sgl_kernel absent); disclosed in RECOVERY_LOG."),
        ("Human listening/MOS pending; local overlay artifacts are ephemeral and full-scale "
         "resume relies on the persistent state volume and published ledgers."),
    ]
    remote_ok = status.get("remote", {}).get("last_verified_remote_sha") is not None
    gates["REMOTE_VERIFIED"] = ("PASS" if remote_ok else "BLOCKED") if gates.get("REMOTE_VERIFIED") != "PASS" else "PASS"
    gates["BLOG_READY"] = ("PASS" if all(gates.get(k) == "PASS" for k in
                            ("GEN_FULL", "STANDARD_EVAL", "EXTENDED_EVAL",
                             "KERNEL_ATTRIBUTION", "NUMERICS", "REMOTE_VERIFIED"))
                           else "BLOCKED")
    # Rolling ETA projection from actually generated local slots (honest order-of-magnitude only).
    try:
        infs = [float(r["server_inference_s"]) for r in wsb_completed
                if isinstance(r.get("server_inference_s"), (int, float)) and r["server_inference_s"] > 0]
        if infs:
            avg_s = sum(infs) / len(infs)
            remaining = max(0, 768 - len(wsb_completed))
            status["eta"] = (f"PROVISIONAL: {len(wsb_completed)}/768 done, mean {avg_s:.1f}s/candidate; "
                             f"remaining generation-only estimate {remaining * avg_s / 3600:.1f} h "
                             f"(plus scoring/ASR/Q3O; not a completion promise)")
    except Exception:
        pass
    status["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_text(status_path, json.dumps(status, indent=2) + "\n")
    if args.print:
        print(json.dumps({"generation": status["generation"],
                          "scoring": {k: v for k, v in status["scoring"].items() if k != "metrics"}},
                         indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
