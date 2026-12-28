#!/usr/bin/env python3
"""Assemble the R3 evidence directory (mission §12) from the local run artefacts, sanitised for publication.

    python r3_evidence.py --assemble <out_dir> [--calibration <dir>] [--formal <dir>] [--partial]

Sources (all optional except the platform matrix; missing pieces are reported as PENDING, never fabricated):
  --matrix        scratch dir of q3o_platform_matrix.py   -> WINDOWS_PLATFORM_MATRIX.csv, WINDOWS_PLATFORM_BASELINE.json, WINDOWS_PLATFORM_PROCESSES.csv
  --budget        q3o_win/budget_probe                    -> Q3O_WINDOWS_MEMORY_BUDGET.json/.csv, WATCHDOG_TRIP.json
  --tower         worker out dir of the audio-tower validation -> Q3O_AUDIO_ENCODER_VALIDATION.json
  --worker        formal worker out dir                   -> Q3O_COMPONENT_LOADING.json, Q3O_MEMORY_PLACEMENT.json, Q3O_MEMORY_TIMELINE.csv,
                                                             WINDOWS_RUNTIME_FINGERPRINT.json, engine_identity.json, WATCHDOG_TIMELINE.csv, WATCHDOG_TRIP.json
  --calibration   WSL single-mode out dir (copied)        -> Q3O_CALIBRATION.csv, Q3O_REPEATABILITY.json
  --formal        WSL supervisor out dir + final dir      -> Q3O_RESULTS_B.jsonl, Q3O_RUNTIME_384.csv, Q3O_COVERAGE.json, Q3O_FAILURES_AND_RETRIES.jsonl,
                                                             PROGRESS.json, EXECUTION_LEDGER.jsonl, RUN_IDENTITY.json
  --analysis      analysis outputs (cross-device, five metrics, distribution)
  --env           WINDOWS_ENVIRONMENT.json / WINDOWS_REQUIREMENTS.lock
Every text file is scanned for private paths / tokens before it is accepted."""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

REQUIRED = ["WINDOWS_ENVIRONMENT.json", "WINDOWS_REQUIREMENTS.lock", "WINDOWS_PLATFORM_MATRIX.csv", "WINDOWS_PLATFORM_BASELINE.json", "WINDOWS_RUNTIME_FINGERPRINT.json",
            "WINDOWS_NUMERICAL_VALIDATION.md", "Q3O_WINDOWS_ENGINE.md", "Q3O_COMPONENT_LOADING.json", "Q3O_MEMORY_PLACEMENT.json", "Q3O_MEMORY_TIMELINE.csv",
            "Q3O_AUDIO_ENCODER_VALIDATION.json", "Q3O_CALIBRATION.csv", "Q3O_REPEATABILITY.json", "Q3O_CROSS_DEVICE_COMPARISON.csv", "Q3O_RESULTS_B.jsonl",
            "Q3O_RUNTIME_384.csv", "Q3O_COVERAGE.json", "Q3O_FAILURES_AND_RETRIES.jsonl", "WSB_FIVE_METRICS_SUMMARY.csv", "WSB_BOOTSTRAP_CI.csv",
            "WSB_LANGUAGE_BREAKDOWN.csv", "Q3O_DISTRIBUTION.json", "BLOG_CLAIMS.md", "FINAL_ACCEPTANCE.json", "FINAL_REPORT_ZH.md", "EVIDENCE_INDEX.md",
            "MANIFEST_SHA256.txt", "Q3O_THINKER_GPU_VS_CPU.json", "fused_sdpa_probe.json"]
USER = os.environ.get("USERNAME", "user")
PATTERNS = [(re.compile(re.escape(f"C:\\Users\\{USER}"), re.I), "C:\\Users\\<user>"), (re.compile(re.escape(f"C:/Users/{USER}"), re.I), "C:/Users/<user>"),
            (re.compile(re.escape(f"/mnt/c/Users/{USER}")), "/mnt/c/Users/<user>"), (re.compile(r"/root/yue2-q3o-16q"), "/&lt;wsl-runtime&gt;"),
            (re.compile(re.escape(USER) + r"(?=[\\/])"), "<user>")]
SECRET = re.compile(r"(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})", re.I)
BRIDGE_TOKEN = re.compile(r"(\"token\"\s*:\s*\")[0-9a-f]{32,}(\")")
TEXT_EXT = {".json", ".csv", ".md", ".txt", ".lock", ".jsonl", ".log"}


def sanitise_text(s: str) -> tuple[str, int]:
    n = 0
    for pat, rep in PATTERNS:
        s, k = pat.subn(lambda m, rep=rep: rep, s); n += k
    return s, n


PRIVATE_FIELDS = {"text_head", "text_tail", "first_ids", "last_ids", "raw_text", "transcript", "token_ids"}


def public_fields(value):
    """Keep decode progress numeric. Drop text fragments and reversible ID sequences."""
    if isinstance(value, dict):
        return {k: public_fields(v) for k, v in value.items() if k.casefold() not in PRIVATE_FIELDS}
    if isinstance(value, list):
        return [public_fields(v) for v in value]
    return value


def public_journal(raw):
    return "".join(json.dumps(public_fields(json.loads(line)), ensure_ascii=False,
                              separators=(",", ":"), allow_nan=False) + "\n"
                   for line in raw.splitlines() if line.strip())


def copy_sanitised(src: Path, dst: Path, report: dict):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in TEXT_EXT or src.name.endswith(".lock"):
        try:
            s = src.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            report.setdefault("errors", []).append(f"{src}: {exc!r}"); return
        if src.name in {"q3o_win_worker_journal.jsonl", "q3o_control_journal.jsonl"}:
            s = public_journal(s)
        s2, n = sanitise_text(s)
        s2, ntok = BRIDGE_TOKEN.subn(lambda m: m.group(1) + "<redacted>" + m.group(2), s2)  # bridge token (local secret)
        if ntok:
            report.setdefault("redacted_bridge_token", []).append(dst.name)
        if SECRET.search(s2):
            report.setdefault("secret_like_strings", []).append(str(dst.name))
        dst.write_bytes(s2.encode("utf-8"))
        if n:
            report.setdefault("sanitised", {})[dst.name] = n
    else:
        shutil.copyfile(src, dst)


def copy_if(src: Path, dst: Path, report: dict, new_name: str | None = None):
    if src.is_file():
        copy_sanitised(src, dst / (new_name or src.name), report); return True
    return False


def numerical_validation_md(base: dict, procs_csv: Path) -> str:
    md = ["# Windows-native numerical validation — Radeon 8060S (gfx1151), torch 2.12.0+rocm7.14.1", "",
          f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} from `WINDOWS_PLATFORM_BASELINE.json` / `WINDOWS_PLATFORM_MATRIX.csv` / `WINDOWS_PLATFORM_PROCESSES.csv`.", "",
          "Rule: an environment PASSES only when **every fresh process** passes **every check in every repetition** against an independent CPU reference (no process selection). Integer / index / boolean / chunk-count results are bit-exact; float results are inside tolerances frozen before measurement (`tolerances` in the baseline JSON).", ""]
    for key, cell in base.get("cells", {}).items():
        md += [f"## Cell `{key}`", "",
               f"* processes: {cell['processes']} x {cell['reps']} reps; processes with all checks passed: **{cell['processes_all_passed']}/{cell['processes']}**",
               f"* verdict: **{cell['verdict']}**; checks: {cell['total_checks']} total, {cell['total_failed_checks']} failed; tests: {cell['n_tests']} ({len(cell['reliable_tests'])} reliable, {len(cell['unreliable_tests'])} unreliable, {len(cell['skipped_tests'])} skipped)",
               f"* runtime: torch {cell.get('torch')} / HIP {cell.get('hip')} / Python {cell.get('python')} / {cell.get('gpu')} ({cell.get('gcn_arch')})", ""]
        if cell["unreliable_tests"]:
            md += ["Unreliable tests:", ""] + [f"  * {k}: {v}" for k, v in cell["unreliable_tests"].items()] + [""]
        probe = cell.get("sdpa_backend_probe") or {}
        if probe:
            md += ["SDPA backend probe (separate processes; informational — the engine path is the in-process MATH check):", "",
                   "| backend | all shapes ok | " + " | ".join(probe.get("MATH", {}).get("shapes", {}).keys()) + " |", "|---|---|---|---|"]
            for be, v in probe.items():
                if not isinstance(v, dict):
                    continue
                sh = v.get("shapes") or {}
                md.append(f"| {be} | {v.get('all_ok')} | " + " | ".join(str((s.get('rel_l2') if isinstance(s, dict) else s) if not (isinstance(s, dict) and s.get('error')) else 'error: ' + s['error'][:40]) for s in sh.values()) + " |")
            md.append("")
    md += ["## Test coverage (mission R3 §3)", "",
           "int64->float32, float32->int64, int32->int64, bf16<->f32, `ceil(feature_lens/100).long()` (CPU integer reference `(L+99)//100`), sums over 64..152064 (frozen lm_head width read from the model config; 151936 kept as the historical stress), argmax over the lm-head width, stable sort, softmax, index_add (f32 exact; bf16 characterised against fp32 accumulation), one_hot, `pad_sequence(bool)` 122x13, odd-width sub-4-byte slice writes, RoPE (`position_ids.float()`), bf16 GEMM (hipBLAS), bf16 Conv2d (MIOpen and aten native), SDPA (MATH forced; fused kernels probed separately), MoE deterministic routing (frozen `make_moe_forward`, identical logits on both sides, 187 exact boundary ties), expert streaming copy (pageable and pinned), real LM-head shape.", "",
           "## System-state dependence (found in R3)", "",
           "Before the 2026-12-27 21:58 reboot (long uptime, heavy GPU/IO use) the same native-Windows stack reproduced the R2 failure family in 11/11 processes (`ceil(12148/100).long()` -> 1123218688, half sums, wrong argmax, broken `pad_sequence(bool)`); `HIP_LAUNCH_BLOCKING=1`, `AMD_SERIALIZE_KERNEL=3` and `HSA_ENABLE_SDMA=0` did not change it. After the reboot, 8/8 processes x 30 reps pass. The fault is therefore a property of the platform *state*, not of the kernels or the hardware; the formal run binds a 15-check platform canary (run before and after every generation) into every receipt and the validator refuses receipts without a passing canary.", "",
           "`PYTORCH_NO_CUDA_MEMORY_CACHING=1` crashed the probe process (0xC0000409) and the machine rebooted unexpectedly immediately afterwards (Kernel-Power 41); it is never used in R3.", ""]
    return "\n".join(md)


def calibration_csv(cal_dirs: list[Path], out_dir: Path, report: dict) -> bool:
    """One row per (slot, attempt) from the per-attempt receipts of every calibration directory."""
    rows = []
    for cal_dir in cal_dirs:
        for p in sorted(cal_dir.glob("single_*_attempt*.json")):
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            res = r.get("result") or {}; q = res.get("q3o") or {}; lm = r.get("engine_last_metrics") or {}; ev = r.get("bridge_evidence") or {}
            rows.append({"run": cal_dir.name, "slot_id": r.get("slot_id"), "attempt": r.get("attempt"), "status": res.get("status"), "score_0_5": (res.get("scores") or {}).get("q3o"),
                         **{f"dim_{k}": (v or {}).get("score") for k, v in (q.get("dimensions") or {}).items()},
                         "prompt_tokens": lm.get("prompt_tokens"), "generated_tokens": lm.get("generated_tokens"), "finish_reason": lm.get("finish_reason"),
                         "input_samples": lm.get("input_samples"), "feature_frames": lm.get("feature_frames"), "audio_seconds": lm.get("input_audio_seconds"),
                         "vram_peak_alloc_gib": lm.get("vram_peak_alloc_gib"), "inference_seconds": lm.get("seconds"), "wall_seconds": r.get("wall_seconds"),
                         "prompt_sha256": ev.get("prompt_sha256"), "input_ids_sha256": ev.get("input_ids_sha256"), "token_ids_sha256": hashlib.sha256(json.dumps(ev.get("token_ids")).encode()).hexdigest() if ev.get("token_ids") else None,
                         "canary_all_ok": ev.get("canary_all_ok"), "runtime_fingerprint_sha256": ev.get("runtime_fingerprint_sha256"), "engine_variant": ev.get("engine_variant")})
    if not rows:
        return False
    rows.sort(key=lambda r: (r["slot_id"] or "", r["run"], r["attempt"] or 0))
    with open(out_dir / "Q3O_CALIBRATION.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # repeatability: identical score / tokens / prompt / token ids across attempts of the same slot (same engine variant)
    by = defaultdict(list)
    for r in rows:
        by[r["slot_id"]].append(r)
    rep = {"schema": "yue2-r3-q3o-repeatability/1", "rule": "within one slot: identical score, generated token count, generated token ids (sha256), prompt sha256, input ids sha256 and finish_reason across all attempts",
           "slots": [], "all_repeats_identical": None}
    for slot, rs in sorted(by.items()):
        keys = {k: len({json.dumps(r.get(k)) for r in rs}) for k in ("score_0_5", "generated_tokens", "token_ids_sha256", "prompt_sha256", "input_ids_sha256", "finish_reason")}
        rep["slots"].append({"slot_id": slot, "n_attempts": len(rs), "scores": [r["score_0_5"] for r in rs], "generated_tokens": [r["generated_tokens"] for r in rs], "distinct": keys,
                             "identical": all(v == 1 for v in keys.values()), "canary_all_ok_all": all(r["canary_all_ok"] for r in rs)})
    rep["all_repeats_identical"] = all(s["identical"] for s in rep["slots"]) if rep["slots"] else None
    rep["slots_repeated_3_or_more"] = sum(1 for s in rep["slots"] if s["n_attempts"] >= 3)
    (out_dir / "Q3O_REPEATABILITY.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--matrix"); ap.add_argument("--budget"); ap.add_argument("--tower"); ap.add_argument("--worker"); ap.add_argument("--calibration")
    ap.add_argument("--formal"); ap.add_argument("--final-dir"); ap.add_argument("--analysis"); ap.add_argument("--env"); ap.add_argument("--fingerprint")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    report = {"schema": "yue2-r3-evidence-assembly/1", "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "copied": [], "missing": [], "sanitised": {}, "errors": []}
    d = lambda p: Path(p) if p else None  # noqa: E731
    for src, names in ((d(a.matrix), ["WINDOWS_PLATFORM_MATRIX.csv", "WINDOWS_PLATFORM_BASELINE.json", "WINDOWS_PLATFORM_PROCESSES.csv"]),
                       (d(a.budget), ["Q3O_WINDOWS_MEMORY_BUDGET.json", "Q3O_WINDOWS_MEMORY_BUDGET.csv", "WATCHDOG_TRIP.json"]),
                       (d(a.tower), ["Q3O_AUDIO_ENCODER_VALIDATION.json", "Q3O_COMPONENT_LOADING.json"]),
                       (d(a.worker), ["Q3O_COMPONENT_LOADING.json", "Q3O_MEMORY_PLACEMENT.json", "Q3O_MEMORY_TIMELINE.csv", "WINDOWS_RUNTIME_FINGERPRINT.json", "engine_identity.json",
                                      "WATCHDOG_TIMELINE.csv", "WATCHDOG_TRIP.json", "WINDOWS_MODEL_IDENTITY.json", "BRIDGE_READY.json", "q3o_win_worker_journal.jsonl"]),
                       (d(a.calibration), ["summary_calibration.json", "WINDOWS_BRIDGE_HELLO.json", "engine_identity.json", "BRIDGE_LISTENING.json"]),
                       (d(a.formal), ["PROGRESS.json", "EXECUTION_LEDGER.jsonl", "RUN_IDENTITY.json", "WINDOWS_BRIDGE_HELLO.json", "SLOT_REGISTRY.json", "BRIDGE_LISTENING.json",
                                      "protocol.json", "q3o.environment.json", "q3o_frozen_worker.log", "q3o_control_journal.jsonl"]),
                       (d(a.final_dir), ["Q3O_RESULTS_B.jsonl", "Q3O_RUNTIME_384.csv", "Q3O_COVERAGE.json", "Q3O_FAILURES_AND_RETRIES.jsonl"]),
                       (d(a.analysis), ["Q3O_CROSS_DEVICE_COMPARISON.csv", "Q3O_CROSS_DEVICE_COMPARISON.json", "Q3O_REPEATABILITY.json", "Q3O_CROSS_DEVICE_REPORT.md", "WSB_SELECTION_AUDIT.json",
                                        "Q3O_DISTRIBUTION.json", "WSB_LANGUAGE_BREAKDOWN.csv", "Q3O_ANOMALIES.csv", "Q3O_MISSING_VALUE_CHECK.json",
                                        "WSB_FIVE_METRICS_SUMMARY.csv", "WSB_FIVE_METRICS_SUMMARY.json", "WSB_BOOTSTRAP_CI.csv", "WSB_FIVE_METRICS_ALL_384.csv",
                                        "WSB_FIVE_METRICS_SELECTED_192.csv", "Q3O_EXPECTED_AUDIO_LENGTHS.json"]),
                       (d(a.env), ["WINDOWS_ENVIRONMENT.json", "WINDOWS_REQUIREMENTS.lock"]), (d(a.fingerprint), ["WINDOWS_RUNTIME_FINGERPRINT.json"])):
        if src is None:
            continue
        for n in names:
            if not copy_if(src / n, out, report):
                report["missing"].append(n)
    if a.matrix:  # the SDPA backend probe lives under <matrix>/<env>/<variant>/; publish the plain variant
        for cand in sorted(Path(a.matrix).glob("*/plain/fused_sdpa_probe.json")):
            copy_sanitised(cand, out / "fused_sdpa_probe.json", report); report["copied"].append("fused_sdpa_probe.json"); break
    cal_dirs = [Path(x) for x in (a.calibration or "").split(",") if x] if a.calibration else []
    if cal_dirs and calibration_csv(cal_dirs, out, report):
        report["copied"] += ["Q3O_CALIBRATION.csv", "Q3O_REPEATABILITY.json"]
    if a.matrix and (Path(a.matrix) / "WINDOWS_PLATFORM_BASELINE.json").is_file():
        base = json.loads((Path(a.matrix) / "WINDOWS_PLATFORM_BASELINE.json").read_text(encoding="utf-8"))
        (out / "WINDOWS_NUMERICAL_VALIDATION.md").write_text(numerical_validation_md(base, Path(a.matrix) / "WINDOWS_PLATFORM_PROCESSES.csv"), encoding="utf-8"); report["copied"].append("WINDOWS_NUMERICAL_VALIDATION.md")
    # five-metrics outputs live under analysis sub-dirs in the R2 layout; accept either location
    for n in ("WSB_FIVE_METRICS_SUMMARY.csv", "WSB_BOOTSTRAP_CI.csv", "WSB_LANGUAGE_BREAKDOWN.csv"):
        if (out / n).is_file():
            continue
        for cand in ([Path(a.analysis) / n] if a.analysis else []) + [out / "tables" / n, out / n]:
            if cand.is_file():
                shutil.copyfile(cand, out / n); break
    for stale in ("Q3O_RESULTS_B.partial.jsonl", "Q3O_RUNTIME_384.partial.csv"):
        if (out / stale).is_file() and (out / "Q3O_RESULTS_B.jsonl").is_file():
            (out / stale).unlink()
    present = sorted(p.name for p in out.iterdir() if p.is_file())
    report["present"] = present
    report["missing_required"] = [n for n in REQUIRED if n not in present]
    (out / "EVIDENCE_ASSEMBLY.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"present": len(present), "missing_required": report["missing_required"], "sanitised_files": len(report["sanitised"]), "secret_like": report.get("secret_like_strings", [])}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
