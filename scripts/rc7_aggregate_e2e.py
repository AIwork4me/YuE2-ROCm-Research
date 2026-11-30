#!/usr/bin/env python3
"""RC7 M6 — aggregate e2e receipts into the mission's CSV contracts."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path


def audio_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def main() -> int:
    matrix = Path("/data/yue2/rc7/e2e_matrix")
    modec = Path("/data/yue2/rc7/e2e_modeC")
    repo = Path(__file__).resolve().parent.parent
    reports = repo / "reports/w7900_rc7"

    def rows_from(root: Path, mode: str):
        rows = []
        for rd in sorted(root.glob("*_s*")):
            rj = rd / "receipt.json"
            if not rj.is_file():
                continue
            r = json.loads(rj.read_text())
            walls = r.get("request_wall_seconds") or []
            wav = rd / "song.wav"
            rows.append(dict(
                mode=mode, arm=r["arm"], seed=r["seed"],
                request_id=r.get("request_id") or rd.name,
                source_git_sha="9f62e83+", runtime_identity="torch2.12.0+rocm7.14.1",
                gpu_arch="gfx1100",
                cot="full", ode_steps_requested=32,
                abc_max_tokens=4096,
                semantic_max_tokens=1250 if mode == "C" else 1000,
                abc_generated_tokens=r.get("abc_tokens"),
                semantic_generated_tokens=r.get("semantic_tokens"),
                truncated=r.get("truncated", True),
                cold_request_seconds=walls[0] if walls else "",
                warm_request_seconds=walls[-1] if walls else "",
                client_e2e_seconds_with_boot=r["client_e2e_seconds"],
                inference_seconds=r.get("inference_time_s"),
                audio_seconds=r.get("audio_seconds"),
                rtf=r.get("rtf"), realtime_multiplier=r.get("realtime_multiplier"),
                audio_sha256=audio_sha(wav),
                status="ok" if wav.is_file() else "no-audio",
            ))
        return rows

    all_rows = rows_from(matrix, "F") + rows_from(modec, "C")

    fields = list(all_rows[0].keys()) if all_rows else []
    with open(reports / "07_END_TO_END_PERFORMANCE.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"[07] {len(all_rows)} rows -> 07_END_TO_END_PERFORMANCE.csv")

    # ablation summary (Mode F)
    arms = {}
    for r in all_rows:
        if r["mode"] == "F":
            arms.setdefault(r["arm"], []).append(r)
    ab = []
    opt = {"A0": ("Baseline", "Reference", "Baseline", "Baseline"),
           "B1": ("Baseline", "Reference", "Baseline", "Tuned"),
           "B2": ("Baseline", "Reference", "JIT", "Baseline"),
           "B3": ("Baseline", "Reference", "JIT", "Tuned")}
    for arm, rows in arms.items():
        att, tk, gv, mio = opt[arm]
        warms = [x["warm_request_seconds"] for x in rows if x["warm_request_seconds"]]
        colds = [x["cold_request_seconds"] for x in rows if x["cold_request_seconds"]]
        ab.append(dict(
            arm=arm, attention=att, topk=tk, gemv=gv, miopen=mio,
            n=len(rows),
            warm_p50_s=round(statistics.median(warms), 2) if warms else "",
            warm_min_s=round(min(warms), 2) if warms else "",
            warm_max_s=round(max(warms), 2) if warms else "",
            cold_first_request_s=round(statistics.mean(colds), 2) if colds else "",
            mean_abc_tokens=round(statistics.fmean([x["abc_generated_tokens"] for x in rows if x["abc_generated_tokens"]]), 1),
            all_complete=bool(all(x["audio_seconds"] and x["audio_seconds"] >= 39 for x in rows)),
            crashes=sum(1 for x in rows if x["status"] != "ok"),
        ))
    with open(reports / "06_ABLATION_MATRIX.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ab[0].keys()))
        w.writeheader()
        w.writerows(ab)
    print(f"[06] {len(ab)} arms -> 06_ABLATION_MATRIX.csv")
    for a in ab:
        print(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
