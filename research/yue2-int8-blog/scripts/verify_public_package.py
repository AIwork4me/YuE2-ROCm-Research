#!/usr/bin/env python3
"""CPU-only verification of the public YuE2 INT8 blog evidence package."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

FORBIDDEN = {
    "target", "reference_lyrics", "reference_tokens", "control_prompt",
    "style_target", "tags_full", "genre_raw", "audio_path",
    "raw_chunks", "phonemes", "text", "lyrics", "transcript",
    "asr_text", "generation_prompt", "prompt_text", "title",
    "text_raw", "raw_text", "raw_lyrics", "asr_transcript",
    "llm_token_ids", "token_ids", "fallback_raw0", "fallback_text", "fallback_texts",
    "first_text", "text_head", "text_tail", "first_ids", "last_ids", "loop_block_text", "loop_block_tokens", "abc_ids", "tokens_fed",
    "reference_text", "transcription", "raw_transcript",
}


def check_sensitive(obj, loc=""):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{loc}.{k}" if loc else k
            nk = k.casefold()
            allowed = ((nk == "target" and isinstance(v, str) and v.startswith("gfx"))
                       or (nk == "phonemes" and isinstance(v, (int, float)) and not isinstance(v, bool)))
            if nk in FORBIDDEN and not allowed:
                bad.append(here)
            else:
                bad += check_sensitive(v, here)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += check_sensitive(v, f"{loc}[{i}]")
    return bad


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def resolve_pointer(obj, pointer: str):
    cur = obj
    for part in pointer.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def close(a, b, rtol=1e-4):
    return abs(float(a) - float(b)) <= max(1e-9, rtol * max(abs(float(a)), abs(float(b)), 1.0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    args = ap.parse_args()
    pkg = Path(args.package)
    errors = []

    # 1. all JSON/JSONL under the package must be free of blocked structured fields
    for p in sorted(pkg.rglob("*")):
        if p.is_file() and p.name.lower().endswith(".jsonl.gz"):
            with gzip.open(p, "rt", encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        for issue in check_sensitive(json.loads(line)):
                            errors.append(f"blocked field {p.relative_to(pkg)}:{issue}")
            continue
        if not p.is_file() or p.suffix.lower() not in {".json", ".jsonl"}:
            continue
        try:
            objs = load_jsonl(p) if p.suffix.lower() == ".jsonl" else [load_json(p)]
        except Exception as exc:
            errors.append(f"invalid structured file {p}: {exc}")
            continue
        for obj in objs:
            for issue in check_sensitive(obj):
                errors.append(f"blocked field {p.relative_to(pkg)}:{issue}")

    # 2. 62 formal rows, paired 31 x 2
    formal_path = pkg / "evidence/formal/formal_requests_public.jsonl"
    rows = load_jsonl(formal_path) if formal_path.exists() else []
    if len(rows) != 62:
        errors.append(f"formal success row count is {len(rows)}, expected 62")
    ids = [r.get("formal_request_id") for r in rows]
    if len(set(ids)) != len(ids):
        errors.append("duplicate formal_request_id")
    by_variant = {"bf16": 0, "int8": 0}
    for r in rows:
        if r.get("variant") in by_variant:
            by_variant[r["variant"]] += 1
        if r.get("status") != "success":
            errors.append(f"non-success formal row {r.get('formal_request_id')}")
        if not r.get("audio_sha256") or not r.get("audio_duration_s"):
            errors.append(f"missing audio evidence {r.get('formal_request_id')}")
    if by_variant != {"bf16": 31, "int8": 31}:
        errors.append(f"variant counts {by_variant}, expected 31 each")
    specs = {(r.get("variant"), r.get("spec_id")) for r in rows}
    spec_ids = sorted({r.get("spec_id") for r in rows})
    if len(spec_ids) != 31:
        errors.append(f"unique spec_id count {len(spec_ids)}, expected 31")
    for sid in spec_ids:
        if ("bf16", sid) not in specs or ("int8", sid) not in specs:
            errors.append(f"missing paired spec {sid}")

    # 3. summary recomputation matches public rows
    summary_path = pkg / "evidence/formal/performance_summary.json"
    if not summary_path.exists():
        errors.append("missing performance_summary.json")
    else:
        summary = load_json(summary_path)
        if summary.get("formal_success_count") != 62:
            errors.append("performance_summary formal_success_count != 62")
        for variant in ("bf16", "int8"):
            vr = [r for r in rows if r["variant"] == variant]
            for metric in ("server_inference_s", "client_wall_s", "ar_total_seconds",
                           "nar_seconds", "vae_seconds", "rtf_server", "torch_peak_memory_mb"):
                vals = [float(r[metric]) for r in vr if r.get(metric) is not None]
                got = summary["variants"][variant]["metrics"][metric]["mean"]
                exp = sum(vals) / len(vals)
                if not close(got, exp, 1e-4):
                    errors.append(f"summary mismatch {variant}.{metric}.mean {got} vs {exp}")
        # full 40.96s subset present for both variants
        full = summary.get("full_40s", {}).get("variants", {})
        for v in ("bf16", "int8"):
            if full.get(v, {}).get("n", 0) < 1:
                errors.append(f"no full 40.96s requests for {v}")

    # 4. figures data files exist and stage means recompute from public rows
    fig_data = pkg / "blog/FIGURES/data"
    for req in ("fig1_stage_breakdown_40s.csv", "fig2_paired_speedup.csv",
                "fig3_peak_memory.csv", "fig4_audio_duration.csv"):
        if not (fig_data / req).exists():
            errors.append(f"missing figure data {req}")
    if (fig_data / "fig1_stage_breakdown_40s.csv").exists():
        with (fig_data / "fig1_stage_breakdown_40s.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sub = [r for r in rows if r["group"] == row["group"] and r["variant"] == row["variant"]
                       and r.get("audio_duration_s") is not None
                       and abs(float(r["audio_duration_s"]) - 40.958667) < 0.05]
                if not sub:
                    errors.append(f"fig1 row has no public rows: {row['group']} {row['variant']}")
                    continue
                for k in ("abc_seconds", "semantic_seconds", "nar_seconds", "vae_seconds"):
                    exp = sum(float(r[k]) for r in sub) / len(sub)
                    if not close(row[k], exp, 1e-4):
                        errors.append(f"fig1 mismatch {row['group']} {row['variant']} {k}")

    # 5. claims traceability
    claims_path = pkg / "blog/CLAIMS.csv"
    if not claims_path.exists():
        errors.append("missing blog/CLAIMS.csv")
    else:
        with claims_path.open(encoding="utf-8") as f:
            claims = list(csv.DictReader(f))
        if not claims:
            errors.append("CLAIMS.csv is empty")
        for claim in claims:
            ev = claim.get("evidence_file", "")
            ptr = claim.get("evidence_pointer", "")
            val = claim.get("claim_value", "")
            path = pkg / ev
            if not ev or not path.exists():
                errors.append(f"claim {claim.get('claim_id')} missing evidence file {ev}")
                continue
            try:
                obj = load_json(path) if path.suffix.lower() == ".json" else None
                if obj is None:
                    errors.append(f"claim {claim.get('claim_id')} evidence_file must be JSON")
                    continue
                raw = resolve_pointer(obj, ptr)
                if isinstance(raw, bool):
                    ok = str(val).strip().lower() == str(raw).lower()
                elif isinstance(raw, str):
                    ok = str(val) == raw
                else:
                    ok = close(val, raw, 1e-4)
                if not ok:
                    errors.append(f"claim {claim.get('claim_id')} value {val} != evidence {raw}")
            except Exception as exc:
                errors.append(f"claim {claim.get('claim_id')} pointer error: {exc}")

    if errors:
        print("VERIFY FAILED:")
        for e in errors[:100]:
            print(" -", e)
        return 1
    print(f"VERIFY PASS: 62 formal rows, 31 paired specs, {len(rows)} public numeric records, claims verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
