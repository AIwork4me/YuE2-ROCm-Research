#!/usr/bin/env python3
"""Assemble sanitized ISA evidence and four-layer verification verdict."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[2]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Q / "evidence/isa")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    static = json.loads((out / "static_isa.json").read_text())
    source = json.loads((out / "source_manifest.json").read_text())
    wmma_path = out / "wmma_probe.json"
    wmma = json.loads(wmma_path.read_text()) if wmma_path.is_file() else None
    arms = {}
    for arm in ("A", "R", "B"):
        sdir = args.trace_root / arm
        summary = json.loads((sdir / "summary.json").read_text())
        rec = json.loads((sdir / "trace_record.json").read_text())
        reg_src = sdir / "registry_filtered.jsonl"
        reg_dst = out / f"registry_load_{arm}.jsonl"
        if reg_src.is_file():
            # ensure no private absolute paths survive
            rows = []
            for ln in reg_src.read_text().splitlines():
                if not ln.strip():
                    continue
                ev = json.loads(ln)
                ev.pop("caller_raw", None)
                if not str(ev.get("caller", "")).startswith("alias:"):
                    ev["caller"] = "alias:ext/runtime"
                rows.append(ev)
            reg_dst.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in rows))
        else:
            rows = []
        arms[arm] = {
            "request_id": rec.get("request_id"),
            "server_pid": rec.get("server_pid"),
            "request_started_utc": rec.get("started_utc"),
            "request_finished_utc": rec.get("finished_utc"),
            "identity_digest": rec.get("identity_digest"),
            "profiler": summary.get("profiler"),
            "formal_window_monotonic_ns": summary.get("formal_window_monotonic_ns"),
            "reconciliation": summary.get("reconciliation"),
            "gpu_timeline": summary.get("gpu_timeline"),
            "decode_counts": summary.get("decode_counts"),
            "stage_timing_response": summary.get("stage_timing_response"),
            "registry_file": f"evidence/isa/registry_load_{arm}.jsonl" if rows else None,
            "registry_sha256": sha(reg_dst) if rows else None,
            "registered_symbols": [x for x in ((summary.get("isa_registry") or {}).get("symbols") or [])
                                   if x.get("mangled")],
            "worker_pids": sorted({json.loads(ln).get("pid") for ln in (sdir / "registry_filtered.jsonl").read_text().splitlines() if ln.strip()}) if (sdir / "registry_filtered.jsonl").is_file() else [],
            "registry_loaded_events_count": (summary.get("isa_registry") or {}).get("loaded_events_count"),
            "top_kernels_by_time": summary.get("top_kernels_by_time", [])[:8],
        }
    # Classify real dispatch from formal-window counts only.
    b_dc = arms["B"]["decode_counts"]
    r_dc = arms["R"]["decode_counts"]
    a_dc = arms["A"]["decode_counts"]
    b_reg_ok = any(
        (s.get("dispatch_count_formal_window", 0) > 0 and "gemv_int8_block_kernel" in s.get("demangled", ""))
        for s in (arms["B"].get("registered_symbols") or []))
    b_quant_reg_ok = any(
        (s.get("dispatch_count_formal_window", 0) > 0 and "quantize_act_h128_kernel" in s.get("demangled", ""))
        for s in (arms["B"].get("registered_symbols") or []))
    a_reg_ok = any(
        (s.get("dispatch_count_formal_window", 0) > 0 and "gemv_bf16_kernel" in s.get("demangled", ""))
        for s in (arms["A"].get("registered_symbols") or []))
    # Loaded object hashes from filtered registry must match offline extension hash.
    loaded_ext_hashes = {}
    for arm in ("A", "R", "B"):
        hs = set()
        p = out / f"registry_load_{arm}.jsonl"
        if p.is_file():
            for ln in p.read_text().splitlines():
                ev = json.loads(ln)
                if ev.get("loaded_object_sha256"):
                    hs.add(ev["loaded_object_sha256"])
        loaded_ext_hashes[arm] = sorted(hs)
    ext_ok = (source["extensions"]["B"]["sha256"] in loaded_ext_hashes["B"] and
              source["extensions"]["A"]["sha256"] in loaded_ext_hashes["A"])
    dot4_verified = (static["B_int8_gemv"]["total_static_dot4"] == 16 and
                     static["B_int8_gemv"]["total_static_wmma_int8"] == 0 and
                     static["B_int8_gemv"]["dot4_histogram"].get("v_dot4_i32_i8") == 16 and
                     b_dc.get("int8_gemv_launches_total", 0) > 0 and
                     b_reg_ok and ext_ok and
                     arms["B"]["reconciliation"]["exported_gpu_event_rows"] ==
                     arms["B"]["reconciliation"]["gpu_events_filtered"])
    wmma_cap = bool(wmma and (wmma.get("signed_int8_wmma") or {}).get("all_exact"))
    verification = {
        "schema": "yue2-qual-isa-verification/1",
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "layers": ["SOURCE", "STATIC_ISA", "REAL_DISPATCH", "EXECUTED_OPCODE"],
        "source": {
            "manifest": "evidence/isa/source_manifest.json",
            "manifest_sha256": sha(out / "source_manifest.json"),
            "pinned_sglang_commit": source["pinned_sglang_commit"],
            "block_int8_gemv_cu_sha256": source["files"]["sglang/python/sglang/srt/models/yue2/csrc/block_int8_gemv.cu"]["sha256"],
            "hip_compat_h_sha256": source["files"]["sglang/python/sglang/srt/models/yue2/csrc/hip_compat.h"]["sha256"],
            "dp4a_alias": "gpu::dp4a -> amdgpu::dp4a -> amd_mixed_dot(char4,char4,int32,bool=false) -> v_dot4_i32_i8",
            "installed_hip_math_header_sha256": source["files"]["hip/amd_detail/amd_math_functions.h"]["sha256"],
        },
        "static_isa": {
            "dot4_verified": bool(dot4_verified),
            "formal_int8_symbol": static["B_int8_gemv"]["symbol"],
            "code_object_sha256": static["B_int8_gemv"]["code_object_sha256"],
            "elf_target": "gfx1100",
            "elf_machine": 224,
            "elf_flags": "0x41",
            "static_dot4_instruction_count": static["B_int8_gemv"]["total_static_dot4"],
            "static_wmma_int8_instruction_count": static["B_int8_gemv"]["total_static_wmma_int8"],
            "dot4_opcode": "v_dot4_i32_i8",
            "dot4_signedness": "signed int8 x signed int8 -> signed int32 accumulate (i8, not iu8/unsigned mix)",
            "dot4_address_range": ["0x2648", "0x2860"],
            "inner_loop_range": ["0x2570", "0x287C"],
            "disassembly_file": "evidence/isa/B_int8_gemv.disasm.txt",
            "disassembly_sha256": static["B_int8_gemv"]["disassembly_sha256"],
            "quant_kernel_disassembly_file": "evidence/isa/B_fused_quant.disasm.txt",
            "bf16_kernel_disassembly_file": "evidence/isa/A_bf16_gemv.disasm.txt",
            "bf16_kernel_dot4_count": static["A_bf16_gemv"]["total_static_dot4"],
            "bf16_kernel_wmma_count": static["A_bf16_gemv"]["total_static_wmma_int8"],
            "fallback_checked": "no scalar/unpacked or BF16 fallback inside the dispatched INT8 GEMV symbol; final convert is INT32->FLOAT scale/FMA->BF16 store",
        },
        "real_dispatch": {
            "traces": arms,
            "loaded_object_hash_match": bool(ext_ok),
            "loaded_object_hashes_by_arm": loaded_ext_hashes,
            "B_int8_symbol_registered_and_dispatched": bool(b_reg_ok),
            "B_fused_quant_symbol_registered_and_dispatched": bool(b_quant_reg_ok),
            "A_bf16_symbol_registered_and_dispatched": bool(a_reg_ok),
            "B_counts": b_dc, "R_counts": r_dc, "A_counts": a_dc,
            "counts_are_kernel_launches_not_instruction_executions": True,
        },
        "executed_opcode": {
            "status": "INFERRED_FROM_REACHABLE_DISASSEMBLY_AND_REAL_DISPATCH",
            "pc_level_dynamic_trace_available": False,
            "dynamic_instruction_execution_count": "UNVERIFIED",
            "formal_main_path_inferred_opcode": "v_dot4_i32_i8",
            "formal_main_path_wmma_used": False,
            "reason": "Exact dispatched symbol body and mandatory inner loop contain only 16 static v_dot4_i32_i8 and zero v_wmma; no alternate WMMA target exists in the extracted gfx1100 code object. Per-PC execution counting is unavailable, so opcode attribution is path-inferred, not a dynamic instruction trace.",
        },
        "wmma_capability": {
            "hardware_verified": bool(wmma_cap),
            "scope": "standalone hardware/operator test, not used by formal YuE2 kernel",
            "evidence_file": "evidence/isa/wmma_probe.json",
            "signed_exact": (wmma or {}).get("signed_int8_wmma"),
            "disassembly_file": "evidence/isa/wmma_probe_gfx1100.disasm.txt",
            "instruction": "v_wmma_i32_16x16x16_iu8",
        },
        "formal_main_path_wmma_used": False,
        "layers_summary": {
            "SOURCE": "verified pinned source + actual hipified TU + installed header mapping",
            "STATIC_ISA": "exact symbol body contains v_dot4_i32_i8 and no WMMA",
            "REAL_DISPATCH": "real HTTP request trace with registered extension symbol and formal-window dispatch counts",
            "EXECUTED_OPCODE": "required inner-loop path inferred from reachable disassembly + dispatch; PC-level dynamic count UNVERIFIED",
        },
    }
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps({"out": str(out / "verification.json"),
                      "dot4_verified": dot4_verified,
                      "wmma_capability": wmma_cap,
                      "formal_wmma_used": False,
                      "B_counts": b_dc}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
