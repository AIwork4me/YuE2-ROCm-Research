#!/usr/bin/env python3
"""F07 v1.6 fixed-trajectory replay worker (R_legacy / B), timed and instrumented passes.

For each selected trajectory (real v1.4 WSB token sequence) and one arm:
  * timed pass: un-instrumented GraphAR forced decode; per-step wall (CUDA sync + perf_counter);
    first 16 decode steps are warmup (excluded); P50/P95 and total replay time from remaining steps.
  * instrumented pass: separate second pass (NOT used for timing) with CUDA-event pairs around
    the activation-quantization call region and the int8 linear GEMV call for steps [16,48).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

F = Path(__file__).resolve().parents[1]
A = F / "analysis/f07_v16"
STATE = Path("/home/rocm/yue2-int8-blog-1.4/state-v16/f07")
OUT = STATE / "replay"

WARMUP_STEPS = 16
INSTR_STEPS = 32


def sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    tmp.replace(path)


def note(msg):
    print(time.strftime("[%H:%M:%S]") + " " + msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["R_legacy", "B"], required=True)
    ap.add_argument("--trajs", default="", help="comma list of trajectory ids; empty=all")
    ap.add_argument("--max-steps", type=int, default=0, help="0=full (debug only)")
    ap.add_argument("--skip-instrumented", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    # arm-specific env MUST be set before importing the model / resolving dispatch
    if args.arm == "B":
        os.environ["SGLANG_YUE2_INT8_FUSED_QUANT"] = "1"
        os.environ.pop("SGLANG_YUE2_INT8_QUANT_REF", None)
    else:
        os.environ["SGLANG_YUE2_INT8_FUSED_QUANT"] = "0"
        os.environ["SGLANG_YUE2_INT8_QUANT_REF"] = "legacy"
    os.environ.setdefault("SGLANG_YUE2_INT8", "1")
    os.environ.setdefault("SGLANG_YUE2_INT8_SCOPE", "all")
    os.environ.setdefault("SGLANG_YUE2_INT8_LM_HEAD", "0")
    os.environ.setdefault("SGLANG_YUE2_INT8_KEEP_BF16", "*.v,17.down,9.down,16.down")
    os.environ.setdefault("SGLANG_YUE2_JIT_GEMV", "1")
    os.environ.setdefault("SGLANG_YUE2_FAST_SAMPLER", "1")
    os.environ.setdefault("SGLANG_YUE2_STEP_GRAPH", "1")
    os.environ.setdefault("SGLANG_YUE2_EAGER_DECODE", "auto")
    os.environ.setdefault("SGLANG_YUE2_VELOCITY_GRAPH", "1")

    import torch

    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.protocol import (ABC_END, CODEC_OFFSET, MUSIC_START,
                                                 SongRequest, token_prefixes)
    from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer
    import sglang.srt.models.yue2.int8_h128 as i8

    trajs = json.loads((A / "trajectories.json").read_text())
    tby = {t["trajectory_id"]: t for t in trajs}
    sel = [t.strip() for t in args.trajs.split(",") if t.strip()] or [t["trajectory_id"] for t in trajs]

    base_model = Path(os.environ.get("MODEL_ROOT", "/home/rocm/yue2-int8-blog-1.4/models")) / "YuE2-3B"
    vae_dir = Path(os.environ.get("SGLANG_YUE2_VAE_DIR", str(base_model.parent / "YuE2-Vae-legacy")))
    int8_model = Path("/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b")
    tokenizer = YuE2TextTokenizer(base_model / "qwen.tiktoken")

    t_load0 = time.perf_counter()
    rt = Yue2Runtime.from_paths(int8_model, vae_dir, torch.device("cuda"))
    load_seconds = time.perf_counter() - t_load0
    note("model loaded %.1fs arm=%s" % (load_seconds, args.arm))

    dispatch = i8.quant_dispatch()
    note("dispatch %s" % json.dumps({k: dispatch.get(k) for k in ("mode", "quant_ref", "fused", "symbol")}))

    for tid in sel:
        t = tby[tid]
        od = OUT / args.arm / tid
        timed_path = od / "timed.json"
        instr_path = od / "instrumented.json"
        if timed_path.is_file() and instr_path.is_file() and not args.force:
            note("skip existing %s %s" % (args.arm, tid))
            continue

        cdir = Path(t["candidate_dir"])
        req_raw = json.loads((cdir / "request.json").read_text())
        request = SongRequest(style=req_raw["style"], lyrics=req_raw["lyrics"], cot="full",
                              seed=831001, abc=None, cfg_scale=1.0, id="replay_" + tid)
        prefix = token_prefixes(request, tokenizer)
        abc_ids = [int(x) for x in np.load(cdir / "abc_tokens.npy", allow_pickle=False).reshape(-1)]
        sem_rel = [int(x) for x in np.load(cdir / "semantic.npy", allow_pickle=False).reshape(-1)]
        seq = abc_ids + [ABC_END, MUSIC_START] + [CODEC_OFFSET + x for x in sem_rel]
        seq_sha = sha_json(seq)
        prefix_sha = sha_json(prefix)
        if seq_sha != t["sequence_sha256"]:
            raise SystemExit("sequence hash mismatch %s: %s != %s" % (tid, seq_sha, t["sequence_sha256"]))
        if len(seq) != t["steps"]:
            raise SystemExit("step count mismatch %s: %d != %d" % (tid, len(seq), t["steps"]))
        nsteps = len(seq) - 1
        if args.max_steps:
            nsteps = min(nsteps, args.max_steps)
        note("TRAJ %s arm=%s seq=%d decode_steps=%d prefix=%d" % (tid, args.arm, len(seq), nsteps, len(prefix)))

        # ---------------- TIMED PASS ----------------
        t0 = time.perf_counter()
        g = GraphAR(rt.model, [prefix], max_tokens=len(seq) + 2, capture=True)
        logits = g.prefill()
        torch.cuda.synchronize()
        prefill_seconds = time.perf_counter() - t0
        top1 = [int(logits.argmax(dim=-1).item())]
        step_times = []
        for i in range(nsteps):
            token = int(seq[i])
            torch.cuda.synchronize()
            s = time.perf_counter()
            logits = g.step(token)
            torch.cuda.synchronize()
            dt = time.perf_counter() - s
            step_times.append(round(dt, 6))
            top1.append(int(logits.argmax(dim=-1).item()))
            if (i + 1) % 1024 == 0:
                note("  timed %s %d/%d" % (tid, i + 1, nsteps))
        g.close()
        del g
        gc.collect()
        torch.cuda.empty_cache()

        st = np.asarray(step_times, dtype=float)
        timed = st[WARMUP_STEPS:]
        timed_rec = {
            "schema": "yue2-v16-f07-replay-timed/1",
            "trajectory_id": tid, "arm": args.arm,
            "prompt_index": t["prompt_index"], "language": t["language"],
            "sequence_sha256": seq_sha, "prefix_sha256": prefix_sha,
            "prefix_tokens": len(prefix), "sequence_tokens": len(seq),
            "decode_steps": nsteps, "abc_tokens": len(abc_ids), "semantic_tokens": len(sem_rel),
            "load_seconds": round(load_seconds, 4), "prefill_seconds": round(prefill_seconds, 6),
            "warmup_steps_excluded": WARMUP_STEPS,
            "n_timed_steps": int(len(timed)),
            "step_times_s": step_times,
            "step_time_median_s": round(float(np.median(timed)), 6) if len(timed) else None,
            "step_time_p50_s": round(float(np.percentile(timed, 50)), 6) if len(timed) else None,
            "step_time_p95_s": round(float(np.percentile(timed, 95)), 6) if len(timed) else None,
            "step_time_mean_s": round(float(np.mean(timed)), 6) if len(timed) else None,
            "total_replay_time_s": round(float(timed.sum()), 6) if len(timed) else None,
            "full_step_sum_s": round(float(st.sum()), 6),
            "top1_sequence_sha256": sha_json(top1),
            "top1_sequence": top1,
            "top1_len": len(top1),
        }
        atomic_json(timed_path, timed_rec)
        note("TIMED %s %s median=%.2fms p95=%.2fms total=%.1fs" % (
            args.arm, tid, 1000 * np.median(timed), 1000 * np.percentile(timed, 95), timed.sum()))

        if args.skip_instrumented or nsteps <= WARMUP_STEPS:
            continue

        # ---------------- INSTRUMENTED PASS (separate from timing) ----------------
        mod = i8._module()
        try:
            orig_linear = mod.linear
        except Exception:
            orig_linear = getattr(mod, "linear")
        orig_quant = i8._quantize_activation_fast

        state = {"collect": False, "quant": [], "gemv": []}

        def timed_quant(x, h, mf):
            if not state["collect"]:
                return orig_quant(x, h, mf)
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            out = orig_quant(x, h, mf)
            e_ev.record()
            state["quant"].append((s_ev, e_ev))
            return out

        def timed_linear(out, xq, qw, xs, sw):
            if not state["collect"]:
                return orig_linear(out, xq, qw, xs, sw)
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            r = orig_linear(out, xq, qw, xs, sw)
            e_ev.record()
            state["gemv"].append((s_ev, e_ev))
            return r

        i8._quantize_activation_fast = timed_quant
        orig_module_fn = i8._module
        patch_mode = "module_attr"
        try:
            mod.linear = timed_linear
        except Exception:
            class _Proxy:
                def __getattr__(self, n):
                    return getattr(mod, n)
                def linear(self, *a):
                    return timed_linear(*a)
            i8._module = lambda: _Proxy()
            patch_mode = "module_proxy"
        try:
            nwin = min(INSTR_STEPS, nsteps - WARMUP_STEPS)
            # IMPORTANT: capture=False (eager decode) is required so the Python wrappers
            # (timed_quant / timed_linear) are actually invoked. In the graph-replayed timed
            # pass the CUDA graph replays kernels opaquely with no Python hooks.
            g2 = GraphAR(rt.model, [prefix], max_tokens=len(seq) + 2, capture=False)
            _ = g2.prefill()
            torch.cuda.synchronize()
            q_step_sums, g_step_sums = [], []
            q_step_counts, g_step_counts = [], []
            q_calls, g_calls = [], []
            s_wall = []
            for i in range(WARMUP_STEPS + nwin):
                state["collect"] = (i >= WARMUP_STEPS)
                state["quant"].clear(); state["gemv"].clear()
                torch.cuda.synchronize()
                tw0 = time.perf_counter()
                _ = g2.step(int(seq[i]))
                torch.cuda.synchronize()
                s_wall.append(round(time.perf_counter() - tw0, 6))
                if state["collect"]:
                    qv = [a.elapsed_time(b) for a, b in state["quant"]]
                    gv = [a.elapsed_time(b) for a, b in state["gemv"]]
                    q_step_sums.append(round(float(sum(qv)), 6))
                    g_step_sums.append(round(float(sum(gv)), 6))
                    q_step_counts.append(len(qv)); g_step_counts.append(len(gv))
                    q_calls.extend([round(float(x), 6) for x in qv])
                    g_calls.extend([round(float(x), 6) for x in gv])
                if (i + 1) % 16 == 0:
                    note("  instr %s %d/%d" % (tid, i + 1, WARMUP_STEPS + nwin))
            g2.close()
            del g2
            record = {
                "schema": "yue2-v16-f07-replay-instrumented/1",
                "trajectory_id": tid, "arm": args.arm,
                "window_start_step": WARMUP_STEPS, "window_steps": int(nwin),
                "quant_call_count_per_step_mean": round(float(np.mean(q_step_counts)), 2),
                "gemv_call_count_per_step_mean": round(float(np.mean(g_step_counts)), 2),
                "quant_call_ms_mean": round(float(np.mean(q_calls)), 6) if q_calls else None,
                "quant_call_ms_median": round(float(np.median(q_calls)), 6) if q_calls else None,
                "quant_call_ms_p95": round(float(np.percentile(q_calls, 95)), 6) if q_calls else None,
                "gemv_call_ms_mean": round(float(np.mean(g_calls)), 6) if g_calls else None,
                "gemv_call_ms_median": round(float(np.median(g_calls)), 6) if g_calls else None,
                "gemv_call_ms_p95": round(float(np.percentile(g_calls, 95)), 6) if g_calls else None,
                "quant_step_ms_mean": round(float(np.mean(q_step_sums)), 6),
                "quant_step_ms_median": round(float(np.median(q_step_sums)), 6),
                "gemv_step_ms_mean": round(float(np.mean(g_step_sums)), 6),
                "gemv_step_ms_median": round(float(np.median(g_step_sums)), 6),
                "quant_step_sums_ms": q_step_sums,
                "gemv_step_sums_ms": g_step_sums,
                "quant_step_counts": q_step_counts,
                "gemv_step_counts": g_step_counts,
                "quant_call_ms": q_calls,
                "gemv_call_ms": g_calls,
                "instrumented_step_wall_s": s_wall,
                "note": "CUDA-event stream-elapsed sub-stage timing; separate instrumented pass; never used for timed AR step latency/total replay time",
            }
            atomic_json(instr_path, record)
            note("INSTR %s %s quant_step=%.3fms gemv_step=%.3fms q_calls=%d g_calls=%d" % (
                args.arm, tid, float(np.mean(q_step_sums)), float(np.mean(g_step_sums)),
                int(round(np.mean(q_step_counts))), int(round(np.mean(g_step_counts)))))
        finally:
            i8._quantize_activation_fast = orig_quant
            try:
                mod.linear = orig_linear
            except Exception:
                pass
            i8._module = orig_module_fn

    note("replay runner done arm=%s trajs=%s" % (args.arm, sel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
