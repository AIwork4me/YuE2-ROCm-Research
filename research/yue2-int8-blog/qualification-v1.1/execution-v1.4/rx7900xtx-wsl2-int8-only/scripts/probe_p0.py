#!/usr/bin/env python3
"""v1.4 P0 developer-demo probe: one real server + N full-shape requests.

This is an excluded probe ledger (state-v14/probes/p0), not a formal WSB slot.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time, signal, hashlib
from pathlib import Path

D = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(D / "scripts"))
import run_mechanism as rm

STATE = Path(os.environ.get("YUE2_QUAL_STATE", "/home/rocm/yue2-int8-blog-1.4/state-v14"))
WS = Path("/mnt/c/Users/Rocm/Desktop/YuE2")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30085)
    ap.add_argument("--requests", type=int, default=1)
    ap.add_argument("--outdir", type=Path, default=STATE / "probes" / "p0")
    ap.add_argument("--timeout", type=float, default=2400)
    ap.add_argument("--seed", type=int, default=831001)
    ap.add_argument("--abc-max", type=int, default=128)
    ap.add_argument("--sem-max", type=int, default=1024)
    ap.add_argument("--sem-cycle", default="", help="comma-separated semantic_max cycle for shape-switch probe")
    ap.add_argument("--ode-steps", type=int, default=32)
    ap.add_argument("--tag", default="p0")
    a = ap.parse_args()
    out = a.outdir
    out.mkdir(parents=True, exist_ok=True)
    (out / "server").mkdir(exist_ok=True)
    (out / "requests").mkdir(exist_ok=True)
    log_path = out / "server" / "server.log"
    ws_log = WS / "ops_logs" / f"{a.tag}_gpu_sampler.jsonl"
    ws_log.parent.mkdir(parents=True, exist_ok=True)
    ws_log_wsl = ws_log
    ws_log_win = "C:\\Users\\Rocm\\Desktop\\YuE2\\ops_logs\\" + ws_log.name
    if ws_log_wsl.exists():
        ws_log_wsl.unlink()
    sampler = None
    try:
        ps = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
        sampler = subprocess.Popen(
            [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             r"C:\Users\Rocm\Desktop\YuE2\gpu_mem_sampler.ps1",
             "-Out", ws_log_win, "-IntervalMs", "1000"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print("WARN could not start windows sampler:", repr(e), flush=True)

    identity = None
    proc = None
    try:
        t0 = time.time()
        proc, identity = rm.start_server("B", Path(os.environ["SGLANG_YUE2_VAE_DIR"]),
                                         out / "server", log_path, a.port, dict(os.environ))
        print(f"[server ready] {time.time()-t0:.1f}s pid={proc.pid}", flush=True)
        (out / "server" / "server_identity.json").write_text(json.dumps(identity, indent=2) + "\n")
        errs = rm.identity_checks(identity, "B",
                                  "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044")
        print("identity_checks:", errs, flush=True)
        if errs:
            raise SystemExit(3)
        prompt = rm.parse_prompt(Path(os.environ["YUE2_UPSTREAM_SONG"]))
        sem_cycle = [int(x) for x in a.sem_cycle.split(",") if x.strip()]
        summary = []
        for idx in range(a.requests):
            sem_max = sem_cycle[idx % len(sem_cycle)] if sem_cycle else a.sem_max
            rdir = out / "requests" / f"r{idx}"
            rdir.mkdir(parents=True, exist_ok=True)
            payload = {
                "style": prompt["style"], "lyrics": prompt["lyrics"],
                "cot": "full", "cfg_scale": 1.0, "abc": None,
                "seed": a.seed, "ode_steps": a.ode_steps,
                "abc_max_tokens": a.abc_max, "semantic_max_tokens": sem_max,
                "vae_core_frames": 1024, "vae_halo_frames": 16,
                "output_path": str(rdir), "output_file_name": "audio.wav",
                "artifacts_dir": str(rdir / "artifacts"),
                "id": f"{a.tag}_r{idx}",
            }
            (rdir / "request_payload.json").write_text(json.dumps(payload, indent=2) + "\n")
            t = time.perf_counter()
            status, resp = rm.http_json(f"http://127.0.0.1:{a.port}/v1/audio/generations", payload, timeout=a.timeout)
            wall = time.perf_counter() - t
            (rdir / "response.json").write_text(json.dumps(resp, indent=2) + "\n")
            wav = rdir / "audio.wav"
            rec = {"request": idx, "semantic_max_tokens": sem_max, "http_status": status, "client_wall_s": round(wall, 6),
                   "wav_exists": wav.is_file(), "wav_bytes": wav.stat().st_size if wav.is_file() else None,
                   "has_timing": bool(isinstance(resp, dict) and resp.get("yue2_timing")),
                   "yue2_nar_fast": resp.get("yue2_nar_fast") if isinstance(resp, dict) else None,
                   "inference_time_s": resp.get("inference_time_s") if isinstance(resp, dict) else None,
                   "peak_memory_mb": resp.get("peak_memory_mb") if isinstance(resp, dict) else None}
            if isinstance(resp, dict) and resp.get("yue2_timing"):
                tt = resp["yue2_timing"]
                rec["timing"] = {k: tt.get(k) for k in ("abc", "semantic", "total_seconds")}
                rec["stage_seconds"] = resp.get("yue2_stage_seconds")
                rec["stop_counts"] = {ph: {k: (tt.get(ph) or {}).get(k) for k in ("output_tokens", "content_tokens", "truncated")} for ph in ("abc", "semantic")}
            summary.append(rec)
            print("REQUEST", json.dumps(rec, ensure_ascii=False)[:2000], flush=True)
            if status != 200 or not wav.is_file():
                break
            time.sleep(1)
        (out / "probe_summary.json").write_text(json.dumps({"tag": a.tag, "utc": now(), "requests": summary}, indent=2) + "\n")
    finally:
        if proc is not None:
            rm.stop_process(proc)
            print("[server stopped]", flush=True)
        if sampler is not None:
            try: sampler.terminate(); sampler.wait(timeout=10)
            except Exception: pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
