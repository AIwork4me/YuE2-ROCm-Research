#!/usr/bin/env python3
"""Run labeled diagnostic/ablation requests outside the 62 formal records."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Reuse the exact HTTP, audio and VRAM recording helpers of the formal runner.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_formal_experiments import (  # noqa: E402
    VramSampler, append_jsonl, audio_record, build_payload, parse_prompt,
    run_one, utcnow,
)
import requests  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--prompt-id", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ode-steps", type=int, default=2)
    ap.add_argument("--semantic-max-tokens", type=int, default=1024)
    ap.add_argument("--abc-max-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:30065")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--env-note", default="")
    args = ap.parse_args()
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    root = Path(args.protocol).resolve().parent.parent
    raw_dir = Path(args.raw_dir)
    wav_dir = raw_dir / "wavs" / "ablations"
    artifact_dir = raw_dir / "artifacts" / "ablations"
    wav_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log = Path(args.server_log)
    url = args.base_url.rstrip("/") + "/v1/audio/generations"
    health = requests.get(args.base_url.rstrip("/") + "/health", timeout=10)
    if health.status_code != 200:
        raise SystemExit("server not healthy")
    prompt = parse_prompt(root / protocol["prompt_files"][args.prompt_id]["file"])
    out_path = raw_dir / "ablation_records.jsonl"
    # one warmup request is recorded separately and never treated as ablation measurement
    warm_id = f"ablation_{args.label}_warmup"
    warm_payload = build_payload(
        {"cot": "full", "seed": args.seed + 1000, "ode_steps": args.ode_steps,
         "semantic_max_tokens": args.semantic_max_tokens, "abc_max_tokens": args.abc_max_tokens,
         "vae_core_frames": 1024, "vae_halo_frames": 16}, prompt, wav_dir, f"{warm_id}.wav")
    warm_payload["artifacts_dir"] = str(artifact_dir / warm_id)
    wrec = run_one(warm_payload, url, args.timeout, VramSampler(), log, raw_dir, warm_id, 1)
    wrec.update({"mode": "ablation_warmup", "variant": args.variant, "label": args.label})
    append_jsonl(raw_dir / "ablation_warmups.jsonl", wrec)
    print(f"[ablation warmup {args.label}] {wrec['status']} wall={wrec['client_wall_s']}s", flush=True)
    for i in range(1, args.repeats + 1):
        rid = f"ablation_{args.label}_{i:02d}"
        payload = build_payload(
            {"cot": "full", "seed": args.seed, "ode_steps": args.ode_steps,
             "semantic_max_tokens": args.semantic_max_tokens, "abc_max_tokens": args.abc_max_tokens,
             "vae_core_frames": 1024, "vae_halo_frames": 16}, prompt, wav_dir, f"{rid}.wav")
        payload["artifacts_dir"] = str(artifact_dir / rid)
        rec = run_one(payload, url, args.timeout, VramSampler(), log, raw_dir, rid, 1)
        rec.update({
            "mode": "ablation", "variant": args.variant, "label": args.label, "repeat": i,
            "started_utc": utcnow(), "env_note": args.env_note,
            "params": {"prompt_id": args.prompt_id, "seed": args.seed, "ode_steps": args.ode_steps,
                       "semantic_max_tokens": args.semantic_max_tokens,
                       "abc_max_tokens": args.abc_max_tokens,
                       "vae_core_frames": 1024, "vae_halo_frames": 16, "cot": "full"},
        })
        append_jsonl(out_path, rec)
        resp = rec.get("response") or {}
        print(f"[ablation {rid}] status={rec['status']} wall={rec['client_wall_s']}s "
              f"server={resp.get('inference_time_s')}s audio={rec.get('audio',{}).get('duration_s')}s",
              flush=True)
        if rec["status"] != "success":
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
