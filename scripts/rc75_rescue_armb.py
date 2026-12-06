#!/usr/bin/env python3
"""RC7.5 F00.2: lossless WAV -> FLAC re-encode of the historical armB set.

The 384 historical Arm B candidates are 16-bit PCM WAVs (48 kHz stereo)
that occupy ~16 GiB of a 25 GiB NFS quota. FLAC preserves the exact PCM
samples. Every file is re-encoded only after a byte-exact PCM comparison
between the WAV decode and the FLAC decode; the original WAV SHA-256, PCM
SHA-256, FLAC SHA-256 and sizes are published to an append-only NFS receipt
before the WAV is removed. A crash leaves either the WAV or a verified FLAC
plus receipt; the operation is resumable and idempotent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

FFMPEG = Path("/data/yue2/evaluators/wsb_eval_rocm/bin/ffmpeg")
PCM_ARGS = ["-f", "s16le", "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "2", "-"]


def sha256_stream(proc_stdout) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    for block in iter(lambda: proc_stdout.read(8 << 20), b""):
        h.update(block)
        n += len(block)
    return h.hexdigest(), n


def pcm_sha(path: Path) -> tuple[str, int]:
    p = subprocess.Popen([str(FFMPEG), "-v", "error", "-i", str(path), *PCM_ARGS],
                         stdout=subprocess.PIPE)
    digest, n = sha256_stream(p.stdout)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg decode failed rc={rc}: {path}")
    return digest, n


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_done(receipt: Path) -> set[str]:
    done = set()
    if receipt.is_file():
        for line in receipt.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "VERIFIED" and Path(r["final_path"]).is_file():
                done.add(r["source"])
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path,
                    default=Path("/workspace/armB_full_20261119T015756Z"))
    ap.add_argument("--receipt", type=Path,
                    default=Path("/workspace/rc75/recovery/armb_wav_to_flac_receipts.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(a.receipt)
    wavs = sorted(a.dir.glob("*.wav"))
    if a.limit:
        wavs = wavs[:a.limit]
    print(f"wav={len(wavs)} already_verified={len(done)}", flush=True)
    for i, wav in enumerate(wavs, 1):
        if wav.name in done:
            continue
        final = wav.with_suffix(".flac")
        tmp = wav.with_name(f".tmp-{os.getpid()}-{wav.stem}.flac")
        t0 = time.time()
        rec = {"schema": "rc75-armb-lossless-reencode/1",
               "source": wav.name, "final_path": str(final),
               "encoder": "ffmpeg flac compression_level=8",
               "source_bytes": wav.stat().st_size}
        try:
            rec["wav_sha256"] = sha256_file(wav)
            rec["pcm_sha256"], rec["pcm_bytes"] = pcm_sha(wav)
            subprocess.run([str(FFMPEG), "-v", "error", "-y", "-i", str(wav),
                            "-c:a", "flac", "-compression_level", "8", str(tmp)],
                           check=True)
            with tmp.open("rb") as f:
                os.fsync(f.fileno())
            rec["flac_bytes"] = tmp.stat().st_size
            rec["flac_sha256"] = sha256_file(tmp)
            rec["pcm_sha256_flac"], rec["pcm_bytes_flac"] = pcm_sha(tmp)
            if (rec["pcm_sha256"], rec["pcm_bytes"]) != (rec["pcm_sha256_flac"],
                                                         rec["pcm_bytes_flac"]):
                raise RuntimeError("PCM mismatch after FLAC encode")
            os.replace(tmp, final)
            fsync_dir(a.dir)
            rec["status"] = "VERIFIED"
            rec["saved_bytes"] = rec["source_bytes"] - rec["flac_bytes"]
            rec["elapsed_s"] = round(time.time() - t0, 2)
            with a.receipt.open("a") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
            wav.unlink()
            fsync_dir(a.dir)
            if i % 20 == 0 or i == len(wavs):
                print(f"[{i}/{len(wavs)}] {wav.name} saved={rec['saved_bytes']} "
                      f"elapsed={rec['elapsed_s']}s", flush=True)
        except Exception as exc:  # noqa: BLE001 - fail closed, retain WAV
            if tmp.exists():
                tmp.unlink()
            rec.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
            with a.receipt.open("a") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(f"[{i}] FAILED {wav.name}: {exc}", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
