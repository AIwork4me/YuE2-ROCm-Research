"""Measure first and subsequent requests on a mission-owned loopback server."""

import argparse
from email.parser import BytesParser
from email import policy
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
import uuid
import wave

from cold_baseline import baseline_request, digest, inspect_wave, stage_receipt


OPENER = build_opener(ProxyHandler({}))


def request(url, body=None):
    req = Request(url, data=body, headers={"Content-Type": "application/json"} if body else {})
    with OPENER.open(req, timeout=60) as response:
        return response.headers["Content-Type"], response.read()


def run_job(base, data, timeout):
    start = time.perf_counter()
    job = json.loads(request(base + "/synth", data)[1])["id"]
    if not job or not all(c.isascii() and (c.isalnum() or c in "-_") for c in job):
        raise ValueError("Invalid server job ID")
    url = base + "/job?id=" + job
    while time.perf_counter() - start < timeout:
        status = json.loads(request(url)[1])["status"]
        if status == "done":
            content_type, body = request(url + "&result=1")
            return job, time.perf_counter() - start, content_type, body
        if status != "running":
            raise ValueError(f"Job {job} terminal status {status}")
        time.sleep(0.2)
    raise TimeoutError(f"Job {job} exceeded {timeout:g} seconds")


def extract_wave(content_type, body):
    envelope = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii")
    message = BytesParser(policy=policy.default).parsebytes(envelope + body)
    audio = [part for part in message.iter_parts() if part.get_content_type() == "audio/wav"]
    if message.defects or len(audio) != 1:
        raise ValueError("Expected a single WAV part and valid multipart boundaries")
    return audio[0].get_payload(decode=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "model", "vae", "request", "output-root"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--slot", required=True)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--ad-hoc", action="store_true", help="Run an unpublished request outside the baseline roster")
    a = p.parse_args()
    if "HSA_OVERRIDE_GFX_VERSION" in os.environ or a.repeats < 2:
        p.error("Require two or more runs and no architecture override")
    engine, model, vae = (x.resolve() for x in (a.engine, a.model, a.vae))
    data = baseline_request(a.request, a.slot, a.ad_hoc)
    identity = {"binary_hash": digest(engine), "model_hash": digest(model), "vae_hash": digest(vae),
                "input_hash": digest(a.request)}
    run = uuid.uuid4().hex
    out = a.output_root.resolve() / run
    out.mkdir(parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [str(engine), "--device", "ROCm0", "--host", "127.0.0.1", "--port", str(port),
               "--model", str(model), "--vae", str(vae)]
    logfile = out / "engine.log"
    failures = 0
    with logfile.open("xb") as stream:
        launch = time.perf_counter()
        start_error = None
        try:
            proc = subprocess.Popen(command, cwd=engine.parent, stdout=stream, stderr=subprocess.STDOUT)
        except OSError as exc:
            proc = None
            start_error = str(exc)
        try:
            for index in range(a.repeats):
                attempt = out / str(index)
                attempt.mkdir()
                receipt = {**identity, "mission_id": "YR-PERF-1.0",
                           "experiment_id": "AD_HOC" if a.ad_hoc else "WP01-loopback-server",
                           "run_id": run, "attempt_id": f"{run}-{index}", "roster_slot_id": a.slot,
                           "thermals": "server_first_request" if index == 0 else "server_warm_process"}
                try:
                    if start_error:
                        raise ValueError(start_error)
                    if failures or proc.poll() is not None:
                        raise ValueError("Server session terminated before this slot could run")
                    if index == 0:
                        while True:
                            try:
                                request(base + "/health")
                                break
                            except URLError:
                                if proc.poll() is not None or time.perf_counter() - launch > 20:
                                    raise
                                time.sleep(0.1)
                        receipt["server_ready_seconds"] = time.perf_counter() - launch
                    offset = 0 if index == 0 else logfile.stat().st_size
                    job, seconds, content_type, result = run_job(base, data, a.timeout)
                    receipt.update(server_job_id=job, client_generation_seconds=seconds)
                    audio = attempt / "song.wav"
                    audio.write_bytes(extract_wave(content_type, result))
                    receipt.update(inspect_wave(audio))
                    receipt["rtf"] = seconds / receipt["audio_seconds"]
                    with logfile.open("rb") as log:
                        log.seek(offset)
                        trace = log.read()
                    trace_text = trace.decode("utf-8", errors="replace")
                    (attempt / "engine.log").write_bytes(trace)
                    observed_jobs = re.findall(r"^\[Server\] Job ([0-9a-f]+):", trace_text, re.MULTILINE)
                    if observed_jobs != [job]:
                        raise ValueError("Server trace does not match the submitted job ID")
                    receipt["pipeline"] = stage_receipt(trace_text)
                    receipt["status"] = "OUTPUT_OBSERVED"
                except (ValueError, OSError, EOFError, wave.Error) as exc:
                    failures += 1
                    receipt.update(status="FAILED", error=str(exc))
                finally:
                    (attempt / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
            if proc is not None:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    print(out)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
