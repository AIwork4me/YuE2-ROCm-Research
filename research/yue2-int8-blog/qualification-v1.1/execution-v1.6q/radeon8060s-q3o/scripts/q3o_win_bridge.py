#!/usr/bin/env python3
"""WSL2 control-plane side of the R3 bridge (mission §5) — runs inside the frozen evaluator process.

The frozen WildSongBench evaluator (wsb_eval.py / mot_infer.eval_worker / wsb_q3o.PaperQ3OScorer /
eval_control.open_format_judge) stays byte-identical and hash-gated. Only the judge ENGINE is swapped, at the
frozen `llm.generate` boundary, exactly where the ROCm engines were swapped before:

    PaperQ3OScorer.score(row)                       (frozen)
      -> LocalVllmQwenJudge.judge_score             (frozen: _build_audio_input = chat template + process_mm_info)
        -> _generate_text(inp)                      (frozen)
          -> self.llm.generate([inp], sampling)     <-- BridgeEngine: send prompt + PCM to the Windows worker
             ... real Qwen3-Omni BF16 inference on the Radeon 8060S, Windows native ROCm ...
          <- {text, token_ids, finish_reason, metrics, canary, hashes}
      <- result parsed / weighted / key-overridden by the frozen scorer in WSL2

Verified per request (mission §5 "逐项校验"): MP3 sha256 (frozen scorer), decoded PCM sha256 and sample count
(both sides independently), prompt sha256 (both sides), input token ids (worker) and their sha256, feature
frames, sampling parameters, generated token ids + text (control re-decodes the ids with its own tokenizer and
requires equality), finish_reason, engine variant, runtime fingerprint, platform canary.

TCP: the control plane listens on 127.0.0.1 (WSL2); the Windows worker connects out (Windows -> 127.0.0.1 is
forwarded into WSL2). The WSL -> Windows direction is blocked by the Hyper-V firewall; nothing is changed there.
The control process never creates a HIP/GPU context (headless; see q3o_rocm_runner_win.py)."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

import q3o_rocm_engine_v15 as frozen  # verbatim frozen module (RequestOutput / CompletionOutput / ShimSamplingParams)

FRAME_MAGIC = b"Q3OW"
MODEL_IDENTITY = "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695"
HOP_LENGTH = 160
SAMPLING_RATE = 16000


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class BridgeError(RuntimeError):
    pass


class _Conn:
    def __init__(self, sock):
        self.sock = sock; self.lock = threading.Lock(); self.n_req = 0; self.n_bytes_out = 0

    def _send_frame(self, payload: bytes):
        with self.lock:
            self.sock.sendall(FRAME_MAGIC + struct.pack("<Q", len(payload)) + payload)

    def send(self, obj):
        self._send_frame(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def send_request(self, obj, buffers: list[bytes]):
        self._send_frame(json.dumps(obj, ensure_ascii=False).encode("utf-8"))
        for b in buffers:
            self._send_frame(b)

    def _recv_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(min(1 << 22, n - len(buf)))
            if not chunk:
                raise BridgeError("bridge closed by the Windows worker")
            buf.extend(chunk)
        return bytes(buf)

    def recv(self) -> dict:
        hdr = self._recv_exact(12)
        if hdr[:4] != FRAME_MAGIC:
            raise BridgeError("bad frame magic from the worker")
        (n,) = struct.unpack("<Q", hdr[4:])
        if n > (1 << 31):
            raise BridgeError(f"frame too large: {n}")
        return json.loads(self._recv_exact(n).decode("utf-8"))


class BridgeServer:
    """Listens on 127.0.0.1:port inside WSL2; accepts ONE worker connection; request/response with PROGRESS
    frames journaled. Thread-safe: one request at a time (max_num_seqs = 1 in the frozen protocol)."""

    def __init__(self, port: int, token: str, journal=None, host: str = "127.0.0.1", ready_file: str | None = None):
        self.host, self.port, self.token, self.journal = host, port, token, journal
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port)); self.sock.listen(2)
        self.conn: _Conn | None = None
        self.worker: dict[str, Any] = {}
        self._req_lock = threading.Lock()
        self.n_requests = 0
        if ready_file:
            Path(ready_file).write_text(json.dumps({"host": host, "port": port, "pid": os.getpid(), "utc": utcnow()}), encoding="utf-8")

    def _log(self, ev):
        if self.journal is not None:
            self.journal({"event": "bridge_" + ev.pop("event"), **ev})

    def wait_worker(self, timeout_s: float = 3600.0) -> dict:
        self.sock.settimeout(timeout_s)
        self._log({"event": "listening", "host": self.host, "port": self.port})
        sock, addr = self.sock.accept()
        sock.settimeout(None); sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn = _Conn(sock)
        hello = conn.recv()
        if hello.get("type") != "HELLO" or hello.get("protocol") != 1:
            raise BridgeError(f"expected HELLO, got {str(hello)[:200]}")
        if hello.get("token") != self.token:
            conn.send({"type": "REJECT", "reason": "bad token"}); raise BridgeError("worker presented a wrong bridge token")
        self.worker = {k: v for k, v in hello.items() if k != "token"}  # the token never leaves the two endpoints
        self.conn = conn
        conn.send({"type": "HELLO_ACK", "protocol": 1, "control_pid": os.getpid(), "accepted_utc": utcnow()})
        self._log({"event": "worker_accepted", "addr": list(addr), "worker_pid": hello.get("worker_pid"),
                   "runtime_fingerprint_sha256": hello.get("runtime_fingerprint_sha256"),
                   "engine_variant": (hello.get("engine_identity") or {}).get("variant"),
                   "resident_layers": (hello.get("placement") or {}).get("resident_layers"),
                   "streamed_layer_count": (hello.get("placement") or {}).get("streamed_layer_count")})
        return hello

    def request(self, req: dict, buffers: list[bytes], timeout_s: float = 3600.0) -> dict:
        if self.conn is None:
            raise BridgeError("no worker connected")
        with self._req_lock:
            self.n_requests += 1
            self.conn.sock.settimeout(timeout_s)
            self.conn.send_request(req, buffers)
            self.conn.n_bytes_out += sum(len(b) for b in buffers)
            while True:
                resp = self.conn.recv()
                if resp.get("type") == "PROGRESS":
                    self._log({"event": "progress", "id": req.get("id"), **{k: v for k, v in resp.items() if k != "type"}})
                    if self.progress_hook is not None:
                        self.progress_hook(resp)
                    continue
                if resp.get("type") == "RESULT" and resp.get("id") == req.get("id"):
                    return resp
                if resp.get("type") in ("ERROR",):
                    raise BridgeError(f"worker error: {resp.get('error')}")
                raise BridgeError(f"unexpected frame: {str(resp)[:200]}")

    progress_hook = None

    def ping(self) -> dict:
        with self._req_lock:
            self.conn.send({"type": "PING"})
            return self.conn.recv()

    def shutdown(self):
        try:
            if self.conn is not None:
                with self._req_lock:
                    self.conn.send({"type": "SHUTDOWN"})
        except Exception:  # noqa: BLE001
            pass


class BridgeEngine:
    """`.llm` shim with the frozen HfGenerateEngine.generate() contract (same request objects in, same
    RequestOutput/CompletionOutput objects out). The arithmetic happens in the Windows worker."""

    def __init__(self, server: BridgeServer, tokenizer, journal=None):
        self.server = server; self.tokenizer = tokenizer; self.journal = journal
        self.hop_length = HOP_LENGTH; self.sampling_rate = SAMPLING_RATE; self.eos_id = 151645
        self.last_metrics: dict[str, Any] = {}; self.last_evidence: dict[str, Any] = None; self.n_calls = 0

    def generate(self, inputs, sampling_params=None) -> list:
        results = []
        for inp in inputs:
            t0 = time.perf_counter()
            audios = (inp.get("multi_modal_data") or {}).get("audio") or []
            metas, bufs, pcm_shas = [], [], []
            input_samples = 0
            for a in audios:
                arr = np.asarray(a[0] if isinstance(a, (tuple, list)) else a, dtype=np.float32)  # frozen: a[0] for (sr, wav) tuples
                input_samples += int(arr.size)
                raw = arr.tobytes(); sha = hashlib.sha256(raw).hexdigest()
                pcm_shas.append({"sha256": sha, "samples": int(arr.size)})
                metas.append({"shape": list(arr.shape), "dtype": "float32", "sha256": sha}); bufs.append(raw)
            sp = sampling_params or frozen.ShimSamplingParams()
            sampling = {"temperature": float(sp.temperature), "top_p": float(sp.top_p), "top_k": int(sp.top_k), "max_tokens": int(sp.max_tokens)}
            prompt = inp["prompt"]
            req = {"type": "GENERATE", "id": f"req{self.n_calls:06d}", "prompt": prompt, "audios": metas, "sampling": sampling,
                   "control": {"input_samples": input_samples, "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(), "n_audios": len(audios)}}
            resp = self.server.request(req, bufs)
            self.n_calls += 1
            if not resp.get("ok"):
                raise BridgeError(f"worker returned no result for {req['id']}: {resp.get('error')} (canary: {resp.get('canary_pre', {}).get('failed')} / {resp.get('canary_post', {}).get('failed')})")
            self._verify(resp, req, pcm_shas, input_samples, sampling)
            text = resp["text"]; token_ids = [int(t) for t in resp["token_ids"]]; finish_reason = resp["finish_reason"]
            self.last_metrics = dict(resp.get("metrics") or {})
            self.last_metrics["bridge_wall_seconds"] = round(time.perf_counter() - t0, 3)
            self.last_evidence = resp
            results.append(frozen.RequestOutput([frozen.CompletionOutput(text, token_ids, finish_reason)]))
        return results

    def _verify(self, resp, req, pcm_shas, input_samples, sampling):
        m = resp.get("metrics") or {}
        got_pcm = resp.get("pcm_sha256") or []
        if [p["sha256"] for p in got_pcm] != [p["sha256"] for p in pcm_shas] or [p["samples"] for p in got_pcm] != [p["samples"] for p in pcm_shas]:
            raise BridgeError("PCM sha256 / sample count mismatch between control plane and worker")
        if any(not p.get("matches_control") for p in got_pcm):
            raise BridgeError("worker reports PCM hash mismatch")
        if int(m.get("input_samples", -1)) != input_samples:
            raise BridgeError(f"input_samples mismatch: control {input_samples} vs worker {m.get('input_samples')}")
        if resp.get("prompt_sha256") != req["control"]["prompt_sha256"]:
            raise BridgeError("prompt sha256 mismatch between control plane and worker")
        if resp.get("sampling") != sampling:
            raise BridgeError(f"sampling parameters mismatch: sent {sampling} got {resp.get('sampling')}")
        if resp.get("model_identity") != MODEL_IDENTITY:
            raise BridgeError(f"model identity mismatch: {resp.get('model_identity')}")
        if not resp.get("canary_all_ok"):
            raise BridgeError(f"platform canary failed in the worker: pre={resp.get('canary_pre', {}).get('failed')} post={resp.get('canary_post', {}).get('failed')}")
        token_ids = [int(t) for t in resp.get("token_ids") or []]
        if m.get("generated_tokens") != len(token_ids) or m.get("prompt_tokens") != len(resp.get("input_ids") or []):
            raise BridgeError("token count mismatch between metrics and ids")
        if m.get("finish_reason") != resp.get("finish_reason"):
            raise BridgeError("finish_reason mismatch")
        # the control plane re-decodes the generated ids with ITS tokenizer: text must be identical
        redecoded = self.tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if redecoded != resp.get("text"):
            raise BridgeError(f"generated text differs from the control-plane re-decode (len {len(redecoded)} vs {len(resp.get('text') or '')})")
        if abs(float(m.get("input_audio_seconds", -1)) - input_samples / SAMPLING_RATE) > 1e-3:
            raise BridgeError("input_audio_seconds inconsistent with input_samples")
        if int(m.get("feature_frames", -1)) * HOP_LENGTH < input_samples or int(m.get("feature_frames", -1)) != (input_samples + HOP_LENGTH - 1) // HOP_LENGTH:
            raise BridgeError(f"feature_frames {m.get('feature_frames')} inconsistent with input_samples {input_samples}")
        fp = resp.get("runtime_fingerprint_sha256")
        if fp != self.server.worker.get("runtime_fingerprint_sha256"):
            raise BridgeError("runtime fingerprint changed mid-run")
        if resp.get("engine_variant") != (self.server.worker.get("engine_identity") or {}).get("variant"):
            raise BridgeError("engine variant changed mid-run")
        g = resp.get("audio_tower_guard") or {}
        if not g.get("ok"):
            raise BridgeError(f"audio tower chunk guard not ok: {g}")


class BridgeJudgeCore:
    """Engine half of the judge (replaces frozen RocmJudgeCore): CPU-only. Processor/tokenizer for the frozen
    chat template; the model lives in the Windows worker."""

    def __init__(self, config, server: BridgeServer, journal=None):
        from qwen_omni_utils import process_mm_info
        from transformers import Qwen3OmniMoeProcessor
        self.config = config; self.journal = journal
        print(f"[q3o-win-bridge] loading processor (tokenizer + feature extractor, CPU): {config.model_path}", flush=True)
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(config.model_path)
        self._process_mm_info = process_mm_info
        self._SamplingParams = frozen.ShimSamplingParams
        self.llm = BridgeEngine(server, self.processor.tokenizer, journal)
        w = server.worker
        self.engine_identity = {"variant": (w.get("engine_identity") or {}).get("variant"),
                                "model_identity": MODEL_IDENTITY, "device_name": (w.get("runtime_fingerprint") or {}).get("gpu"),
                                "gcn_arch_name": (w.get("runtime_fingerprint") or {}).get("gcn_arch"),
                                "runtime_fingerprint_sha256": w.get("runtime_fingerprint_sha256"),
                                "runtime_fingerprint": w.get("runtime_fingerprint"), "engine_identity_worker": w.get("engine_identity"),
                                "placement": w.get("placement"), "component_loading": w.get("component_loading"),
                                "control_plane": "WSL2 CPU, headless (no GPU context); frozen evaluator byte-identical"}

    def _generate_text(self, inp: dict[str, Any]) -> str:
        outputs = self.llm.generate([inp], sampling_params=self._SamplingParams(temperature=self.config.temperature, top_p=self.config.top_p,
                                                                               top_k=self.config.top_k, max_tokens=self.config.max_tokens))
        if not outputs or not getattr(outputs[0], "outputs", None):
            raise ValueError("bridge judge returned no outputs")
        return str(outputs[0].outputs[0].text)


def install_judge_patch_win(server: BridgeServer, journal=None) -> dict[str, Any]:
    """Point the frozen PaperQ3OScorer at the bridge judge (same stitch as the frozen install_judge_patch)."""
    import importlib
    ofj = importlib.import_module("eval_control.open_format_judge")
    original = ofj.LocalVllmQwenJudge

    class LocalVllmQwenJudgeWinBridge(BridgeJudgeCore, original):
        """MRO: __init__/_generate_text from BridgeJudgeCore; judge_score/_build_audio_input/_build_text_input
        inherited verbatim from the frozen judge."""

    LocalVllmQwenJudgeWinBridge.__name__ = "LocalVllmQwenJudge"
    LocalVllmQwenJudgeWinBridge.__qualname__ = "LocalVllmQwenJudge"
    holder = {"instance": None}

    def factory(config, *a, **kw):
        holder["instance"] = LocalVllmQwenJudgeWinBridge(config, server=server, journal=journal)
        return holder["instance"]

    ofj.LocalVllmQwenJudge = factory
    return {"original_class": f"{original.__module__}.{original.__qualname__}", "patched_class": "q3o_win_bridge.LocalVllmQwenJudgeWinBridge",
            "engine_variant": (server.worker.get("engine_identity") or {}).get("variant"), "get_instance": lambda: holder["instance"]}
