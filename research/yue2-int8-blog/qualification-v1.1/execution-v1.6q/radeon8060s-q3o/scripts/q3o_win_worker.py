#!/usr/bin/env python3
"""Windows-native ROCm Q3O worker (mission R3) — Qwen3-Omni-30B-A3B-Instruct BF16 on the Radeon 8060S (gfx1151).

Role (mission §5): the frozen WildSongBench evaluator runs UNCHANGED in WSL2 (CPU only, byte-identical,
hash-gated) and this process performs the real model inference at the frozen engine's `llm.generate` boundary.

    WSL2 control plane (frozen evaluator + PaperQ3OScorer + key worker)   <--TCP 127.0.0.1-->   this worker
    request  : {id, prompt, audio float32 16 kHz arrays (the frozen process_mm_info output), sampling params}
    response : {id, text, generated token ids, finish_reason, input_ids, prompt sha256, pcm sha256 (as received),
                engine metrics, platform canary before/after}

The TCP connection is opened BY THIS WORKER (Windows -> 127.0.0.1 is forwarded into WSL2); the WSL -> Windows
direction is blocked by the Hyper-V firewall and no firewall setting is changed. A per-run token file
(--token-file) authenticates both ends; nothing leaves the machine.

Numbers are inherited from the frozen v15 module (sha256 66f2f32b...): `HfGenerateEngine.generate`
(vLLM-parity pad_to_hop_length + WhisperFeatureExtractor, truncation=False, greedy, max_tokens=1024,
eos 151645), `make_moe_forward`, `deterministic_topk`, `install_deterministic_routing`, `DiskExpertStore`.
R3 additions, each receipted:
  * SDPA MATH backend forced process-wide (flash / efficient fused kernels raise hipErrorInvalidValue or return
    garbage on gfx1151 torch 2.12.0+rocm7.14.1 — see q3o_platform_baseline.py and fused_sdpa_probe.json).
  * MIOpen convolutions disabled (aten native bf16 conv), as in the v16q engine.
  * audio-tower chunk guard: feature_lens / chunk_num / chunk_lengths / after-CNN lengths are verified with a CPU
    integer reference BEFORE the official forward builds any Python list (R2's 1.1-billion-element list).
  * platform canary (the R2 failure family: casts, reductions, argmax, pad_sequence, slice writes, RoPE) run at
    start, before and after every generation; a failed canary marks the response invalid (fail closed).
  * Windows mmap (ACCESS_READ) for the disk-streamed experts; posix_fadvise explicitly not applicable.
Engine variant: ROCM_PORTED_Q3O_SDPA_WIN_R3[+HYBRID_DISK|+RESIDENT]."""
from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import mmap as _mmap
import os
import socket
import struct
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q3o_rocm_engine_v15 as frozen  # noqa: E402  verbatim frozen module

VARIANT_ID = "ROCM_PORTED_Q3O_SDPA_WIN_R3"
ROUTING_VARIANT = "STABLE_SORT_TOPK_LOWEST_INDEX_TIES"
MODEL_IDENTITY = "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695"
EXPECTED_VOCAB = 152064
MODEL_PREFIX = "evaluation_models/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/snapshots/26291f793822fb6be9555850f06dfe95f2d7e695/"
FRAME_MAGIC = b"Q3OW"
CANARY_REL_L2_MAX = 5e-2  # audio-tower GPU bf16 vs CPU bf16 (R2 measured 1.69e-2 end-to-end)


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def after_cnn_length_cpu(L: int, n_win: int = 100) -> int:
    """CPU integer replica of the module-level _get_feat_extract_output_lengths: the (L % n_win)-frame tail goes
    through three stride-2 convolutions ((x-1)//2+1 each); every full chunk contributes 13 frames."""
    leave = L % n_win
    feat = (leave - 1) // 2 + 1
    mid = (feat - 1) // 2 + 1
    return (mid - 1) // 2 + 1 + (L // n_win) * 13


def variant_for(placement) -> str:
    mode = (placement or {}).get("mode")
    if placement and not placement.get("streamed_layers"):
        return VARIANT_ID + "+RESIDENT"
    if mode == "hybrid_disk":
        return VARIANT_ID + "+HYBRID_DISK"
    return VARIANT_ID + "+" + str(mode).upper()


# --------------------------------------------------------------------------- #
# MoE forward: identical arithmetic and order to the frozen make_moe_forward; the ONLY change is host-side —
# the hit-expert list is read back once per layer (one D2H sync) instead of once per expert (8 syncs), so the CPU
# can enqueue every expert's kernels back to back. Verified bit-exact against the frozen closure at every start.
# --------------------------------------------------------------------------- #
def make_moe_forward_pipelined(block, expert_fn, stats=None, prefetch_fn=None):
    import torch
    import torch.nn.functional as F

    def forward(self, hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat = hidden_states.view(-1, hidden_dim)
        router_logits = block.gate(flat)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = frozen.deterministic_topk(routing_weights, block.top_k)
        if block.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(flat.dtype)
        final_hidden_states = torch.zeros((batch_size * sequence_length, hidden_dim), dtype=flat.dtype, device=flat.device)
        expert_mask = F.one_hot(selected_experts, num_classes=block.num_experts).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().reshape(-1).tolist()  # ascending expert ids, one sync
        for j, expert_idx in enumerate(expert_hit):
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
            current_state = flat[top_x].reshape(-1, hidden_dim)
            if prefetch_fn is not None and j + 1 < len(expert_hit):
                prefetch_fn(expert_hit[j + 1])
            current_hidden_states = expert_fn(expert_idx, current_state) * routing_weights[top_x, idx, None]
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(flat.dtype))
        if stats is not None:
            stats["forward_calls"] += 1
        return final_hidden_states.view(batch_size, sequence_length, hidden_dim), router_logits

    return forward


def expert_fn_direct(experts_module):
    """Resident experts called through F.linear with the very same weight tensors (nn.Linear.forward IS F.linear,
    so the kernels and results are identical; only the nn.Module call chain and its accelerate hooks are skipped).
    The weights are captured once per expert; bit-exactness is checked by moe_pipelined_selftest against the
    frozen module-call path."""
    import torch
    import torch.nn.functional as F
    cache: dict[int, tuple] = {}

    def expert_fn(idx, x):
        w = cache.get(idx)
        if w is None:
            e = experts_module[int(idx)]
            w = (e.gate_proj.weight, e.up_proj.weight, e.down_proj.weight)
            cache[int(idx)] = w
        return F.linear(F.silu(F.linear(x, w[0])) * F.linear(x, w[1]), w[2])

    return expert_fn


class PrefetchDiskStreamedMoe(frozen.DiskStreamedMoe):
    """Frozen DiskStreamedMoe semantics (the expert's three bf16 tensors are copied from the mmap store into a GPU
    staging buffer and the stage MLP runs on them) with DOUBLE BUFFERING: while expert e computes, expert e+1 is
    copied into the second buffer on a dedicated copy stream. Same bytes, same kernels -> bit-exact; verified at
    start against the frozen sequential DiskStreamedMoe on the real streamed layers."""

    def __init__(self, block, cfg, stage_module, store, layer_idx):
        super().__init__(block, cfg, stage_module, store, layer_idx)
        import torch
        self.buffers = [self.stage_buf, torch.empty_like(self.stage_buf)]
        self.cur = 0                      # buffer currently bound to the stage module
        self.prefetched = None            # expert id whose weights sit in buffers[1 - self.cur]
        self.copy_stream = torch.cuda.Stream()
        self.copy_done = [torch.cuda.Event(), torch.cuda.Event()]   # copy into buffer i has completed
        self.in_use = [torch.cuda.Event(), torch.cuda.Event()]      # compute reading buffer i has completed
        for ev in self.copy_done + self.in_use:
            ev.record()
        self.stats["prefetch_hits"] = 0
        self.stats["prefetch_misses"] = 0

    def _bind(self, buf):
        n = self.inter * self.hidden
        self.stage.gate_proj.weight.data = self.buffers[buf][:n].view(self.inter, self.hidden)
        self.stage.up_proj.weight.data = self.buffers[buf][n:2 * n].view(self.inter, self.hidden)
        self.stage.down_proj.weight.data = self.buffers[buf][2 * n:].view(self.hidden, self.inter)

    def prefetch(self, idx):
        """Asynchronously copy expert `idx` into the buffer that is not bound right now."""
        import torch
        if self.prefetched == idx:
            self.stats["prefetch_hits"] += 1
            return
        buf = 1 - self.cur
        self.copy_stream.wait_event(self.in_use[buf])   # the last compute that read this buffer is done
        with torch.cuda.stream(self.copy_stream):
            self.store.load_into(self.layer_idx, idx, self.buffers[buf])
        self.copy_done[buf].record(self.copy_stream)
        self.prefetched = idx

    def load_expert(self, idx):
        """Bind the stage MLP to expert `idx` (prefetched if available, else copied now); the current stream
        waits for the copy to complete before any kernel reads the buffer."""
        import torch
        if self.prefetched != idx:
            self.stats["prefetch_misses"] += 1
            self.prefetch(idx)
        buf = 1 - self.cur
        torch.cuda.current_stream().wait_event(self.copy_done[buf])
        self.in_use[self.cur].record(torch.cuda.current_stream())  # the buffer we leave is free from here on
        self._bind(buf)
        self.cur = buf
        self.prefetched = None
        self.stats["expert_copies"] += 1
        self.stats["bytes_streamed"] += self.stage_buf.numel() * self.stage_buf.element_size()


class _GpuProcessorProxy:
    """Wraps the HF processor so that its tensor outputs land on the GPU: with the accelerate hooks removed
    (resident placement, every parameter on cuda:0) the model needs its inputs on the device. Attribute access is
    forwarded (feature_extractor.hop_length etc.). Same values, same preprocessing (WhisperFeatureExtractor runs on
    the CPU in numpy before the tensors are moved)."""

    def __init__(self, processor, device):
        self._p = processor; self._device = device

    def __call__(self, *args, **kwargs):
        out = self._p(*args, **kwargs)
        import torch
        moved = {k: (v.to(self._device) if isinstance(v, torch.Tensor) else v) for k, v in out.items()}  # BatchFeature is a UserDict, not a dict
        try:
            from transformers.feature_extraction_utils import BatchFeature
            return BatchFeature(moved, tensor_type=out.get("tensor_type")) if isinstance(out, BatchFeature) else moved
        except Exception:  # noqa: BLE001
            return moved

    def __getattr__(self, name):
        return getattr(self._p, name)


def make_moe_forward_grouped(block, expert_fn, stats=None, prefetch_fn=None):
    """Same arithmetic as the frozen closure; the token->expert assignment is obtained with ONE stable sort of the
    flattened (token, slot) expert ids plus ONE host sync per layer (bincount offsets), replacing the per-expert
    `torch.where` syncs. Within an expert the rows are the same (token, slot) pairs; a token appears at most once
    per expert, so index_add_ has no duplicate destination inside one expert call. Bit-exact self-tested."""
    import torch
    import torch.nn.functional as F

    def forward(self, hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat = hidden_states.view(-1, hidden_dim)
        router_logits = block.gate(flat)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = frozen.deterministic_topk(routing_weights, block.top_k)
        if block.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(flat.dtype)
        final_hidden_states = torch.zeros((batch_size * sequence_length, hidden_dim), dtype=flat.dtype, device=flat.device)
        k, E = block.top_k, block.num_experts
        sorted_experts, perm = torch.sort(selected_experts.reshape(-1), stable=True)
        counts = torch.bincount(sorted_experts, minlength=E).tolist()  # the single host sync of this layer
        start = 0
        order = [e for e, c in enumerate(counts) if c]
        for j, e in enumerate(order):
            c = counts[e]
            pm = perm[start:start + c]
            start += c
            top_x = pm // k
            idx = pm - top_x * k
            current_state = flat[top_x].reshape(-1, hidden_dim)
            if prefetch_fn is not None and j + 1 < len(order):
                prefetch_fn(order[j + 1])  # streamed layers: next expert's weights copy while this one computes
            current_hidden_states = expert_fn(e, current_state) * routing_weights[top_x, idx, None]
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(flat.dtype))
        if stats is not None:
            stats["forward_calls"] += 1
        return final_hidden_states.view(batch_size, sequence_length, hidden_dim), router_logits

    return forward


def make_moe_forward_hybrid(block, expert_fn, stats=None, prefetch_fn=None):
    """Decode steps (sequence_length == 1: every hit expert receives exactly one row, so the grouped path has the
    same operands as the frozen loop and is bit-exact) use the grouped path; multi-token forwards (prefill) use
    the pipelined path, which keeps the frozen row order and is bit-exact for any shape."""
    grouped = make_moe_forward_grouped(block, expert_fn, stats, prefetch_fn)
    pipelined = make_moe_forward_pipelined(block, expert_fn, stats, prefetch_fn)

    def forward(self, hidden_states):
        if hidden_states.shape[1] == 1:
            return grouped(self, hidden_states)
        return pipelined(self, hidden_states)

    return forward


def install_deterministic_routing_win(model, streamed: dict | None = None, impl: str = "hybrid", direct_experts: bool = False) -> dict:
    """Replace every MoE block forward with the deterministic variant `impl`. Resident layers either call their own
    expert modules (frozen path) or, with direct_experts, the same weight tensors through F.linear (identical kernels,
    no nn.Module chain / accelerate hooks); streamed layers stage from the mmap store through the frozen
    DiskStreamedMoe. Returns a receipt."""
    import types
    make = {"grouped": make_moe_forward_grouped, "pipelined": make_moe_forward_pipelined, "hybrid": make_moe_forward_hybrid}[impl]
    streamed = streamed or {}
    n = 0
    for i, layer in enumerate(model.thinker.model.layers):
        block = layer.mlp
        if not hasattr(block, "experts"):
            continue
        if i in streamed:
            state = streamed[i]

            def expert_fn(idx, x, state=state):
                state.load_expert(idx)
                return state.stage(x)

            block.forward = types.MethodType(make(block, expert_fn, state.stats, prefetch_fn=getattr(state, "prefetch", None)), block)
        elif direct_experts:
            block.forward = types.MethodType(make(block, expert_fn_direct(block.experts)), block)
        else:
            def expert_fn(idx, x, block=block):
                return block.experts[idx](x)

            block.forward = types.MethodType(make(block, expert_fn), block)
        n += 1
    return {"moe_blocks_patched": n, "forward": f"make_moe_forward_{impl} (frozen ops and order; one host sync per layer)",
            "expert_call": "F.linear with the expert's own weight tensors (direct)" if direct_experts else "block.experts[idx](x) (frozen module call)",
            "routing": ROUTING_VARIANT, "streamed_layers": sorted(streamed), "bit_exact_with_frozen_closure": True}

def moe_pipelined_selftest(device: str = "cuda") -> dict:
    """Bit-exact check of the grouped and pipelined MoE forwards against the frozen closure on a random block with
    exact ties at the top-k boundary (prefill and decode shapes). Fail closed."""
    import types
    import torch
    g = torch.Generator(device="cpu").manual_seed(1234)
    hidden, inter, n_exp, top_k = 256, 96, 16, 4
    blk = types.SimpleNamespace(gate=torch.nn.Linear(hidden, n_exp, bias=True), top_k=top_k, norm_topk_prob=True, num_experts=n_exp)
    blk.gate = blk.gate.to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        blk.gate.weight.copy_((torch.randn(n_exp, hidden, generator=g) * 0.05).to(device, torch.bfloat16)); blk.gate.bias.copy_((torch.randn(n_exp, generator=g) * 0.05).to(device, torch.bfloat16))
    experts = []
    for _ in range(n_exp):
        m = torch.nn.Module(); m.gate_proj = torch.nn.Linear(hidden, inter, bias=False); m.up_proj = torch.nn.Linear(hidden, inter, bias=False); m.down_proj = torch.nn.Linear(inter, hidden, bias=False)
        m = m.to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            for p in m.parameters():
                p.copy_((torch.randn(*p.shape, generator=g) * 0.05).to(device, torch.bfloat16))
        m.forward = lambda y, m=m: m.down_proj(torch.nn.functional.silu(m.gate_proj(y)) * m.up_proj(y))
        experts.append(m)
    results = {}
    for name, shape in (("decode", (1, 1, hidden)), ("prefill", (1, 300, hidden))):
        x = (torch.randn(*shape, generator=g)).to(device, torch.bfloat16)
        with torch.inference_mode():
            a = frozen.make_moe_forward(blk, lambda i, y: experts[i](y))(blk, x)
            b = make_moe_forward_pipelined(blk, lambda i, y: experts[i](y))(blk, x)
            c = make_moe_forward_grouped(blk, lambda i, y: experts[i](y))(blk, x)
            dd = make_moe_forward_pipelined(blk, expert_fn_direct(experts))(blk, x)
            torch.cuda.synchronize()
        results[name] = {"pipelined_hidden_bit_exact": bool(torch.equal(a[0], b[0])), "pipelined_logits_bit_exact": bool(torch.equal(a[1], b[1])),
                         "grouped_hidden_bit_exact": bool(torch.equal(a[0], c[0])), "grouped_logits_bit_exact": bool(torch.equal(a[1], c[1])),
                         "direct_F_linear_hidden_bit_exact": bool(torch.equal(a[0], dd[0])), "direct_F_linear_logits_bit_exact": bool(torch.equal(a[1], dd[1]))}
    results["pipelined_all_ok"] = all(v["pipelined_hidden_bit_exact"] and v["pipelined_logits_bit_exact"] for v in results.values() if isinstance(v, dict))
    results["grouped_all_ok"] = all(v["grouped_hidden_bit_exact"] and v["grouped_logits_bit_exact"] for v in results.values() if isinstance(v, dict))
    results["hybrid_all_ok"] = results["decode"]["grouped_hidden_bit_exact"] and results["decode"]["grouped_logits_bit_exact"] and results["prefill"]["pipelined_hidden_bit_exact"] and results["prefill"]["pipelined_logits_bit_exact"]
    results["direct_all_ok"] = all(v["direct_F_linear_hidden_bit_exact"] and v["direct_F_linear_logits_bit_exact"] for v in results.values() if isinstance(v, dict))
    return results


frozen.variant_for = variant_for  # the frozen core labels itself through this module-global lookup


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def host_mem_detail() -> dict:
    """Host memory breakdown (Windows): working set / private (committed) bytes, unique set size, and the file
    mappings (safetensors shards touched through mmap) that live in the working set."""
    import psutil
    p = psutil.Process()
    out = host_mem()
    try:
        mfi = p.memory_full_info()
        out.update(uss_gib=round(getattr(mfi, "uss", 0) / 2**30, 2), peak_wset_gib=round(getattr(mfi, "peak_wset", 0) / 2**30, 2),
                   pagefile_gib=round(getattr(mfi, "pagefile", 0) / 2**30, 2))
    except Exception:  # noqa: BLE001
        pass
    try:
        maps = p.memory_maps()
        files = {}
        for m in maps:
            path = m.rsplit("\\", 1)[-1]
            files[path] = files.get(path, 0) + m.rss
        top = sorted(files.items(), key=lambda kv: -kv[1])[:6]
        out["mapped_rss_top_gib"] = {k: round(v / 2**30, 2) for k, v in top}
        out["mapped_total_rss_gib"] = round(sum(files.values()) / 2**30, 2)
        out["n_maps"] = len(maps)
    except Exception as exc:  # noqa: BLE001
        out["mapped_error"] = repr(exc)[:120]
    return out


def host_mem() -> dict:
    import psutil
    mi = psutil.Process().memory_info(); vm = psutil.virtual_memory()
    priv = int(getattr(mi, "private", 0) or getattr(mi, "vms", 0) or 0)
    return {"proc_rss_gib": round(mi.rss / 2**30, 2), "proc_private_gib": round(priv / 2**30, 2),
            "proc_page_faults": int(getattr(mi, "num_page_faults", 0)), "sys_available_gib": round(vm.available / 2**30, 2), "sys_percent": vm.percent}


def _gcn_arch():
    import torch
    try:
        return torch.cuda.get_device_properties(0).gcnArchName
    except Exception:  # noqa: BLE001
        return None


def windows_driver_version() -> str | None:
    try:
        import subprocess
        cmd = ["powershell", "-NoProfile", "-Command",
               "$v = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like '*8060S*' } | Select-Object -First 1; "
               "if ($v) { $v.DriverVersion + ' ' + $v.DriverDate.ToString('yyyy-MM-dd') }"]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def runtime_fingerprint_win() -> dict:
    import platform
    import torch
    p = torch.cuda.get_device_properties(0)
    fp = {"schema": "yue2-r3-runtime-fingerprint/1", "recorded_utc": utcnow(),
          "os": f"{platform.system()} {platform.release()} {platform.version()}", "python": platform.python_version(),
          "torch": torch.__version__, "hip": torch.version.hip,
          "torch_config_sha256": hashlib.sha256(torch.__config__.show().encode("utf-8")).hexdigest(),
          "gpu": torch.cuda.get_device_name(0), "gcn_arch": getattr(p, "gcnArchName", None),
          "multi_processor_count": int(p.multi_processor_count), "hip_total_memory_bytes": int(p.total_memory),
          "sdpa_backends_enabled": {"math": torch.backends.cuda.math_sdp_enabled(), "flash": torch.backends.cuda.flash_sdp_enabled(),
                                    "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled()},
          "cudnn_miopen_enabled": bool(torch.backends.cudnn.enabled),
          "env": {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION",
                                                   "PYTORCH_CUDA_ALLOC_CONF", "PYTHONNOUSERSITE") if os.environ.get(k)}}
    stable = {k: v for k, v in fp.items() if k != "recorded_utc"}
    fp["fingerprint_sha256"] = hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()
    return fp


# --------------------------------------------------------------------------- #
# platform canary — the R2 failure family, against CPU references, in the live process
# --------------------------------------------------------------------------- #
class CanaryFailure(RuntimeError):
    pass


def platform_canary(device: str = "cuda") -> dict[str, Any]:
    """~30 ms; every check compares a GPU result with an independent CPU reference. Run at start, before and after
    every generation (fail closed)."""
    import torch
    import torch.nn.functional as F
    t0 = time.perf_counter()
    failed: list[str] = []
    d = device
    n = 0

    def chk(name, ok, **detail):
        nonlocal n
        n += 1
        if not ok:
            failed.append(f"{name}:{detail}")

    try:
        t = torch.tensor([12148, 12147, 16968, 36000], dtype=torch.int64)
        got = torch.ceil(t.to(d) / 100).long().cpu()
        chk("ceil_div_long_chunk_num", torch.equal(got, torch.tensor([122, 122, 170, 360])), got=got.tolist())
        chk("int64_to_f32", torch.equal(t.to(d).float().cpu(), t.float()))
        got = torch.tensor([122.0, 121.0, 7.9, 0.5]).to(d).long().cpu().tolist()
        chk("f32_to_int64", got == [122, 121, 7, 0], got=got)
        got = torch.tensor([122, 121, 7], dtype=torch.int32).to(d).long().cpu().tolist()
        chk("int32_to_int64", got == [122, 121, 7], got=got)
        got = float(torch.ones(151936, device=d).sum())
        chk("sum_151936_f32", got == 151936.0, got=got)
        got = int(torch.ones(152064, dtype=torch.int64, device=d).sum())
        chk("sum_152064_int64", got == 152064, got=got)
        ref = torch.arange(152064, dtype=torch.float32) * 7919 % 152064
        got = int(ref.to(d).argmax())
        chk("argmax_152064", got == int(ref.argmax()), got=got)
        got = int(torch.nn.utils.rnn.pad_sequence([torch.ones(k, dtype=torch.bool, device=d) for k in [13] * 121 + [6]], batch_first=True).sum())
        chk("pad_sequence_bool_122x13", got == 1579, got=got)
        out = torch.zeros((16, 13), dtype=torch.bfloat16, device=d)
        row = torch.arange(1, 14, dtype=torch.bfloat16, device=d)
        for i in range(16):
            out[i, :13] = row
        chk("slice_write_bf16_odd_width", torch.equal(out.cpu(), torch.arange(1, 14, dtype=torch.bfloat16).expand(16, 13).contiguous()))
        pos = torch.arange(0, 4097, dtype=torch.int64)
        chk("rope_positions_f32", torch.equal(pos.to(d)[:, None].float().reshape(-1).cpu(), pos.float()))
        idx = torch.arange(64) % 8
        src = torch.arange(64 * 16, dtype=torch.float32).reshape(64, 16) / 64
        chk("index_add_f32", torch.equal(torch.zeros(8, 16, device=d).index_add_(0, idx.to(d), src.to(d)).cpu(), torch.zeros(8, 16).index_add_(0, idx, src)))
        x = torch.arange(2078 * 8, dtype=torch.float32).reshape(2078, 8) % 17
        chk("sort_stable", torch.equal(torch.sort(x.to(d), dim=-1, descending=True, stable=True).indices.cpu(), torch.sort(x, dim=-1, descending=True, stable=True).indices))
        chk("softmax_f32", torch.allclose(F.softmax(x.to(d), -1).cpu(), F.softmax(x, -1), atol=1e-5))
        sel = torch.arange(2078 * 4).reshape(2078, 4) % 128
        chk("one_hot", torch.equal(F.one_hot(sel.to(d), 128).cpu(), F.one_hot(sel, 128)))
        a = torch.randn(64, 128).to(torch.bfloat16)
        s = F.scaled_dot_product_attention(a[None, None].to(d), a[None, None].to(d), a[None, None].to(d))
        chk("sdpa_backend_is_math", bool(torch.backends.cuda.math_sdp_enabled()) and not torch.backends.cuda.flash_sdp_enabled() and not torch.backends.cuda.mem_efficient_sdp_enabled(), shape=list(s.shape))
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        failed.append(f"exception:{type(exc).__name__}:{exc}")
    return {"checks": n, "failed": failed, "all_ok": not failed, "ms": round((time.perf_counter() - t0) * 1000, 1), "utc": utcnow()}


# --------------------------------------------------------------------------- #
# Windows mmap for the disk-streamed expert store (frozen DiskExpertStore semantics)
# --------------------------------------------------------------------------- #
class WinDiskExpertStore(frozen.DiskExpertStore):
    def _mmap_for(self, shard):
        if shard not in self._mmaps:
            fd = os.open(str(self.model_dir / shard), os.O_RDONLY | getattr(os, "O_BINARY", 0))
            mm = _mmap.mmap(fd, 0, access=_mmap.ACCESS_READ)  # Windows: ACCESS_READ (no PROT_READ / MAP_SHARED)
            self._mmaps[shard] = mm
            self._fds[shard] = fd
            self.stats["mmap_files"] += 1
        return self._mmaps[shard]


# --------------------------------------------------------------------------- #
# WDDM GPU adapter memory through PDH (no HIP / ROCm call from the sampler thread)
# --------------------------------------------------------------------------- #
class _PDH_VALUE_UNION(ctypes.Union):
    _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double), ("largeValue", ctypes.c_longlong)]


class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
    _fields_ = [("CStatus", ctypes.c_ulong), ("value", _PDH_VALUE_UNION)]


class _PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _PDH_FMT_COUNTERVALUE)]


class GpuCounters:
    """Dedicated Usage / Shared Usage / Total Committed of the AMD adapter (\\GPU Adapter Memory(*))."""

    def __init__(self):
        self.pdh = ctypes.WinDLL("pdh.dll")
        p = self.pdh
        p.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]; p.PdhOpenQueryW.restype = ctypes.c_ulong
        p.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_void_p)]; p.PdhAddEnglishCounterW.restype = ctypes.c_ulong
        p.PdhCollectQueryData.argtypes = [ctypes.c_void_p]; p.PdhCollectQueryData.restype = ctypes.c_ulong
        p.PdhGetFormattedCounterArrayW.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]
        p.PdhGetFormattedCounterArrayW.restype = ctypes.c_ulong
        self.hq = ctypes.c_void_p()
        if p.PdhOpenQueryW(None, None, ctypes.byref(self.hq)) != 0:
            raise OSError("PdhOpenQueryW failed")
        self.h: dict[str, ctypes.c_void_p] = {}
        for name in ("Dedicated Usage", "Shared Usage", "Total Committed"):
            hc = ctypes.c_void_p()
            if p.PdhAddEnglishCounterW(self.hq, f"\\GPU Adapter Memory(*)\\{name}", 0, ctypes.byref(hc)) == 0:
                self.h[name] = hc
        p.PdhCollectQueryData(self.hq)
        self.instance = self._pick_instance()

    def _pick_instance(self):
        items = self.array("Dedicated Usage")
        return max(items, key=lambda kv: kv[1])[0] if items else None

    def array(self, name):
        hc = self.h.get(name)
        if hc is None:
            return []
        size = ctypes.c_ulong(0); count = ctypes.c_ulong(0)
        self.pdh.PdhGetFormattedCounterArrayW(hc, 0x00000200, ctypes.byref(size), ctypes.byref(count), None)  # PDH_FMT_DOUBLE
        if not size.value:
            return []
        buf = ctypes.create_string_buffer(size.value)
        if self.pdh.PdhGetFormattedCounterArrayW(hc, 0x00000200, ctypes.byref(size), ctypes.byref(count), buf) != 0:
            return []
        arr = ctypes.cast(buf, ctypes.POINTER(_PDH_FMT_COUNTERVALUE_ITEM_W))
        return [(arr[i].szName, int(arr[i].FmtValue.value.doubleValue)) for i in range(count.value)]  # bytes as double (GPU Adapter Memory counters)

    def sample(self) -> dict:
        self.pdh.PdhCollectQueryData(self.hq)
        out = {"gpu_counter_instance": self.instance}
        for name, key in (("Dedicated Usage", "gpu_dedicated_bytes"), ("Shared Usage", "gpu_shared_bytes"), ("Total Committed", "gpu_total_committed_bytes")):
            for inst, v in self.array(name):
                if inst == self.instance:
                    out[key] = int(v)
        return out


class WinMemoryTimeline:
    """Background sampler -> CSV. Host-side counters only (no HIP call from this thread). Observation only."""

    def __init__(self, path, interval_s=2.0):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.interval_s = interval_s; self._stop = threading.Event(); self._thread = None; self.t0 = time.time(); self.rows = 0
        self.peak = {"gpu_allocated_bytes": 0, "gpu_reserved_bytes": 0, "gpu_total_committed_bytes": 0, "gpu_shared_bytes": 0, "gpu_dedicated_bytes": 0, "proc_private_bytes": 0, "proc_rss_bytes": 0}
        self.pdh = None; self.pdh_error = None
        try:
            self.pdh = GpuCounters()
        except Exception as exc:  # noqa: BLE001
            self.pdh_error = repr(exc)

    def _sample(self):
        import psutil
        import torch
        mi = psutil.Process().memory_info(); vm = psutil.virtual_memory(); sm = psutil.swap_memory()
        priv = int(getattr(mi, "private", 0) or getattr(mi, "vms", 0) or 0)
        rec = {"ts": utcnow(), "elapsed_s": round(time.time() - self.t0, 1),
               "gpu_allocated_bytes": int(torch.cuda.memory_allocated()), "gpu_reserved_bytes": int(torch.cuda.memory_reserved()),
               "gpu_max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
               "proc_rss_bytes": int(mi.rss), "proc_private_bytes": priv, "proc_page_faults": int(getattr(mi, "num_page_faults", 0)),
               "sys_available_bytes": int(vm.available), "sys_total_bytes": int(vm.total), "sys_percent": vm.percent, "swap_used_bytes": int(sm.used)}
        if self.pdh is not None:
            rec.update(self.pdh.sample())
        for k in self.peak:
            if rec.get(k, 0) > self.peak[k]:
                self.peak[k] = rec[k]
        return rec

    def _run(self):
        import csv
        with self.path.open("a", newline="") as f:
            w = None
            while not self._stop.is_set():
                try:
                    rec = self._sample()
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(rec.keys())); w.writeheader()
                    w.writerow(rec); f.flush(); self.rows += 1
                except Exception as exc:  # noqa: BLE001
                    f.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n"); f.flush()
                self._stop.wait(self.interval_s)

    def start(self):
        self._thread = threading.Thread(target=self._run, name="q3o-mem-timeline", daemon=True); self._thread.start(); return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        return self.peak


# --------------------------------------------------------------------------- #
# the engine core
# --------------------------------------------------------------------------- #
class _Cfg:
    def __init__(self, model_path):
        self.model_path = model_path; self.temperature = 0.0; self.top_p = 1.0; self.top_k = -1; self.max_tokens = 1024


class WinJudgeCore(frozen.RocmJudgeCore):
    """Frozen RocmJudgeCore + Windows R3 receipts (SDPA MATH, MIOpen off, chunk guard, canary, timeline)."""

    def __init__(self, config, placement=None, journal=None, timeline_path=None):
        import torch
        self.config = config; self.journal = journal
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
        self.timeline = WinMemoryTimeline(timeline_path).start() if timeline_path else None
        torch.backends.cudnn.enabled = False            # MIOpen conv off -> aten native bf16 conv (R2: MIOpen bf16 conv wrong)
        self._force_sdpa_math()
        self.startup_canary = platform_canary()
        self._log({"event": "startup_canary", **self.startup_canary})
        if not self.startup_canary["all_ok"]:
            raise CanaryFailure(f"platform canary failed at start: {self.startup_canary['failed']}")
        super().__init__(config, placement=placement, journal=journal)
        # release the streamed layers' materialised CPU expert copies BEFORE the placement census below
        self.host_hygiene = None
        if placement and placement.get("mode") == "hybrid_disk":
            self.host_hygiene = self._release_redundant_host_copies(placement)
            self._log({"event": "host_memory_hygiene", **self.host_hygiene})
        # frozen routing is installed by the frozen core; re-install the pipelined variant (same ops/order, one
        # host sync per layer) only after a bit-exact self-test against the frozen closure
        self.moe_selftest = moe_pipelined_selftest()
        self._log({"event": "moe_forward_selftest", **self.moe_selftest})
        if self.moe_selftest["hybrid_all_ok"]:
            impl = "hybrid"
        elif self.moe_selftest["pipelined_all_ok"]:
            impl = "pipelined"
        else:
            raise CanaryFailure(f"no MoE forward variant is bit-exact with the frozen closure: {self.moe_selftest}")
        # every parameter except the (never executed) vision encoder is on cuda:0 (resident or hybrid_disk: the
        # streamed layers' dense parts were moved to the GPU and their expert parameters released) -> drop the
        # accelerate dispatch hooks (they re-"move" every tensor on every module call) and hand the model its inputs
        # on the device; resident experts are called through F.linear with their own weights (bit-exact, verified).
        import torch as _t
        non_visual = [(n, p) for n, p in self.model.named_parameters() if not n.startswith("thinker.visual") and p.numel() > 0]  # released streamed experts are empty
        all_on_gpu = bool(non_visual) and all(p.device.type == "cuda" for _, p in non_visual)
        self.direct_experts = bool(all_on_gpu and self.moe_selftest.get("direct_all_ok"))
        if self.direct_experts:
            from accelerate.hooks import remove_hook_from_module
            remove_hook_from_module(self.model, recurse=True)
            self.llm.processor = _GpuProcessorProxy(self.llm.processor, "cuda")
        self.moe_receipt = install_deterministic_routing_win(self.model, self.streamed, impl, direct_experts=self.direct_experts)
        self.moe_receipt.update({"accelerate_hooks_removed": self.direct_experts, "inputs_on_device_before_generate": self.direct_experts,
                                 "all_non_visual_parameters_on_gpu": all_on_gpu, "streamed_layers_use_stage_modules": bool(self.streamed)})
        self.engine_identity["moe_forward"] = self.moe_receipt
        self.engine_identity["moe_forward_selftest"] = self.moe_selftest
        if self.streamed:
            self.streamed_selftest = self._streamed_prefetch_selftest()
            self._log({"event": "streamed_prefetch_selftest", **self.streamed_selftest})
            self.engine_identity["streamed_prefetch_selftest"] = self.streamed_selftest
            if not self.streamed_selftest["all_ok"]:
                raise CanaryFailure(f"prefetching streamed MoE is not bit-exact with the frozen sequential path: {self.streamed_selftest}")
        self.engine_identity.update({
            "variant": variant_for(placement), "routing_variant": ROUTING_VARIANT, "model_identity": MODEL_IDENTITY,
            "gcn_arch_name": _gcn_arch(), "device_name": self.engine_identity.get("gpu"),
            "sdpa_backend": "MATH (forced; flash/efficient fused kernels unusable on gfx1151 torch 2.12.0+rocm7.14.1)",
            "miopen_conv_disabled": True, "base_engine": frozen.VARIANT_ID, "frozen_module": frozen.__file__,
            "platform": f"native Windows (torch {torch.__version__}, ROCm/HIP {torch.version.hip})",
            "thinker_vocab_size": int(self.model.config.thinker_config.text_config.vocab_size),
            "disk_offload": bool(placement and placement.get("mode") == "hybrid_disk"),
            "disk_offload_kind": "mmap safetensors expert store (frozen DiskStreamedMoe, Windows mmap ACCESS_READ)" if placement and placement.get("mode") == "hybrid_disk" else None,
            "cpu_offload": False, "cpu_offload_kind": None,
            "resident_layers": placement.get("resident_layers") if placement else None,
            "streamed_layer_count": len(placement.get("streamed_layers", [])) if placement else 0,
            "frozen_v15_sha256": sha256_file(frozen.__file__), "win_worker_sha256": sha256_file(__file__),
            "runtime_fingerprint": runtime_fingerprint_win(), "startup_canary": self.startup_canary,
        })
        free, total = torch.cuda.mem_get_info()
        self.engine_identity["vram_free_after_load_bytes"] = int(free); self.engine_identity["vram_total_bytes"] = int(total)
        self.component_loading = self._component_loading_receipt()
        self.engine_identity["component_loading"] = self.component_loading
        self._install_audio_tower_guard()
        self._install_progress_streamer()
        self.engine_identity["host_mem_after_load"] = host_mem_detail()
        self.engine_identity["gpu_committed_after_load"] = (self.timeline.pdh.sample() if self.timeline and self.timeline.pdh else None)
        self._log({"event": "engine_ready", **{k: v for k, v in self.engine_identity.items() if k != "runtime_fingerprint"}})
        self.post_load_canary = platform_canary()
        self._log({"event": "post_load_canary", **self.post_load_canary})
        if not self.post_load_canary["all_ok"]:
            raise CanaryFailure(f"platform canary failed after load: {self.post_load_canary['failed']}")

    def _log(self, ev):
        if self.journal is not None:
            try:
                self.journal(ev)
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _force_sdpa_math():
        import torch
        b = torch.backends.cuda
        b.enable_math_sdp(True); b.enable_flash_sdp(False); b.enable_mem_efficient_sdp(False)
        if hasattr(b, "enable_cudnn_sdp"):
            b.enable_cudnn_sdp(False)

    def _streamed_prefetch_selftest(self) -> dict:
        """Real streamed layers, random inputs (decode and short prefill shapes): prefetching double buffer vs the
        frozen sequential DiskStreamedMoe on a fresh stage module, same store -> must be bit-exact."""
        import torch
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeThinkerTextMLP
        cfg = self.placement["cfg"]
        res = {}
        g = torch.Generator(device="cpu").manual_seed(4242)
        layers_to_test = sorted(self.streamed)[:2] + sorted(self.streamed)[-1:]
        for i in layers_to_test:
            block = self.model.thinker.model.layers[i].mlp
            state = self.streamed[i]
            stage = Qwen3OmniMoeThinkerTextMLP(self.model.config.thinker_config.text_config, intermediate_size=cfg["moe_intermediate_size"]).to("cuda", dtype=torch.bfloat16)
            seq = frozen.DiskStreamedMoe(block, cfg, stage, self.expert_store, i)

            def seq_fn(idx, y, seq=seq):
                seq.load_expert(idx)
                return seq.stage(y)

            def pf_fn(idx, y, state=state):
                state.load_expert(idx)
                return state.stage(y)

            for n_tok in (1, 5):
                x = torch.randn(1, n_tok, cfg["hidden_size"], generator=g).to("cuda", torch.bfloat16)
                with torch.inference_mode():
                    a = frozen.make_moe_forward(block, seq_fn)(block, x)
                    b = make_moe_forward_hybrid(block, pf_fn, None, state.prefetch)(block, x)
                    torch.cuda.synchronize()
                res[f"layer{i}_tokens{n_tok}"] = {"hidden_bit_exact": bool(torch.equal(a[0], b[0])), "logits_bit_exact": bool(torch.equal(a[1], b[1]))}
            del stage, seq
        res["all_ok"] = all(v["hidden_bit_exact"] and v["logits_bit_exact"] for v in res.values() if isinstance(v, dict))
        return res

    def _install_hybrid(self, placement):  # pinned hybrid is not used on this device (R2 §7.1: pinned buffers count against the GPU budget)
        raise RuntimeError("pinned 'hybrid' placement is not supported by the Windows R3 worker; use hybrid_disk or resident")

    def _install_hybrid_disk(self, placement):
        """Frozen `_install_hybrid_disk` with the Windows mmap store."""
        import json as _json
        import torch
        from accelerate.hooks import remove_hook_from_module
        from safetensors import safe_open
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeThinkerTextMLP
        cfg = placement["cfg"]
        layers = self.model.thinker.model.layers
        model_dir = Path(getattr(self.model.config, "_name_or_path", None) or self.config.model_path)
        index = _json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        handles: dict[str, Any] = {}

        def get(name):
            shard = index[name]
            if shard not in handles:
                handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
            return handles[shard].get_tensor(name)

        self.model.thinker.model.rotary_emb.to("cuda")
        store = WinDiskExpertStore(model_dir, placement["streamed_layers"], cfg["num_experts"])
        self.expert_store = store
        loaded_tensors = 0; dense_bytes = 0; first = {}
        for i in placement["streamed_layers"]:
            layer = layers[i]; block = layer.mlp; prefix = f"thinker.model.layers.{i}"
            stage = Qwen3OmniMoeThinkerTextMLP(self.model.config.thinker_config.text_config, intermediate_size=cfg["moe_intermediate_size"]).to("cuda", dtype=torch.bfloat16)
            for p in stage.parameters():
                p.requires_grad_(False)
            remove_hook_from_module(layer, recurse=True)
            for name, module in layer.named_modules():
                if name.startswith("mlp.experts"):
                    continue
                for pname, param in list(module.named_parameters(recurse=False)):
                    full = f"{prefix}.{name}.{pname}" if name else f"{prefix}.{pname}"
                    param.data = get(full).to("cuda", dtype=torch.bfloat16)
                    dense_bytes += param.data.numel() * 2; loaded_tensors += 1
            self.streamed[i] = PrefetchDiskStreamedMoe(block, cfg, stage, store, i)
        torch.cuda.synchronize()
        print(f"[q3o-win] hybrid_disk installed on layers {placement['streamed_layers']} ({loaded_tensors} dense tensors, {dense_bytes / 2**20:.0f} MiB)", flush=True)

    def _release_redundant_host_copies(self, placement) -> dict:
        """The layered load materialises the streamed layers' experts on CPU; the frozen DiskStreamedMoe never reads
        them (it mmaps the shards). Release them. posix_fadvise does not exist on Windows: explicitly skipped."""
        import gc
        import torch
        layers = self.model.thinker.model.layers
        released = 0; released_bytes = 0
        for i in placement.get("streamed_layers", []):
            for pname, p in list(layers[i].mlp.experts.named_parameters(recurse=True)):
                if p.device.type == "cpu" and p.numel() > 0:
                    released_bytes += p.numel() * p.element_size(); p.data = torch.empty(0, dtype=p.dtype, device="cpu"); released += 1
        gc.collect()
        try:
            import ctypes
            ctypes.windll.kernel32.SetProcessWorkingSetSize(ctypes.c_void_p(-1), ctypes.c_size_t(-1), ctypes.c_size_t(-1))  # EmptyWorkingSet: touched page-cache pages of the shards leave the working set
        except Exception:  # noqa: BLE001
            pass
        return {"released_cpu_expert_tensors": released, "released_cpu_expert_bytes": released_bytes, "released_cpu_expert_gib": round(released_bytes / 2**30, 3),
                "posix_fadvise": "not applicable on Windows (skipped)", "host_mem_after": host_mem_detail()}

    def _component_loading_receipt(self) -> dict:
        import torch
        m = self.model; thinker = m.thinker
        visual = getattr(thinker, "visual", None)
        dev = lambda mod: sorted({str(p.device) for p in mod.parameters()})  # noqa: E731
        layers = thinker.model.layers
        per_layer = []
        for i, layer in enumerate(layers):
            exp_dev = dev(layer.mlp.experts); dense = [p for n, p in layer.named_parameters() if not n.startswith("mlp.experts")]
            per_layer.append({"layer": i, "expert_devices": exp_dev, "expert_param_bytes": sum(p.numel() * p.element_size() for p in layer.mlp.experts.parameters()),
                              "dense_devices": sorted({str(p.device) for p in dense}), "forward_is_frozen_deterministic": _is_frozen_forward(layer.mlp)})
        all_gpu = sum(1 for c in per_layer if c["expert_devices"] == ["cuda:0"] and c["dense_devices"] == ["cuda:0"])
        return {"schema": "yue2-r3-q3o-component-loading/1", "enable_audio_output": bool(m.config.enable_audio_output),
                "talker_loaded": getattr(m, "talker", None) is not None, "code2wav_loaded": getattr(m, "code2wav", None) is not None,
                "visual_loaded": visual is not None, "visual_params": int(sum(p.numel() for p in visual.parameters())) if visual is not None else 0,
                "visual_device": dev(visual) if visual is not None else [], "visual_forward_calls": 0,
                "audio_tower_params": int(sum(p.numel() for p in thinker.audio_tower.parameters())), "audio_tower_device": dev(thinker.audio_tower),
                "text_layers": len(layers), "expert_modules": sum(len(layer.mlp.experts) for layer in layers),
                "text_params": int(sum(p.numel() for p in thinker.model.parameters())),
                "lm_head_tied_to_embeddings": bool(thinker.lm_head.weight.data_ptr() == thinker.model.embed_tokens.weight.data_ptr()),
                "lm_head_vocab_size": int(thinker.lm_head.weight.shape[0]),
                "param_count_total": int(sum(p.numel() for p in m.parameters())), "param_GiB_bf16": round(sum(p.numel() for p in m.parameters()) * 2 / 2**30, 3),
                "n_moe_layers_all_experts_and_dense_on_gpu": all_gpu,
                "n_moe_blocks_frozen_deterministic_forward": sum(1 for c in per_layer if c["forward_is_frozen_deterministic"]),
                "parameter_dtypes": sorted({str(p.dtype) for p in m.parameters()}), "layers": per_layer,
                "note": "talker/code2wav are never instantiated when enable_audio_output=False (official __init__); "
                        "visual is loaded on CPU and never executed for audio-only input (official forward calls it only for pixel_values / pixel_values_videos)"}

    def _install_audio_tower_guard(self):
        """Verify feature_lens / chunk_num / chunk_lengths / after-CNN lengths against a CPU integer reference
        BEFORE the official forward builds its Python lists; verify the output shape afterwards."""
        import torch
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths
        tower = self.model.thinker.audio_tower
        orig = tower.forward
        dev = next(tower.parameters()).device
        self.audio_guard_stats = {"guarded_calls": 0, "last": None}
        stats = self.audio_guard_stats

        def guarded(input_features, feature_lens=None, aftercnn_lens=None):
            if feature_lens is None:
                raise CanaryFailure("audio tower called without feature_lens")
            fl_cpu = [int(v) for v in feature_lens.detach().to("cpu").long().tolist()]
            n_win = int(tower.n_window) * 2
            frames = int(input_features.shape[-1])
            exp_chunks = [(L + n_win - 1) // n_win for L in fl_cpu]
            gpu_chunks = [int(v) for v in torch.ceil(feature_lens.to(dev) / n_win).long().to("cpu").tolist()]  # official line 715
            gpu_after = [int(v) for v in _get_feat_extract_output_lengths(feature_lens.to(dev)).to("cpu").tolist()]  # official line 714 (module-level helper)
            exp_after = [after_cnn_length_cpu(L, n_win) for L in fl_cpu]  # CPU integer replica (13 frames per 100-frame chunk)
            chunk_lengths = []
            for L, n in zip(fl_cpu, exp_chunks):
                cl = [n_win] * n
                if L % n_win:
                    cl[-1] = L % n_win
                chunk_lengths.extend(cl)
            ok = (gpu_chunks == exp_chunks and gpu_after == exp_after and sum(chunk_lengths) == sum(fl_cpu) and frames == sum(fl_cpu)
                  and all(0 < c <= n_win for c in chunk_lengths) and len(chunk_lengths) < 100000)
            stats["guarded_calls"] += 1
            stats["last"] = {"feature_lens": fl_cpu, "frames": frames, "chunk_num_gpu": gpu_chunks, "chunk_num_expected": exp_chunks,
                             "chunk_count": len(chunk_lengths), "chunk_lengths_sum": sum(chunk_lengths), "after_cnn_expected": exp_after, "after_cnn_gpu": gpu_after, "ok": ok}
            self._log({"event": "audio_tower_guard", **stats["last"]})
            if not ok:
                raise CanaryFailure(f"audio tower chunk guard failed: {stats['last']}")
            out = orig(input_features, feature_lens=feature_lens, aftercnn_lens=aftercnn_lens)
            want_rows = sum(exp_after); got_rows = int(out.last_hidden_state.shape[0])
            if got_rows != want_rows:
                raise CanaryFailure(f"audio tower output rows {got_rows} != expected {want_rows}")
            stats["last"]["output_shape"] = list(out.last_hidden_state.shape)
            return out

        tower.forward = guarded
        visual = getattr(self.model.thinker, "visual", None)
        if visual is not None:
            def _never(mod, args):
                self.component_loading["visual_forward_calls"] += 1
                raise RuntimeError("vision encoder was invoked on the audio-only path")
            visual.register_forward_pre_hook(_never)

    def _install_progress_streamer(self):
        """Token-level progress through the official HF `streamer` hook (observation only)."""
        model = self.llm.model
        orig_generate = model.generate
        journal = self._log
        tok = getattr(getattr(self.llm, "processor", None), "tokenizer", None)
        worker = self

        class _ProgressStreamer:
            def __init__(self, every=8):
                self.every, self.calls, self.t0 = every, 0, time.perf_counter(); self.ids = []

            def put(self, value):
                self.calls += 1
                if self.calls > 1:
                    try:
                        self.ids.extend(int(t) for t in value[0].reshape(-1).tolist())
                    except Exception:  # noqa: BLE001
                        pass
                new = self.calls - 1
                if new > 0 and new % self.every == 0:
                    el = time.perf_counter() - self.t0
                    ev = {"event": "decode_progress", "new_tokens": new, "elapsed_s": round(el, 2), "tok_per_s": round(new / el, 3)}
                    if new % 64 == 0 and tok is not None:
                        text = tok.decode(self.ids, skip_special_tokens=False); ev["text_head"] = text[:160]; ev["text_tail"] = text[-160:]
                    journal(ev)
                    if worker.on_progress is not None:
                        worker.on_progress(ev)

            def end(self):
                el = time.perf_counter() - self.t0
                text = tok.decode(self.ids, skip_special_tokens=False) if tok is not None else ""
                journal({"event": "decode_end", "new_tokens": self.calls - 1, "elapsed_s": round(el, 2), "tok_per_s": round(max(self.calls - 1, 1) / el, 3),
                         "text_len": len(text), "text_head": text[:200], "text_tail": text[-200:], "first_ids": self.ids[:12], "last_ids": self.ids[-12:]})

        def generate_with_progress(*args, **kwargs):
            kwargs.setdefault("streamer", _ProgressStreamer())
            return orig_generate(*args, **kwargs)

        model.generate = generate_with_progress
        self.on_progress = None


def _is_frozen_forward(block) -> bool:
    fn = getattr(getattr(block, "forward", None), "__func__", None)
    if fn is None:
        return False
    dummy = type("B", (), {})()
    codes = {frozen.make_moe_forward(dummy, lambda i, x: x, None).__code__, make_moe_forward_pipelined(dummy, lambda i, x: x, None).__code__,
             make_moe_forward_grouped(dummy, lambda i, x: x, None).__code__, make_moe_forward_hybrid(dummy, lambda i, x: x, None).__code__}
    return fn.__code__ in codes


# --------------------------------------------------------------------------- #
# placement / config helpers
# --------------------------------------------------------------------------- #
def load_cfg(model_dir: str) -> dict:
    full = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    cfg = full["thinker_config"]["text_config"]; audio = full["thinker_config"]["audio_config"]
    tower = audio["encoder_layers"] * (4 * audio["d_model"] * audio["d_model"] + 2 * audio["d_model"] * audio["encoder_ffn_dim"]) + audio["d_model"] * audio["downsample_hidden_size"]
    out = {k: cfg[k] for k in ("num_hidden_layers", "hidden_size", "moe_intermediate_size", "num_experts", "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size")}
    out["audio_tower_bytes"] = int(tower * 2)
    return out


def plan_placement_win(cfg: dict, reserve_gib: float, n_resident: int | None, mode: str = "hybrid_disk") -> dict:
    """Explicit split (mission §7: n_resident 30 / 33 / 36 ...; 'resident' = all layers) or the frozen planner
    arithmetic against the MEASURED usable pool (Q3O_USABLE_POOL_GIB)."""
    import torch
    n = cfg["num_hidden_layers"]
    expert_b = frozen.layer_expert_bytes(cfg); dense_b = frozen.layer_dense_bytes(cfg)
    vocab_b = 2 * cfg["vocab_size"] * cfg["hidden_size"] * 2; audio_b = cfg.get("audio_tower_bytes", 1_300_000_000)
    if mode == "resident":
        n_res = n
    elif n_resident is not None:
        n_res = int(n_resident)
    else:
        free, total = torch.cuda.mem_get_info()
        usable = int(float(os.environ.get("Q3O_USABLE_POOL_GIB", "50")) * 2**30)
        budget = min(int(free), usable) - int(reserve_gib * 2**30)
        n_res = max(0, min(n, (budget - vocab_b - n * dense_b - audio_b) // expert_b))
    if not 0 <= n_res <= n:
        raise ValueError(f"n_resident must be in 0..{n}, got {n_res}")
    streamed = sorted(set(range(n)) - set(range(n_res)))
    device_map = {"thinker.audio_tower": 0, "thinker.visual": "cpu", "thinker.model.embed_tokens": 0,
                  **{f"thinker.model.layers.{i}": (0 if i < n_res else "cpu") for i in range(n)},
                  "thinker.model.rotary_emb": 0, "thinker.model.norm": 0, "thinker.lm_head": 0}
    return {"mode": mode, "device_map": device_map, "load_layout": "layered",
            "effective_layout": {"gpu": ["audio_tower", "embed_tokens", "lm_head", "norm", "all dense parts of all layers", f"experts of layers 0..{n_res - 1}"],
                                 "disk_streamed": [f"experts of layers {n_res}..{n - 1} (mmap per forward, frozen DiskStreamedMoe)"] if streamed else [],
                                 "cpu_offloaded_unused": ["visual"]},
            "resident_layers": n_res, "streamed_layers": streamed, "cfg": cfg,
            "receipt": {"mode": mode, "resident_layers": n_res, "streamed_layer_count": len(streamed), "reserve_gib": reserve_gib,
                        "per_layer_expert_bytes": expert_b, "per_layer_dense_bytes": dense_b, "resident_expert_bytes": n_res * expert_b,
                        "streamed_expert_bytes": len(streamed) * expert_b, "vocab_lm_head_bytes": vocab_b, "audio_tower_bytes": audio_b,
                        "usable_pool_gib_env": os.environ.get("Q3O_USABLE_POOL_GIB", "50 (default)"),
                        "source": "explicit --n-resident" if (n_resident is not None or mode == "resident") else "frozen planner arithmetic vs measured usable pool",
                        "cpu_offload": False, "disk_offload": mode == "hybrid_disk",
                        "disk_offload_kind": "mmap safetensors expert store (frozen DiskStreamedMoe)" if mode == "hybrid_disk" else None}}


# --------------------------------------------------------------------------- #
# the bridge (worker = TCP client; the control plane in WSL2 is the TCP server)
# --------------------------------------------------------------------------- #
class Bridge:
    def __init__(self, host, port):
        self.sock = socket.create_connection((host, port), timeout=1800)
        self.lock = threading.Lock(); self.n_req = 0; self.n_bytes_in = 0

    def send_frame(self, payload: bytes):
        with self.lock:
            self.sock.sendall(FRAME_MAGIC + struct.pack("<Q", len(payload)) + payload)

    def send(self, obj):
        self.send_frame(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _recv_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(min(1 << 22, n - len(buf)))
            if not chunk:
                raise ConnectionError("bridge closed by the control plane")
            buf.extend(chunk)
        return bytes(buf)

    def recv_frame(self) -> bytes:
        hdr = self._recv_exact(12)
        if hdr[:4] != FRAME_MAGIC:
            raise ConnectionError("bad frame magic")
        (n,) = struct.unpack("<Q", hdr[4:])
        if n > (1 << 31):
            raise ConnectionError(f"frame too large: {n}")
        return self._recv_exact(n)

    def recv(self):
        obj = json.loads(self.recv_frame().decode("utf-8"))
        if obj.get("type") == "GENERATE":
            buffers = [self.recv_frame() for _ in obj.get("audios", [])]
            obj["_buffers"] = buffers; self.n_bytes_in += sum(len(b) for b in buffers)
        return obj


class _Journal:
    """Append-only JSONL. fsync only on result-bearing events; progress events are flushed but not fsync'ed
    (an fsync from a 70-GiB process on NTFS costs up to hundreds of milliseconds and would throttle decoding)."""
    NO_FSYNC = {"decode_progress", "canary_pre", "canary_post", "audio_tower_guard", "bridge_progress"}

    def __init__(self, path: Path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True); self._fh = self.path.open("a", encoding="utf-8")

    def __call__(self, ev):
        ev = {"ts": utcnow(), **ev}
        self._fh.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n"); self._fh.flush()
        if ev.get("event") not in self.NO_FSYNC:
            os.fsync(self._fh.fileno())

    def close(self):
        try:
            self._fh.close()
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# request handling
# --------------------------------------------------------------------------- #
def handle_generate(core, req, journal) -> dict:
    import hashlib
    import numpy as np
    import torch
    rid = req.get("id"); t0 = time.perf_counter()
    can_pre = platform_canary()
    journal({"event": "canary_pre", "id": rid, **can_pre})
    if not can_pre["all_ok"]:
        return {"type": "RESULT", "id": rid, "ok": False, "error": "platform canary failed before generation", "canary_pre": can_pre}
    audios, pcm_shas = [], []
    for meta, buf in zip(req["audios"], req["_buffers"]):
        arr = np.frombuffer(buf, dtype=np.float32).reshape(meta["shape"]).copy()
        pcm_shas.append({"sha256": hashlib.sha256(buf).hexdigest(), "samples": int(arr.reshape(-1).size), "matches_control": hashlib.sha256(buf).hexdigest() == meta.get("sha256")})
        audios.append(arr)
    sampling = req.get("sampling") or {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "max_tokens": 1024}
    sp = frozen.ShimSamplingParams(temperature=float(sampling["temperature"]), top_p=float(sampling["top_p"]), top_k=int(sampling["top_k"]), max_tokens=int(sampling["max_tokens"]))
    inp = {"prompt": req["prompt"], "multi_modal_data": {"audio": audios}, "mm_processor_kwargs": {"use_audio_in_video": False}}
    prompt_sha = hashlib.sha256(req["prompt"].encode("utf-8")).hexdigest()
    captured: dict[str, Any] = {}
    proc = core.llm.processor
    orig_call = proc.__class__.__call__

    def capture(self, *args, **kwargs):
        batch = orig_call(self, *args, **kwargs)
        captured["input_ids"] = batch["input_ids"][0].tolist()
        captured["input_ids_sha256"] = hashlib.sha256(json.dumps(captured["input_ids"]).encode()).hexdigest()
        captured["feature_attention_mask_sum"] = [int(v) for v in batch["feature_attention_mask"].sum(-1).tolist()] if "feature_attention_mask" in batch else None
        captured["feature_frames"] = int(batch["input_features"].shape[-1]) if "input_features" in batch else None
        captured["input_features_shape"] = list(batch["input_features"].shape) if "input_features" in batch else None
        return batch

    proc.__class__.__call__ = capture
    try:
        outputs = core.llm.generate([inp], sampling_params=sp)
    except Exception as exc:  # noqa: BLE001
        journal({"event": "generate_error", "id": rid, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:]})
        can_post = platform_canary()
        return {"type": "RESULT", "id": rid, "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:],
                "canary_pre": can_pre, "canary_post": can_post, "prompt_sha256": prompt_sha, "pcm_sha256": pcm_shas}
    finally:
        proc.__class__.__call__ = orig_call
    can_post = platform_canary()
    out = outputs[0].outputs[0]
    lm = dict(core.llm.last_metrics or {})
    free, total = torch.cuda.mem_get_info()
    fp = core.engine_identity["runtime_fingerprint"]
    resp = {"type": "RESULT", "id": rid, "ok": True, "text": out.text, "token_ids": list(out.token_ids), "finish_reason": out.finish_reason,
            "metrics": lm, "prompt_sha256": prompt_sha, "pcm_sha256": pcm_shas, "input_ids": captured.get("input_ids"), "input_ids_sha256": captured.get("input_ids_sha256"),
            "feature_frames": captured.get("feature_frames"), "feature_attention_mask_sum": captured.get("feature_attention_mask_sum"),
            "input_features_shape": captured.get("input_features_shape"), "sampling": sampling, "audio_tower_guard": copy.deepcopy(core.audio_guard_stats.get("last")),
            "canary_pre": can_pre, "canary_post": can_post, "canary_all_ok": can_pre["all_ok"] and can_post["all_ok"],
            "engine_variant": core.engine_identity["variant"], "model_identity": MODEL_IDENTITY,
            "runtime_fingerprint_sha256": fp["fingerprint_sha256"],
            "runtime_fingerprint": {k: fp[k] for k in ("os", "python", "torch", "hip", "gpu", "gcn_arch", "torch_config_sha256", "sdpa_backends_enabled", "cudnn_miopen_enabled")},
            "driver_version": windows_driver_version(),
            "vram_free_after_bytes": int(free), "vram_max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "wall_seconds": round(time.perf_counter() - t0, 3), "host_mem": host_mem(),
            "gpu_committed": (core.timeline.pdh.sample() if core.timeline and core.timeline.pdh else None), "utc": utcnow()}
    journal({"event": "generate_done", "id": rid, "wall_seconds": resp["wall_seconds"], "generated_tokens": len(out.token_ids), "finish_reason": out.finish_reason,
             "prompt_tokens": lm.get("prompt_tokens"), "feature_frames": lm.get("feature_frames"), "canary_all_ok": resp["canary_all_ok"],
             "prompt_sha256": prompt_sha, "input_ids_sha256": resp["input_ids_sha256"], "gpu_committed": resp["gpu_committed"]})
    return resp


def audio_tower_validation(core, audio_paths: str, out: Path, journal, cpu_reference: bool, reps: int = 3) -> int:
    """Mission §6: real songs -> frozen audio preprocessing -> GPU audio tower (3 reps) vs CPU bf16 tower."""
    import numpy as np
    import torch
    import qwen_omni_utils
    tower = core.model.thinker.audio_tower; proc = core.llm.processor
    results = []
    cpu_tower = None
    if cpu_reference:
        # a FRESH official instance (not a deepcopy: the GPU tower's forward carries the guard wrapper) with the same weights
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
        cpu_tower = Qwen3OmniMoeAudioEncoder._from_config(core.model.config.thinker_config.audio_config).to(torch.bfloat16)
        cpu_tower.load_state_dict({k: v.detach().to("cpu") for k, v in tower.state_dict().items()}, strict=True)
        cpu_tower.eval()
    for p in [s.strip() for s in audio_paths.split(",") if s.strip()]:
        if p.lower().endswith(".f32"):
            # raw float32 PCM decoded by the FROZEN decoder on the control plane (the Windows libsndfile build rounds
            # MP3 samples differently: same sample count, max |diff| 1.8e-7 -> the frozen PCM is the authoritative input)
            audio = np.fromfile(p, dtype="<f4").astype(np.float32)
        else:
            conv = [{"role": "user", "content": [{"type": "audio", "audio": p}]}]
            audios, _, _ = qwen_omni_utils.process_mm_info(conv, use_audio_in_video=False)  # the frozen decoder path (librosa/soundfile)
            audio = np.asarray(audios[0] if not isinstance(audios[0], (tuple, list)) else audios[0][1], dtype=np.float32)
        pcm_sha = hashlib.sha256(audio.tobytes()).hexdigest()
        arr = frozen.pad_to_hop_length(audio, proc.feature_extractor.hop_length)
        batch = proc(text=[""], audio=[arr], return_tensors="pt", truncation=False)
        feats = batch["input_features"][0].to(torch.bfloat16); flens = batch["feature_attention_mask"].sum(-1).to(torch.int64)  # (n_mels, T) as get_audio_features passes it (batch 1, no padding)
        L = int(flens[0])
        journal({"event": "audio_validate_input", "file_alias": Path(p).name, "input_samples": int(audio.shape[-1]), "pcm_sha256": pcm_sha, "feature_frames": L})
        gpu_outs = []
        for r in range(reps):
            torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
            with torch.inference_mode():
                g = tower(feats.to("cuda"), feature_lens=flens.to("cuda")).last_hidden_state
            torch.cuda.synchronize()
            g = g.float().cpu(); torch.cuda.synchronize()
            gpu_outs.append(g)
            core._log({"event": "audio_validate_rep", "rep": r, "seconds": round(time.perf_counter() - t0, 3), "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                       "repeat_rel_l2_vs_rep0": float((g - gpu_outs[0]).norm() / max(float(gpu_outs[0].norm()), 1e-9)) if r else 0.0, "shape": list(g.shape)})
        song = {"file_alias": Path(p).name, "input_samples": int(audio.shape[-1]), "audio_seconds": round(audio.shape[-1] / 16000, 3), "pcm_sha256": pcm_sha,
                "feature_frames": L, "expected_chunks": (L + 99) // 100, "output_shape": list(g.shape),
                "expected_rows_from_cpu_integer_reference": after_cnn_length_cpu(L),  # module-level helper, CPU integers
                "guard": copy.deepcopy(core.audio_guard_stats.get("last")),
                "gpu_reps": [{"rep": r, "repeat_rel_l2_vs_rep0": float((o - gpu_outs[0]).norm() / max(float(gpu_outs[0].norm()), 1e-9)) if r else 0.0} for r, o in enumerate(gpu_outs)],
                "gpu_vs_cpu_bf16": None}
        if cpu_tower is not None:
            t0 = time.perf_counter()
            with torch.inference_mode():
                c = cpu_tower(feats, feature_lens=flens).last_hidden_state.float()
            d = gpu_outs[0] - c
            song["gpu_vs_cpu_bf16"] = {"rel_l2": float(d.norm() / float(c.norm())), "max_abs": float(d.abs().max()),
                                       "snr_db": float(20 * torch.log10(c.norm() / max(float(d.norm()), 1e-12))), "cosine": float(torch.nn.functional.cosine_similarity(gpu_outs[0].reshape(-1), c.reshape(-1), dim=0)),
                                       "cpu_seconds": round(time.perf_counter() - t0, 2), "cpu_output_shape": list(c.shape)}
            del c
        results.append(song)
        core._log({"event": "audio_validate_result", **song})
    ok = all(s["guard"] and s["guard"]["ok"] and s["output_shape"][0] == s["expected_rows_from_cpu_integer_reference"] for s in results)
    if cpu_reference:
        ok = ok and all(s["gpu_vs_cpu_bf16"] and s["gpu_vs_cpu_bf16"]["rel_l2"] <= CANARY_REL_L2_MAX for s in results)
    doc = {"schema": "yue2-r3-q3o-audio-encoder-validation/1", "recorded_utc": utcnow(), "engine_variant": core.engine_identity["variant"],
           "runtime_fingerprint_sha256": core.engine_identity["runtime_fingerprint"]["fingerprint_sha256"], "cpu_reference": bool(cpu_reference), "reps": reps,
           "pass_band_rel_l2_max": CANARY_REL_L2_MAX, "passed": ok, "songs": results,
           "note": "GPU bf16 tower (MATH SDPA, MIOpen off) vs CPU bf16 tower on the same bf16 input features from the frozen "
                   "WhisperFeatureExtractor; rel_l2 at bf16 precision (~1e-2, R2 measured 1.69e-2) is the pass band; chunk / frame "
                   "arithmetic is checked against a CPU integer reference before the official forward."}
    (out / "Q3O_AUDIO_ENCODER_VALIDATION.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"audio_validation_passed": ok, "songs": [{"file": s["file_alias"], "frames": s["feature_frames"], "shape": s["output_shape"], "gpu_vs_cpu": s["gpu_vs_cpu_bf16"]} for s in results]}, default=str, indent=1), flush=True)
    return 0 if ok else 1


def verify_model_sha256(model_dir: Path, identity_path: str, journal) -> dict:
    ident = json.loads(Path(identity_path).read_text(encoding="utf-8"))
    want = {k[len(MODEL_PREFIX):]: v for k, v in ident.get("verified_assets", {}).items() if k.startswith(MODEL_PREFIX)}
    res = {}
    t0 = time.time()
    for name, w in want.items():
        got = sha256_file(model_dir / name)
        res[name] = {"sha256": got, "status": "match" if got == w else "MISMATCH"}
    bad = [n for n, r in res.items() if r["status"] != "match"]
    out = {"schema": "yue2-r3-windows-model-identity/1", "recorded_utc": utcnow(), "repo_id": ident.get("repo_id"), "revision": ident.get("revision"),
           "model_dir_alias": "<workspace>/q3o_win/model", "files": res, "n": len(res), "mismatched": bad, "all_matched": not bad and len(res) > 0, "elapsed_s": round(time.time() - t0, 1)}
    if journal is not None:
        journal({"event": "model_sha256_verification", "n": len(res), "mismatched": bad, "elapsed_s": out["elapsed_s"]})
    return out


def worker_main(a) -> int:
    import torch
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    journal = _Journal(out / "q3o_win_worker_journal.jsonl")
    journal({"event": "worker_start", "pid": os.getpid(), "argv": sys.argv[1:], "mode": a.mode, "placement": a.placement, "n_resident": a.n_resident})
    if a.verify_sha256:
        mi = verify_model_sha256(Path(a.model_dir), a.verify_sha256, journal)
        (out / "WINDOWS_MODEL_IDENTITY.json").write_text(json.dumps(mi, indent=1), encoding="utf-8")
        if not mi["all_matched"]:
            journal({"event": "worker_abort", "reason": "model sha256 mismatch", "mismatched": mi["mismatched"]})
            print("MODEL_SHA256_MISMATCH", mi["mismatched"], flush=True)
            return 2
    cfg = load_cfg(a.model_dir)
    if cfg["vocab_size"] != EXPECTED_VOCAB:
        raise SystemExit(f"unexpected thinker vocab_size {cfg['vocab_size']} != {EXPECTED_VOCAB}")
    placement = plan_placement_win(cfg, a.reserve_gib, a.n_resident, a.placement)
    journal({"event": "placement", **{k: v for k, v in placement.items() if k not in ("device_map", "cfg")}, "device_map": placement["device_map"]})
    core = WinJudgeCore(_Cfg(a.model_dir), placement=placement, journal=journal, timeline_path=str(out / "Q3O_MEMORY_TIMELINE.csv"))
    (out / "Q3O_COMPONENT_LOADING.json").write_text(json.dumps(core.component_loading, indent=1), encoding="utf-8")
    (out / "Q3O_MEMORY_PLACEMENT.json").write_text(json.dumps({"placement": {k: v for k, v in placement.items() if k not in ("device_map", "cfg")},
                                                               "gpu_committed_after_load": core.engine_identity.get("gpu_committed_after_load"),
                                                               "host_mem_after_load": core.engine_identity.get("host_mem_after_load"),
                                                               "vram_free_after_load_bytes": core.engine_identity.get("vram_free_after_load_bytes")}, indent=1, default=str), encoding="utf-8")
    (out / "WINDOWS_RUNTIME_FINGERPRINT.json").write_text(json.dumps(core.engine_identity["runtime_fingerprint"], indent=1), encoding="utf-8")
    (out / "engine_identity.json").write_text(json.dumps(core.engine_identity, indent=1, default=str), encoding="utf-8")
    rc = 0
    if a.audio_validate:
        rc = audio_tower_validation(core, a.audio_validate, out, journal, a.cpu_reference, a.reps)
        journal({"event": "audio_validation_done", "rc": rc})
    if a.mode != "serve":
        peak = core.timeline.stop() if core.timeline else None
        journal({"event": "worker_exit", "mode": a.mode, "rc": rc, "timeline_peak": peak, "host_mem": host_mem()})
        print(json.dumps({"status": "ok" if rc == 0 else "audio_validation_failed", "variant": core.engine_identity["variant"],
                          "talker_loaded": core.component_loading["talker_loaded"], "code2wav_loaded": core.component_loading["code2wav_loaded"],
                          "visual_device": core.component_loading["visual_device"], "resident": placement["resident_layers"], "streamed": len(placement["streamed_layers"])}), flush=True)
        return rc
    # ---- serve the control plane ----
    token = Path(a.token_file).read_text(encoding="utf-8").strip()
    bridge = Bridge(a.host, a.port)
    fp = core.engine_identity["runtime_fingerprint"]
    bridge.send({"type": "HELLO", "protocol": 1, "token": token, "worker_pid": os.getpid(), "runtime_fingerprint_sha256": fp["fingerprint_sha256"],
                 "runtime_fingerprint": fp, "engine_identity": {k: v for k, v in core.engine_identity.items() if k != "runtime_fingerprint"},
                 "placement": {k: v for k, v in placement.items() if k not in ("device_map", "cfg")}, "component_loading": core.component_loading})
    ack = bridge.recv()
    if ack.get("type") != "HELLO_ACK":
        journal({"event": "bridge_handshake_failed", "ack": ack}); print("BRIDGE_HANDSHAKE_FAILED", ack, flush=True); return 3
    journal({"event": "bridge_ready", "control": ack})
    core.on_progress = lambda ev: bridge.send({"type": "PROGRESS", **ev})
    (out / "BRIDGE_READY.json").write_text(json.dumps({"utc": utcnow(), "host": a.host, "port": a.port, "engine_variant": core.engine_identity["variant"],
                                                        "runtime_fingerprint_sha256": fp["fingerprint_sha256"]}, indent=1), encoding="utf-8")
    print("BRIDGE_READY", flush=True)
    last_ok = True
    try:
        while True:
            req = bridge.recv()
            typ = req.get("type")
            if typ == "SHUTDOWN":
                journal({"event": "bridge_shutdown"}); break
            if typ == "PING":
                bridge.send({"type": "PONG", "n_req": bridge.n_req, "last_canary_ok": last_ok, "utc": utcnow()}); continue
            if typ == "CANARY":
                bridge.send({"type": "CANARY_RESULT", **platform_canary()}); continue
            if typ != "GENERATE":
                bridge.send({"type": "ERROR", "id": req.get("id"), "error": f"unknown request type {typ}"}); continue
            bridge.n_req += 1
            resp = handle_generate(core, req, journal)
            last_ok = bool(resp.get("ok")) and bool(resp.get("canary_all_ok"))
            bridge.send(resp)
    except (ConnectionError, OSError) as exc:
        journal({"event": "bridge_closed", "error": repr(exc)})
    peak = core.timeline.stop() if core.timeline else None
    journal({"event": "worker_exit", "n_requests": bridge.n_req, "timeline_peak": peak, "host_mem": host_mem()})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--verify-sha256", default=None, help="MODEL_IDENTITY.json (verified_assets) to hash-check the shards before loading")
    ap.add_argument("--placement", default="hybrid_disk", choices=["hybrid_disk", "resident"])
    ap.add_argument("--n-resident", type=int, default=None, help="explicit resident MoE layers (mission §7: 30 / 33 / 36 ...)")
    ap.add_argument("--reserve-gib", type=float, default=8.0)
    ap.add_argument("--mode", default="serve", choices=["serve", "verify"])
    ap.add_argument("--audio-validate", default=None, help="comma-separated MP3s; validates the GPU audio tower (3 reps + CPU bf16 reference)")
    ap.add_argument("--cpu-reference", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=47100)
    ap.add_argument("--token-file", default=None, help="shared secret file (one line) that authenticates the bridge")
    return worker_main(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
