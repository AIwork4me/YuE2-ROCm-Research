#!/usr/bin/env python3
"""Radeon 8060S (gfx1151, WSL2, 128 GB unified memory) extension of the frozen ROCm Q3O judge engine.

Lineage
  * v1.4  D/scripts/q3o_rocm_engine.py        sha256 91d9b5bf...  (frozen engine; layered + pinned hybrid)
  * v1.5  E/scripts/q3o_rocm_engine_v15.py    sha256 66f2f32b...  (+ mmap disk hybrid)
  * v1.6q F/scripts/q3o_rocm_engine_v16q.py   (this file)        (+ full-GPU-resident placement,
                                                                 memory timeline, device-map verifier)

Everything that touches numbers is inherited byte-for-byte from the frozen v15 module:
`make_moe_forward` (router softmax -> deterministic_topk -> per-expert MLP -> index_add order),
`deterministic_topk` (STABLE_SORT_TOPK_LOWEST_INDEX_TIES), `HfGenerateEngine.generate`
(vLLM-parity pad_to_hop_length + WhisperFeatureExtractor, truncation=False, greedy, max_tokens=1024,
eos 151645) and `install_deterministic_routing` (patches ALL MoE blocks, resident or streamed).
This module only adds:

  * placement mode "resident" (Plan A): the whole thinker (48/48 MoE layers incl. every expert,
    audio tower, embeddings, LM head) is loaded straight onto the GPU with an explicit device_map;
    no CPU expert offload, no disk streaming. `install_deterministic_routing(model, {})` then
    patches every MoE block to call its own resident expert modules (same expert_fn the frozen
    engine uses for resident layers in hybrid mode).
  * `plan_placement_v16q`: the unified-memory planner. It never adds GPU memory to host memory:
    it budgets the thinker against the GPU-visible pool reported by `torch.cuda.mem_get_info()`
    on this device, and only selects "resident" when the weights + reserve fit. Otherwise it falls
    back to the frozen "hybrid" / "hybrid_disk" planner unchanged.
  * `MemoryTimeline`: background sampler (GPU allocated/reserved/free, host VmRSS/VmHWM/VmSwap,
    WSL MemAvailable) -> CSV, for Q3O_MEMORY_TIMELINE.csv.
  * `verify_device_map`: per-module tensor device/dtype census -> Q3O_DEVICE_MAP.json and the
    48-block routing installation proof (G06/G07).
"""
from __future__ import annotations

import csv
import json
import os
import threading
import time
import types
from pathlib import Path
from typing import Any

import q3o_rocm_engine_v15 as frozen  # verbatim frozen module (sha256 66f2f32b...)

VARIANT_ID = "ROCM_PORTED_Q3O_SDPA_RESIDENT_V1"
FROZEN_VARIANT_ID = frozen.VARIANT_ID
ROUTING_VARIANT = "STABLE_SORT_TOPK_LOWEST_INDEX_TIES"
_FROZEN_VARIANT_FOR = frozen.variant_for


def variant_for(placement) -> str:
    mode = (placement or {}).get("mode")
    if mode == "resident":
        return VARIANT_ID
    return _FROZEN_VARIANT_FOR(placement)


# The frozen engine looks `variant_for` up in its module globals at call time (both in
# RocmJudgeCore.__init__ and install_judge_patch), so re-pointing the attribute labels the
# resident engine correctly without editing the frozen file.
frozen.variant_for = variant_for


# --------------------------------------------------------------------------- #
# unified-memory placement planning (pure arithmetic; unit-tested)
# --------------------------------------------------------------------------- #
def thinker_weight_bytes(cfg: dict[str, Any]) -> int:
    n = cfg["num_hidden_layers"]
    return n * (frozen.layer_expert_bytes(cfg) + frozen.layer_dense_bytes(cfg)) + \
        2 * cfg["vocab_size"] * cfg["hidden_size"] * 2 + cfg.get("audio_tower_bytes", 1_300_000_000)


def plan_placement_v16q(
    cfg: dict[str, Any],
    free_vram_bytes: int,
    total_vram_bytes: int,
    mode: str = "auto",
    reserve_gib: float = 8.0,
    reserve_fallback_gib: float | None = None,
) -> dict[str, Any]:
    """Pick the placement for this device. `auto` = resident if it fits, else hybrid, else hybrid_disk.

    The 8060S is an APU: GPU memory, WSL2 guest RAM and the Windows host all draw on one 128 GB
    pool. Only the GPU-visible pool (`free_vram_bytes` from the HIP runtime) is budgeted here;
    host RAM is NOT added to it (that would double count the same bytes).

    `reserve_gib` is THE reserve for every mode (resident fit test AND the frozen hybrid planner);
    it is reported in the receipt as `reserve_gib`. `reserve_fallback_gib` is only used when
    `reserve_gib` is None (legacy callers). With the 8060S pool (50 GiB) this gives
    reserve 4.5 -> 36/12, 8 -> 33/15, 12 -> 30/18 resident/streamed layers (unit-tested)."""
    if reserve_gib is None:
        reserve_gib = 4.5 if reserve_fallback_gib is None else reserve_fallback_gib
    reserve_gib = float(reserve_gib)
    reserve = int(reserve_gib * 1024**3)
    weights = thinker_weight_bytes(cfg)
    n = cfg["num_hidden_layers"]
    # The HIP/DXG pool report (total 102.9 GiB / free ~101 GiB) is NOMINAL on this APU under WSL2.
    # Measured (bw_cliff.json): committed GPU memory reads at ~215 GiB/s up to 54 GiB and the
    # context collapses at 56 GiB (Windows shared-GPU-memory budget). Only the measured usable
    # pool is budgeted; host RAM is never added to it.
    usable = int(float(os.environ.get("Q3O_USABLE_POOL_GIB", "50")) * 1024**3)
    budget_vram = min(int(free_vram_bytes), usable)
    fits = budget_vram - reserve >= weights
    receipt = {
        "device_pool_total_bytes": int(total_vram_bytes),
        "device_pool_free_bytes": int(free_vram_bytes),
        "measured_usable_pool_bytes": usable,
        "measured_usable_pool_gib": round(usable / 2**30, 2),
        "planner_free_vram_bytes": budget_vram,
        "budget_source": "min(mem_get_info free, Q3O_USABLE_POOL_GIB); cliff measured at 56 GiB committed",
        "thinker_weight_bytes": int(weights),
        "thinker_weight_gib": round(weights / 2**30, 3),
        "reserve_bytes": reserve,
        "reserve_gib": reserve_gib,
        "budget_after_reserve_bytes": int(free_vram_bytes - reserve),
        "fits_resident": bool(fits),
        "per_layer_expert_bytes": frozen.layer_expert_bytes(cfg),
        "per_layer_dense_bytes": frozen.layer_dense_bytes(cfg),
        "note": "unified memory: GPU pool and host RAM are the same physical bytes; host RAM is not added",
    }
    if mode == "auto":
        mode = "resident" if fits else "hybrid"
    if mode == "resident":
        if not fits:
            raise ValueError(f"resident placement requested but thinker weights {weights/2**30:.2f} GiB "
                             f"do not fit in free pool {free_vram_bytes/2**30:.2f} GiB with {reserve_gib} GiB reserve")
        device_map = {
            "thinker.audio_tower": 0,
            "thinker.visual": "cpu",
            "thinker.model.embed_tokens": 0,
            **{f"thinker.model.layers.{i}": 0 for i in range(n)},
            "thinker.model.rotary_emb": 0,
            "thinker.model.norm": 0,
            "thinker.lm_head": 0,
        }
        return {
            "mode": "resident",
            "device_map": device_map,
            "load_layout": "resident",
            "effective_layout": {
                "gpu": ["audio_tower", "embed_tokens", "lm_head", "norm", "all dense parts of all layers",
                        f"experts of layers 0..{n - 1}"],
                "cpu_pinned": [], "cpu_offloaded_unused": ["visual"], "disk_streamed": [],
            },
            "resident_layers": n,
            "streamed_layers": [],
            "receipt": receipt,
        }
    if mode in ("hybrid", "hybrid_disk"):
        # frozen hybrid planner (layered load, then _install_hybrid / _install_hybrid_disk: dense parts of
        # all layers on GPU, experts of the tail layers streamed per forward) against the MEASURED usable
        # pool instead of the nominal mem_get_info free value. The SAME reserve_gib drives the layer count.
        plan = frozen.plan_placement(cfg, budget_vram, "hybrid", reserve_bytes=reserve)
        plan["mode"] = mode
        plan["receipt"]["unified_pool_receipt"] = receipt
        plan["receipt"]["reserve_gib"] = reserve_gib
        plan["receipt"]["reserve_source"] = "plan_placement_v16q(reserve_gib) -> frozen.plan_placement(reserve_bytes)"
        if mode == "hybrid":
            plan["receipt"]["cpu_offload"] = True
            plan["receipt"]["cpu_offload_kind"] = "pinned host expert buffers (frozen _install_hybrid)"
            plan["receipt"]["disk_offload"] = False
        else:
            # v1.5 disk-backed hybrid: same layout, streamed experts are mmap-read from the safetensors
            # shards (DiskExpertStore / DiskStreamedMoe via the frozen _install_hybrid_disk); no pinned copy
            plan["effective_layout"] = {
                "gpu": ["audio_tower", "embed_tokens", "lm_head", "norm", "all dense parts of all layers",
                        f"experts of layers 0..{plan['resident_layers'] - 1}"],
                "disk_streamed": [f"experts of layers {plan['resident_layers']}..{n - 1} (mmap per forward, v1.5 DiskExpertStore)"],
                "cpu_offloaded_unused": ["visual"],
            }
            plan["receipt"]["cpu_offload"] = False
            plan["receipt"]["cpu_offload_kind"] = None
            plan["receipt"]["disk_offload"] = True
            plan["receipt"]["disk_offload_kind"] = "mmap safetensors expert store (frozen _install_hybrid_disk)"
        return plan
    raise ValueError(f"unknown placement mode: {mode}")


# --------------------------------------------------------------------------- #
# memory timeline sampler
# --------------------------------------------------------------------------- #
def _proc_status_kb(keys=("VmRSS", "VmHWM", "VmSwap", "RssAnon", "RssFile", "RssShmem", "VmLck")):
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                k = line.split(":", 1)[0]
                if k in keys:
                    out[k + "_kB"] = int(line.split()[1])
    except OSError:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")):
                    k, v = line.split(":", 1)
                    out["wsl_" + k + "_kB"] = int(v.split()[0])
    except OSError:
        pass
    return out


class MemoryTimeline:
    """Background sampler -> CSV. Observation only; no effect on computation."""

    def __init__(self, path, interval_s: float = 2.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None
        self._t0 = time.time()
        self.rows = 0
        self.peak = {"gpu_allocated_bytes": 0, "gpu_reserved_bytes": 0, "gpu_used_bytes": 0, "VmRSS_kB": 0, "VmHWM_kB": 0}

    def _sample(self):
        # HOST-SIDE ONLY: torch's allocator counters are plain counters and /proc reads are file reads.
        # No HIP API (no mem_get_info) from this thread: a second thread entering HIP while the main
        # thread drives the GPU is a completion-signal race on the WSL2/dxg path. GPU-pool numbers come
        # from the main process at stage boundaries (journal) and the Windows-side sampler instead.
        import torch
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_s": round(time.time() - self._t0, 1),
            "gpu_total_bytes": -1, "gpu_free_bytes": -1, "gpu_used_bytes": -1,
            "gpu_allocated_bytes": int(torch.cuda.memory_allocated()),
            "gpu_reserved_bytes": int(torch.cuda.memory_reserved()),
            "gpu_max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
        rec.update(_proc_status_kb())
        for k in self.peak:
            if rec.get(k, 0) > self.peak[k]:
                self.peak[k] = rec[k]
        return rec

    def _run(self):
        with self.path.open("a", newline="") as f:
            w = None
            while not self._stop.is_set():
                try:
                    rec = self._sample()
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(rec.keys()))
                        w.writeheader()
                    w.writerow(rec)
                    f.flush()
                    self.rows += 1
                except Exception as exc:  # noqa: BLE001 - sampler must never kill the run
                    f.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n")
                    f.flush()
                self._stop.wait(self.interval_s)

    def start(self):
        self._thread = threading.Thread(target=self._run, name="q3o-mem-timeline", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        return self.peak


# --------------------------------------------------------------------------- #
# device-map + routing verification
# --------------------------------------------------------------------------- #
def verify_device_map(model, expected_mode: str) -> dict[str, Any]:
    """Census every parameter/buffer: device, dtype, bytes. Proves what is really resident."""
    import torch
    per_module: dict[str, dict[str, Any]] = {}
    totals = {"cuda": 0, "cpu": 0, "meta": 0, "other": 0}
    dtype_counts: dict[str, int] = {}
    devices = set()
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        dev = str(p.device)
        kind = "meta" if dev == "meta" else ("cuda" if dev.startswith("cuda") else ("cpu" if dev == "cpu" else "other"))
        nbytes = p.numel() * p.element_size() if kind != "meta" else 0
        totals[kind] += nbytes
        devices.add(dev)
        dtype_counts[str(p.dtype).replace("torch.", "")] = dtype_counts.get(str(p.dtype).replace("torch.", ""), 0) + 1
        # module key: strip the leaf parameter name
        key = name.rsplit(".", 1)[0] if "." in name else "(root)"
        m = per_module.setdefault(key, {"tensors": 0, "bytes": 0, "devices": set(), "dtypes": set()})
        m["tensors"] += 1
        m["bytes"] += nbytes
        m["devices"].add(dev)
        m["dtypes"].add(str(p.dtype).replace("torch.", ""))
    layers = getattr(getattr(model, "thinker", model), "model", None)
    layers = getattr(layers, "layers", None)
    layer_census = []
    moe_layers_all_gpu = 0
    if layers is not None:
        for i, layer in enumerate(layers):
            prefix = f"thinker.model.layers.{i}"
            exp = [k for k in per_module if k.startswith(prefix + ".mlp.experts.")]
            exp_devs = sorted({d for k in exp for d in per_module[k]["devices"]})
            exp_bytes = sum(per_module[k]["bytes"] for k in exp)
            dense_keys = [k for k in per_module if k.startswith(prefix + ".") and not k.startswith(prefix + ".mlp.experts.")]
            dense_devs = sorted({d for k in dense_keys for d in per_module[k]["devices"]})
            all_gpu = bool(exp) and exp_devs == ["cuda:0"] and dense_devs == ["cuda:0"]
            moe_layers_all_gpu += int(all_gpu)
            layer_census.append({"layer": i, "expert_modules": len(exp), "expert_devices": exp_devs,
                                 "expert_bytes": exp_bytes, "dense_devices": dense_devs, "all_gpu": all_gpu,
                                 "forward_is_frozen_deterministic": _is_frozen_forward(getattr(layer, "mlp", None))})
    n_moe = sum(1 for c in layer_census if c["expert_modules"] > 0)
    n_patched = sum(1 for c in layer_census if c["forward_is_frozen_deterministic"])
    param_dtypes = {str(p.dtype).replace("torch.", "") for p in model.parameters()}
    out = {
        "schema": "yue2-v16q-q3o-device-map/1",
        "expected_mode": expected_mode,
        "tensor_device_totals_bytes": totals,
        "dtype_counts": dtype_counts,
        "devices_seen": sorted(devices),
        "parameter_dtypes": sorted(param_dtypes),
        "all_parameters_bfloat16": param_dtypes == {"bfloat16"},
        "n_moe_layers": n_moe,
        "n_moe_layers_all_experts_and_dense_on_gpu": moe_layers_all_gpu,
        "n_moe_blocks_frozen_deterministic_forward": n_patched,
        "layers": layer_census,
        "hf_device_map": {k: str(v) for k, v in dict(getattr(model, "hf_device_map", {}) or {}).items()},
    }
    return out


def _reference_forward_code():
    """Code object of the closure `make_moe_forward` returns (same body for every block)."""
    dummy = types.SimpleNamespace(gate=None, top_k=8, norm_topk_prob=True, num_experts=2)
    return frozen.make_moe_forward(dummy, lambda idx, x: x).__code__


_REF_CODE = None


def _is_frozen_forward(block) -> bool:
    global _REF_CODE
    if block is None or not hasattr(block, "forward") or not hasattr(block, "experts"):
        return False
    fn = getattr(block.forward, "__func__", None)
    if fn is None:
        return False
    if _REF_CODE is None:
        _REF_CODE = _reference_forward_code()
    return fn.__code__ is _REF_CODE


# --------------------------------------------------------------------------- #
# host memory hygiene for the hybrid layout (no numerical effect)
# --------------------------------------------------------------------------- #
def release_redundant_host_copies(model, placement, model_dir) -> dict[str, Any]:
    """On this host the layered `from_pretrained(device_map=...)` MATERIALIZES the streamed layers'
    expert weights on CPU (13.5 GiB for 12 layers) while the frozen `_install_hybrid` already holds
    the same bytes in its pinned per-expert buffers. The frozen hybrid forward never calls
    `block.experts[...]` for streamed layers (it stages from the pinned buffer into the GPU module),
    so the CPU copies are dead weight that pushes the 60 GiB WSL guest into swap. Release them and
    drop the safetensors page cache. Purely memory management: no tensor that is read by any forward
    is touched (verified by the device-map census and the calibration run)."""
    import gc
    import os

    import torch

    layers = model.thinker.model.layers
    released = 0
    released_bytes = 0
    for i in placement.get("streamed_layers", []):
        for pname, p in list(layers[i].mlp.experts.named_parameters(recurse=True)):
            if p.device.type == "cpu" and p.numel() > 0:
                released_bytes += p.numel() * p.element_size()
                p.data = torch.empty(0, dtype=p.dtype, device="cpu")
                released += 1
    gc.collect()
    dropped_files = 0
    try:
        for f in sorted(Path(model_dir).glob("*.safetensors")):
            fd = os.open(str(f), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            dropped_files += 1
    except OSError:
        pass
    return {"released_cpu_expert_tensors": released, "released_cpu_expert_bytes": released_bytes,
            "released_cpu_expert_gib": round(released_bytes / 2**30, 3), "dropped_shard_page_cache_files": dropped_files,
            "host_mem_after": _proc_status_kb()}


# --------------------------------------------------------------------------- #
# engine core: frozen RocmJudgeCore + timeline + verification receipts
# --------------------------------------------------------------------------- #
class RocmJudgeCoreV16q(frozen.RocmJudgeCore):
    """Frozen core with resident placement and observation receipts. No arithmetic changes."""

    def __init__(self, config, placement=None, journal=None, timeline_path=None):
        # gfx1151 platform defects (dtype-cast kernels, unaligned sub-4-byte slice writes, MIOpen bf16 conv)
        # must be fixed BEFORE any tensor op; install() self-tests bit-exact against CPU and fails closed.
        import q3o_gfx1151_castfix as castfix
        self.cast_fix_receipt = castfix.install(getattr(journal, "path", None) and (journal.path.parent / "GFX1151_CAST_FIX_RECEIPT.json"), journal)
        self.timeline = MemoryTimeline(timeline_path).start() if timeline_path else None
        super().__init__(config, placement=placement, journal=journal)
        self.host_hygiene = None
        if placement and placement.get("mode") in ("hybrid", "hybrid_disk"):
            self.host_hygiene = release_redundant_host_copies(self.model, placement, getattr(self.model.config, "_name_or_path", None) or config.model_path)
            if self.journal is not None:
                self.journal({"event": "host_memory_hygiene", **self.host_hygiene})
        self.device_map_receipt = verify_device_map(self.model, (placement or {}).get("mode", "auto"))
        self.engine_identity["device_map"] = {
            "tensor_device_totals_bytes": self.device_map_receipt["tensor_device_totals_bytes"],
            "n_moe_layers": self.device_map_receipt["n_moe_layers"],
            "n_moe_layers_all_experts_and_dense_on_gpu": self.device_map_receipt["n_moe_layers_all_experts_and_dense_on_gpu"],
            "n_moe_blocks_frozen_deterministic_forward": self.device_map_receipt["n_moe_blocks_frozen_deterministic_forward"],
            "routing_variant": ROUTING_VARIANT,
            "base_engine": FROZEN_VARIANT_ID,
            "frozen_module": frozen.__file__,
        }
        self.engine_identity["device_name"] = self.engine_identity.get("gpu")
        self.engine_identity["gcn_arch_name"] = _gcn_arch()
        if self.journal is not None:
            self._install_decode_progress_streamer()
        self.engine_identity["gfx1151_platform_fixes"] = {"installed": bool(self.cast_fix_receipt.get("installed")),
                                                          "self_test_all_ok": bool((self.cast_fix_receipt.get("self_test") or {}).get("all_ok")),
                                                          "miopen_conv_disabled": True, "patched": self.cast_fix_receipt.get("patched")}

    def stop_timeline(self):
        if self.timeline is not None:
            return self.timeline.stop()
        return None

    def _install_decode_progress_streamer(self):
        """Observation-only token-level decode progress through the official HF `streamer` hook (journal:
        tokens/rate, decoded head/tail every 64 tokens, stack dump + worker exit if decoding stalls).
        No effect on outputs."""
        model = self.llm.model
        orig_generate = model.generate
        journal = self.journal

        tok = getattr(getattr(self.llm, "processor", None), "tokenizer", None)

        class _ProgressStreamer:
            """Journal-only observer: token count/rate every `every` tokens, decoded head/tail every 64, and
            a stall watcher thread that dumps every thread's Python stack if no token arrives for 90 s."""
            def __init__(self, every=8):
                self.every, self.calls, self.t0 = every, 0, time.perf_counter()
                self.ids: list[int] = []
                self.last_ts = time.perf_counter()
                self._stall_logged = False
                self._watch = threading.Thread(target=self._watch_loop, name="q3o-decode-stall-watch", daemon=True)
                self._watch.start()
            def put(self, value):
                self.calls += 1
                self.last_ts = time.perf_counter()
                if self.calls > 1:
                    try:
                        self.ids.extend(int(t) for t in value[0].reshape(-1).tolist())
                    except Exception:  # noqa: BLE001
                        pass
                new = self.calls - 1  # first put is the prompt
                if new > 0 and new % self.every == 0:
                    el = time.perf_counter() - self.t0
                    ev = {"event": "decode_progress", "new_tokens": new, "elapsed_s": round(el, 2), "tok_per_s": round(new / el, 3)}
                    if new % 64 == 0 and tok is not None:
                        text = tok.decode(self.ids, skip_special_tokens=False)
                        ev["text_head"] = text[:160]; ev["text_tail"] = text[-160:]
                    journal(ev)
            def end(self):
                el = time.perf_counter() - self.t0
                text = tok.decode(self.ids, skip_special_tokens=False) if tok is not None else ""
                journal({"event": "decode_end", "new_tokens": self.calls - 1, "elapsed_s": round(el, 2),
                         "tok_per_s": round(max(self.calls - 1, 1) / el, 3), "text_len": len(text),
                         "text_head": text[:200], "text_tail": text[-200:], "first_ids": self.ids[:12], "last_ids": self.ids[-12:]})
            def _watch_loop(self):
                import faulthandler
                import os
                stall_s = float(os.environ.get("Q3O_DECODE_STALL_EXIT_S", "120"))
                armed_at = None
                while True:
                    time.sleep(10)
                    if self.calls <= 1:
                        continue  # prefill in progress: no token yet, nothing to judge
                    idle = time.perf_counter() - self.last_ts
                    if idle > stall_s:
                        if not self._stall_logged:
                            self._stall_logged = True; armed_at = time.perf_counter()
                            journal({"event": "decode_stall", "new_tokens": self.calls - 1, "idle_s": round(idle, 1),
                                     "action": "exit worker after grace so the supervisor restarts the attempt (completed receipts are cached by the frozen worker)"})
                            try:
                                with open(getattr(journal, "path", None) and (str(journal.path.parent) + "/decode_stall_stack.log") or "decode_stall_stack.log", "a") as fh:
                                    faulthandler.dump_traceback(file=fh, all_threads=True)
                            except Exception:  # noqa: BLE001
                                pass
                        elif time.perf_counter() - armed_at > 20:
                            journal({"event": "decode_stall_exit", "new_tokens": self.calls - 1, "idle_s": round(idle, 1)})
                            os._exit(70)  # lost GPU completion (WSL2/dxg): the only recovery is a fresh process

        def generate_with_progress(*args, **kwargs):
            # Observation only. Inputs stay exactly where the frozen engine puts them (CPU batch; accelerate
            # hooks move each tensor to its module's device). Moving the batch to the GPU up front was tried
            # and REVERTED: it made get_audio_features' feature_attention_mask.sum() run on the GPU, where
            # this platform's reductions are unreliable (measured: the sum returned 12124 for 12148 ->
            # split_with_sizes crash). On CPU that sum is correct.
            kwargs.setdefault("streamer", _ProgressStreamer())
            return orig_generate(*args, **kwargs)
        model.generate = generate_with_progress


def _gcn_arch():
    import torch
    try:
        return torch.cuda.get_device_properties(0).gcnArchName
    except Exception:  # noqa: BLE001
        return None


def install_judge_patch_v16q(placement: dict[str, Any] | None = None, journal=None, timeline_path=None) -> dict[str, Any]:
    """Same stitch as the frozen install_judge_patch, using the v16q core (timeline + device-map receipt).

    `wsb_q3o.PaperQ3OScorer.__init__` imports LocalVllmQwenJudge from eval_control.open_format_judge
    at call time and constructs it; replacing the module attribute swaps only the engine. The frozen
    `flash_attn==2.8.3` admission check and the frozen llm.generate capture wrapper keep running
    unmodified (the official flash_attn 2.8.3 package is installed and importable through its
    AMD Triton backend; this engine itself only uses torch SDPA).
    """
    import importlib

    ofj = importlib.import_module("eval_control.open_format_judge")
    original = ofj.LocalVllmQwenJudge

    class LocalVllmQwenJudgeROCm(RocmJudgeCoreV16q, original):
        """MRO: engine __init__/_generate_text from the v16q core (-> frozen RocmJudgeCore);
        judge_score/_build_audio_input/_build_text_input inherited verbatim from the frozen judge."""

    LocalVllmQwenJudgeROCm.__name__ = "LocalVllmQwenJudge"
    LocalVllmQwenJudgeROCm.__qualname__ = "LocalVllmQwenJudge"

    holder = {"instance": None}

    def factory(config, *a, **kw):
        holder["instance"] = LocalVllmQwenJudgeROCm(config, placement=placement, journal=journal, timeline_path=timeline_path)
        return holder["instance"]

    ofj.LocalVllmQwenJudge = factory
    return {
        "original_class": f"{original.__module__}.{original.__qualname__}",
        "patched_class": "q3o_rocm_engine_v16q.LocalVllmQwenJudgeROCm",
        "engine_variant": variant_for(placement),
        "get_instance": lambda: holder["instance"],
    }
