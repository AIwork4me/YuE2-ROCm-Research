#!/usr/bin/env python3
"""ROCm port of the WildSongBench Q3O judge engine (W7900 48 GB, gfx1100).

The frozen official scorer (`vendor/wsb_q3o.py::PaperQ3OScorer`) drives
Qwen3-Omni-30B-A3B-Instruct through `LocalVllmQwenJudge`
(vendor/eval_control/open_format_judge.py): vLLM 0.14.0 V0 + flash-attn 2.8.3
on CUDA, gpu_memory_utilization=0.86, max_model_len=32768, max_num_seqs=1,
greedy sampling, seed 1234. None of the frozen scoring math (frozen weight
lookup, score_judgement, traditional-key MIREX override, aggregation) lives
in the judge engine — it all stays in frozen official code.

On this rig vLLM 0.14.0 has no usable engine for gfx1100 (the installed wheel
is the CUDA build; its platform probe resolves to UnspecifiedPlatform — see
reports/w7900_q3o_48g/01_COMPATIBILITY_RCA.md), and the 30B thinker
(~62.4 GB bf16, of which ~57.9 GB are MoE expert weights) cannot fit into
47.98 GiB of VRAM anyway. This module provides a drop-in judge that

  * subclasses the official `LocalVllmQwenJudge` and inherits `judge_score`,
    `_build_audio_input` and `_build_text_input` verbatim (chat template,
    qwen_omni_utils audio loading, timing/receipt format) — only the model
    engine underneath is swapped;
  * reproduces vLLM 0.14.0's audio preprocessing for this model
    (pad_to_hop_length + WhisperFeatureExtractor; the resulting
    feature_attention_mask yields exactly vLLM's audio_feature_lengths);
  * runs the thinker-only generation path (talker/code2wav disabled via the
    official `enable_audio_output=False` config flag; vLLM 0.14.0's
    registry maps Qwen3OmniMoeForConditionalGeneration to the thinker-only
    implementation, so the official judge never runs the talker) with greedy
    decoding (temperature 0 == argmax), max_tokens=1024, eos 151645;
  * fits in 48 GB with a receipted accelerate device_map. Two placement
    variants are supported and cross-verified to give identical outputs:
      - `layered`: whole decoder layers offloaded to CPU (accelerate
        dispatch + hooks; the official-mechanism baseline);
      - `hybrid`: every layer's attention/gate/norm on GPU; the MoE experts
        of the tail layers stay in pinned CPU memory and are streamed per
        forward pass as one pinned buffer per expert. Weight arithmetic is
        identical to resident execution (same MLP module code, same op
        order, bf16 copies are exact).

Nothing in this file changes scores, parsing, selection or aggregation.
"""
from __future__ import annotations

import gc
import json
import os
import time
import types
from pathlib import Path
from typing import Any

VARIANT_ID = "ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1"


def variant_for(placement) -> str:
    mode = (placement or {}).get("mode")
    if mode == "hybrid_disk":
        return VARIANT_ID + "+HYBRID_DISK"
    if mode == "hybrid":
        return VARIANT_ID + "+HYBRID"
    return VARIANT_ID + "+LAYERED"


# --------------------------------------------------------------------------- #
# vLLM-0.14.0 audio-preprocessing parity (pure functions; unit-tested)
# --------------------------------------------------------------------------- #
def pad_to_hop_length(audio: "Any", hop_length: int) -> "Any":
    """vLLM `Qwen3OmniMoeThinkerMultiModalProcessor._call_hf_processor` padding."""
    length = audio.shape[-1]
    if length % hop_length != 0:
        import numpy as np

        pad_length = hop_length - (length % hop_length)
        audio = np.pad(audio, (0, pad_length), mode="constant", constant_values=0)
    return audio


def vllm_audio_num_frames(audio_length: int, hop_length: int) -> int:
    """vLLM's `num_frame` (feature_attention_mask length) rule, verbatim."""
    return audio_length // hop_length if audio_length % hop_length == 0 else audio_length // hop_length - 1


# --------------------------------------------------------------------------- #
# placement planning (pure math over the pinned config; unit-tested)
# --------------------------------------------------------------------------- #
def layer_expert_bytes(cfg: dict[str, Any]) -> int:
    return cfg["num_experts"] * 3 * cfg["hidden_size"] * cfg["moe_intermediate_size"] * 2


def layer_dense_bytes(cfg: dict[str, Any]) -> int:
    """attention (q/k/v/o) + qk norms + router gate for one decoder layer."""
    attn = (
        cfg["hidden_size"] * cfg["num_attention_heads"] * cfg["head_dim"]
        + 2 * cfg["hidden_size"] * cfg["num_key_value_heads"] * cfg["head_dim"]
        + cfg["num_attention_heads"] * cfg["head_dim"] * cfg["hidden_size"]
    )
    qk_norm = 2 * cfg["head_dim"]
    gate = cfg["hidden_size"] * cfg["num_experts"]
    return (attn + qk_norm + gate) * 2


def plan_placement(
    cfg: dict[str, Any],
    free_vram_bytes: int,
    mode: str,
    reserve_bytes: int = 4 * 1024**3,
    n_layers: int | None = None,
) -> dict[str, Any]:
    """Choose GPU-resident layers analytically, with a full receipt."""
    n = n_layers or cfg["num_hidden_layers"]
    expert_b = layer_expert_bytes(cfg)
    dense_b = layer_dense_bytes(cfg)
    vocab_b = 2 * cfg["vocab_size"] * cfg["hidden_size"] * 2  # embed + lm_head
    audio_b = cfg.get("audio_tower_bytes", 1_300_000_000)
    budget = free_vram_bytes - reserve_bytes - vocab_b - n * dense_b - audio_b
    resident = max(0, min(n, budget // expert_b))
    streamed = set(range(resident, n))
    if mode == "layered":
        device_map = {
            "thinker.audio_tower": 0,
            "thinker.visual": "cpu",
            "thinker.model.embed_tokens": 0,
            **{f"thinker.model.layers.{i}": (0 if i < resident else "cpu") for i in range(n)},
            "thinker.model.rotary_emb": 0,
            "thinker.model.norm": 0,
            "thinker.lm_head": 0,
        }
        return {
            "mode": "layered",
            "device_map": device_map,
            "resident_layers": resident,
            "cpu_layers": sorted(set(range(n)) - set(range(resident))),
            "receipt": {
                "free_vram_bytes": free_vram_bytes,
                "reserve_bytes": reserve_bytes,
                "vocab_lm_head_bytes": vocab_b,
                "audio_tower_bytes": audio_b,
                "per_layer_dense_bytes": dense_b,
                "per_layer_expert_bytes": expert_b,
                "budget_for_experts_bytes": budget,
                "expert_bytes_resident": resident * expert_b,
                "cpu_expert_bytes": len(streamed) * expert_b,
            },
        }
    if mode == "hybrid":
        # The LOAD map is the layered one (whole layers): transformers 4.57.6
        # leaves expert tensors on meta when a sub-layer device_map entry
        # points at cpu (RCA-H1). After loading, `_install_hybrid` moves the
        # dense parts of the tail layers back to GPU and streams only their
        # experts from pinned host memory.
        device_map = {
            "thinker.audio_tower": 0,
            "thinker.visual": "cpu",
            "thinker.model.embed_tokens": 0,
            **{f"thinker.model.layers.{i}": (0 if i < resident else "cpu") for i in range(n)},
            "thinker.model.rotary_emb": 0,
            "thinker.model.norm": 0,
            "thinker.lm_head": 0,
        }
        return {
            "mode": "hybrid",
            "device_map": device_map,
            "load_layout": "layered",
            "effective_layout": {
                "gpu": ["audio_tower", "embed_tokens", "lm_head", "norm", "all dense parts of all layers",
                        f"experts of layers 0..{resident - 1}"],
                "cpu_pinned": [f"experts of layers {resident}..{n - 1} (streamed per forward)"],
                "cpu_offloaded_unused": ["visual"],
            },
            "resident_layers": resident,
            "streamed_layers": sorted(streamed),
            "receipt": {
                "free_vram_bytes": free_vram_bytes,
                "reserve_bytes": reserve_bytes,
                "vocab_lm_head_bytes": vocab_b,
                "audio_tower_bytes": audio_b,
                "per_layer_dense_bytes": dense_b,
                "per_layer_expert_bytes": expert_b,
                "budget_for_experts_bytes": budget,
                "expert_bytes_resident": resident * expert_b,
                "cpu_pinned_expert_bytes": len(streamed) * expert_b,
            },
        }
    raise ValueError(f"unknown placement mode: {mode}")


# --------------------------------------------------------------------------- #
# vLLM-shaped shim objects (so frozen capture code runs unmodified)
# --------------------------------------------------------------------------- #
class ShimSamplingParams:
    """Duck-typed vllm.SamplingParams: the official _generate_text builds this."""

    def __init__(self, temperature: float = 0.0, top_p: float = 1.0, top_k: int = -1, max_tokens: int = 1024):
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens


class CompletionOutput:
    __slots__ = ("text", "token_ids", "finish_reason")

    def __init__(self, text: str, token_ids: list[int], finish_reason: str):
        self.text = text
        self.token_ids = token_ids
        self.finish_reason = finish_reason


class RequestOutput:
    __slots__ = ("outputs",)

    def __init__(self, outputs: list[CompletionOutput]):
        self.outputs = outputs


# --------------------------------------------------------------------------- #
# hybrid expert streaming
# --------------------------------------------------------------------------- #
def _pinned_expert_buffer(expert) -> Any:
    import torch

    gate = expert.gate_proj.weight.data
    up = expert.up_proj.weight.data
    down = expert.down_proj.weight.data
    assert gate.is_contiguous() and up.is_contiguous() and down.is_contiguous()
    buf = torch.empty(gate.numel() + up.numel() + down.numel(), dtype=gate.dtype, pin_memory=True)
    buf[: gate.numel()].copy_(gate.reshape(-1))
    buf[gate.numel() : gate.numel() + up.numel()].copy_(up.reshape(-1))
    buf[gate.numel() + up.numel() :].copy_(down.reshape(-1))
    return buf


class StreamedMoe:
    """CPU-pinned experts + one GPU staging MLP per offloaded layer."""

    def __init__(self, block, cfg, stage_module, pinned=None):
        self.gate = block.gate
        self.num_experts = block.num_experts
        self.top_k = block.top_k
        self.norm_topk_prob = block.norm_topk_prob
        self.hidden = cfg["hidden_size"]
        self.inter = cfg["moe_intermediate_size"]
        self.pinned = pinned if pinned is not None else [_pinned_expert_buffer(e) for e in block.experts]
        self.stage = stage_module
        import torch

        self.stage_buf = torch.empty(self.pinned[0].numel(), dtype=torch.bfloat16, device="cuda")
        self.stats = {"forward_calls": 0, "expert_copies": 0, "bytes_streamed": 0}

    def load_expert(self, idx: int) -> None:
        self.stage_buf.copy_(self.pinned[idx], non_blocking=False)
        self.stats["expert_copies"] += 1
        self.stats["bytes_streamed"] += self.pinned[idx].numel() * self.pinned[idx].element_size()
        n = self.inter * self.hidden
        self.stage.gate_proj.weight.data = self.stage_buf[:n].view(self.inter, self.hidden)
        self.stage.up_proj.weight.data = self.stage_buf[n : 2 * n].view(self.inter, self.hidden)
        self.stage.down_proj.weight.data = self.stage_buf[2 * n :].view(self.hidden, self.inter)


def deterministic_topk(weights, k: int):
    """Top-k with a canonical tie rule: equal weights are ordered by lowest
    expert index first (stable descending sort).

    Why: on ROCm (gfx1100) `torch.topk` is not run-to-run stable for tied
    values. The judge's router produces EXACT ties at the 8/9 boundary for
    roughly a third of tokens (bf16 router logits -> identical softmax
    weights), so `torch.topk` selects different expert SETS for the same
    input on repeated runs (RCA-D1, measured: 523/1685 tokens tied in one
    layer; decode diverged at token 24 of 32). vLLM's CUDA `topk_softmax`
    resolves ties by lowest index; the stable sort gives the same rule and
    identical top-k values.
    """
    import torch

    values, indices = torch.sort(weights, dim=-1, descending=True, stable=True)
    return values[..., :k], indices[..., :k]


def make_moe_forward(block, expert_fn, stats: dict | None = None):
    """Reference `Qwen3OmniMoeThinkerTextSparseMoeBlock.forward` (same ops,
    same order), with (a) deterministic_topk and (b) a pluggable expert
    callable so streamed layers can stage weights from pinned host memory."""
    import torch
    import torch.nn.functional as F

    def forward(self, hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat = hidden_states.view(-1, hidden_dim)
        router_logits = block.gate(flat)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = deterministic_topk(routing_weights, block.top_k)
        if block.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(flat.dtype)
        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim), dtype=flat.dtype, device=flat.device
        )
        expert_mask = F.one_hot(selected_experts, num_classes=block.num_experts).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = int(expert_idx)
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
            current_state = flat[top_x].reshape(-1, hidden_dim)
            current_hidden_states = expert_fn(expert_idx, current_state) * routing_weights[top_x, idx, None]
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(flat.dtype))
        if stats is not None:
            stats["forward_calls"] += 1
        return final_hidden_states.view(batch_size, sequence_length, hidden_dim), router_logits

    return forward


def install_deterministic_routing(model, streamed: dict[int, "StreamedMoe"] | None = None) -> int:
    """Replace every MoE block forward with the deterministic-routing variant.

    Resident layers call their own expert modules (weights untouched);
    streamed layers call the staging MLP after copying the expert's bf16
    weights from its pinned buffer. Returns the number of blocks patched.
    """
    import types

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

            block.forward = types.MethodType(make_moe_forward(block, expert_fn, state.stats), block)
        else:
            def expert_fn(idx, x, block=block):
                return block.experts[idx](x)

            block.forward = types.MethodType(make_moe_forward(block, expert_fn), block)
        n += 1
    return n


# --------------------------------------------------------------------------- #
# v1.5 disk-backed expert streaming (no pinned host copy; mmap/page-cache)
# --------------------------------------------------------------------------- #
class DiskExpertStore:
    """mmap-backed reader for the streamed expert weights (v1.5, 24 GB host).

    The 35 streamed layers (39.38 GiB of bf16 expert weights) are NOT copied to
    host RAM.  Each expert's three tensors are read straight from the existing
    safetensors shards through a shared read-only mmap view; the kernel page
    cache is the only cache.  Nothing is pinned, so the 23.47 GiB host and the
    64 MiB memlock are not constraints."""

    def __init__(self, model_dir, layer_indices, num_experts):
        import json as _json
        import struct as _struct

        self.model_dir = Path(model_dir)
        self.layer_indices = list(layer_indices)
        self.num_experts = int(num_experts)
        index = _json.loads((self.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._index = index
        self._mmaps = {}
        self._fds = {}
        self._headers = {}
        self.experts = {}
        for i in self.layer_indices:
            entries = []
            for e in range(self.num_experts):
                pieces = []
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    name = f"thinker.model.layers.{i}.mlp.experts.{e}.{proj}.weight"
                    shard = index[name]
                    if shard not in self._headers:
                        path = self.model_dir / shard
                        with open(path, "rb") as fh:
                            n = _struct.unpack("<Q", fh.read(8))[0]
                            hdr = _json.loads(fh.read(n))
                        self._headers[shard] = (int(n) + 8, hdr)
                    base, hdr = self._headers[shard]
                    off0, off1 = hdr[name]["data_offsets"]
                    pieces.append((shard, base + int(off0), (int(off1) - int(off0)) // 2))
                entries.append(pieces)
            self.experts[i] = entries
        self.stats = {"mmap_files": 0, "expert_loads": 0, "bytes_read": 0}

    def _mmap_for(self, shard):
        import mmap as _mmap
        import os as _os

        if shard not in self._mmaps:
            path = str(self.model_dir / shard)
            fd = _os.open(path, _os.O_RDONLY)
            mm = _mmap.mmap(fd, 0, prot=_mmap.PROT_READ, flags=_mmap.MAP_SHARED)
            self._mmaps[shard] = mm
            self._fds[shard] = fd
            self.stats["mmap_files"] += 1
        return self._mmaps[shard]

    def load_into(self, i, e, dst):
        """Copy expert (layer i, expert e) into the flat 1-D bf16 dst tensor."""
        import torch

        off = 0
        for shard, abs_off, numel in self.experts[i][e]:
            mm = self._mmap_for(shard)
            v = torch.frombuffer(mm, dtype=torch.bfloat16, count=numel, offset=abs_off)
            dst[off : off + numel].copy_(v)
            off += numel
            self.stats["bytes_read"] += numel * 2
        self.stats["expert_loads"] += 1
        return off


class DiskStreamedMoe:
    """Streamed MoE using the disk-backed expert store (same arithmetic as H)."""

    def __init__(self, block, cfg, stage_module, store, layer_idx):
        self.gate = block.gate
        self.num_experts = block.num_experts
        self.top_k = block.top_k
        self.norm_topk_prob = block.norm_topk_prob
        self.hidden = cfg["hidden_size"]
        self.inter = cfg["moe_intermediate_size"]
        self.store = store
        self.layer_idx = layer_idx
        self.stage = stage_module
        import torch

        self.stage_buf = torch.empty(3 * self.inter * self.hidden, dtype=torch.bfloat16, device="cuda")
        self.stats = {"forward_calls": 0, "expert_copies": 0, "bytes_streamed": 0}

    def load_expert(self, idx):
        self.store.load_into(self.layer_idx, idx, self.stage_buf)
        self.stats["expert_copies"] += 1
        self.stats["bytes_streamed"] += self.stage_buf.numel() * self.stage_buf.element_size()
        n = self.inter * self.hidden
        self.stage.gate_proj.weight.data = self.stage_buf[:n].view(self.inter, self.hidden)
        self.stage.up_proj.weight.data = self.stage_buf[n : 2 * n].view(self.inter, self.hidden)
        self.stage.down_proj.weight.data = self.stage_buf[2 * n :].view(self.hidden, self.inter)


# --------------------------------------------------------------------------- #
# the engine
# --------------------------------------------------------------------------- #

class HfGenerateEngine:
    """`.llm` shim with the generate() contract the frozen scorer patches."""

    def __init__(self, model, processor, journal=None):
        self.model = model
        self.processor = processor
        self.journal = journal
        self.hop_length = processor.feature_extractor.hop_length
        self.sampling_rate = int(getattr(processor.feature_extractor, "sampling_rate", 16000))
        self.eos_id = 151645
        self.last_metrics: dict[str, Any] = {}

    def generate(self, inputs, sampling_params=None):
        import torch

        max_new = int(getattr(sampling_params, "max_tokens", 1024) or 1024)
        results = []
        for inp in inputs:
            t0 = time.perf_counter()
            audios = (inp.get("multi_modal_data") or {}).get("audio")
            proc_kwargs = dict(text=[inp["prompt"]], return_tensors="pt", truncation=False)
            packed = []
            input_samples = 0
            if audios:
                # vLLM-parity audio preprocessing (see module docstring):
                # pad to a hop multiple, truncation=False so full songs are
                # kept (default WhisperFE truncation would cut at 30 s).
                import numpy as np

                for a in audios:
                    arr = np.asarray(a[0] if isinstance(a, (tuple, list)) else a, dtype=np.float32)
                    input_samples += int(arr.size)
                    packed.append(pad_to_hop_length(arr, self.hop_length))
                proc_kwargs["audio"] = packed
            batch = self.processor(**proc_kwargs)
            n_prompt = int(batch["input_ids"].shape[-1])
            n_frames = (
                int(batch["feature_attention_mask"].sum().item()) if "feature_attention_mask" in batch else 0
            )
            model_inputs = {k: batch[k] for k in batch.keys()}
            if "input_features" in model_inputs:
                # vLLM parity: input_features.to(audio_tower.dtype) before the tower
                model_inputs["input_features"] = model_inputs["input_features"].to(self.model.dtype)
            gen_kwargs = dict(
                thinker_max_new_tokens=max_new,
                thinker_eos_token_id=self.eos_id,
                use_audio_in_video=False,
                do_sample=False,
                repetition_penalty=None,
                temperature=None,
                top_p=None,
                top_k=None,
            )
            with torch.inference_mode():
                out = self.model.generate(**model_inputs, **gen_kwargs)
            peak_bytes = int(torch.cuda.max_memory_allocated())
            # Memory hygiene between songs (no numerical effect): HF's default
            # dynamic cache keeps the finished song's KV tensors alive on the
            # model; with VRAM fully committed to weights that residual is
            # enough to OOM the next song's audio-tower conv workspace
            # (RCA-O1 in reports/w7900_q3o_48g/01_COMPATIBILITY_RCA.md).
            del model_inputs, batch
            thinker = getattr(self.model, "thinker", self.model)
            if getattr(thinker, "_cache", None) is not None:
                thinker._cache = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            sequences = out[0] if isinstance(out, tuple) else out
            if hasattr(sequences, "sequences"):
                sequences = sequences.sequences
            new_tokens = sequences[0, n_prompt:].tolist()
            if new_tokens and new_tokens[-1] == self.eos_id:
                finish_reason = "stop"
            elif len(new_tokens) >= max_new:
                finish_reason = "length"
            else:
                finish_reason = "stop"
            text = self.processor.tokenizer.decode(
                new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            elapsed = time.perf_counter() - t0
            self.last_metrics = {
                "prompt_tokens": n_prompt,
                "audio_frames": n_frames,
                "feature_frames": n_frames,
                "input_samples": input_samples,
                "sampling_rate": self.sampling_rate,
                "input_audio_seconds": round(input_samples / max(self.sampling_rate, 1), 3),
                "full_audio_no_truncation": True,
                "truncated": False,
                "generated_tokens": len(new_tokens),
                "finish_reason": finish_reason,
                "seconds": round(elapsed, 3),
                "tok_per_s": round(len(new_tokens) / max(elapsed, 1e-9), 2),
                "vram_peak_alloc_bytes": peak_bytes,
                "vram_peak_alloc_gib": round(peak_bytes / 2**30, 2),
            }
            if self.journal is not None:
                self.journal({"event": "engine_generate", **self.last_metrics})
            results.append(RequestOutput([CompletionOutput(text, new_tokens, finish_reason)]))
        return results


class RocmJudgeCore:
    """Engine half of the judge; paired with the official LocalVllmQwenJudge
    API surface via install_judge_patch (class stitched there)."""

    def __init__(self, config, placement=None, journal=None):
        import torch

        self.config = config
        self.journal = journal
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        from qwen_omni_utils import process_mm_info
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        self._process_mm_info = process_mm_info
        self._SamplingParams = ShimSamplingParams
        print(f"[q3o-rocm] loading processor: {config.model_path}", flush=True)
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(config.model_path)
        t0 = time.perf_counter()
        print(f"[q3o-rocm] loading model bf16/sdpa, placement={placement['mode'] if placement else 'auto'}", flush=True)
        self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            config.model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            enable_audio_output=False,
            device_map=(placement or {}).get("device_map") or "auto",
        )
        self.model.eval()
        self.load_seconds = time.perf_counter() - t0
        self.placement = placement
        self.streamed: dict[int, StreamedMoe] = {}
        self.expert_store = None
        if placement and placement.get("mode") == "hybrid":
            self._install_hybrid(placement)
        elif placement and placement.get("mode") == "hybrid_disk":
            self._install_hybrid_disk(placement)
        self.routing_variant = "STABLE_SORT_TOPK_LOWEST_INDEX_TIES"
        self.n_moe_blocks_patched = install_deterministic_routing(self.model, self.streamed)
        free, total = torch.cuda.mem_get_info()
        n_params = sum(p.numel() for p in self.model.parameters())
        self.engine_identity = {
            "variant": variant_for(placement),
            "model_path": str(config.model_path),
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "enable_audio_output": False,
            "routing_variant": self.routing_variant,
            "moe_blocks_patched": self.n_moe_blocks_patched,
            "thinker_param_count": int(n_params),
            "hf_device_map": {k: str(v) for k, v in dict(getattr(self.model, "hf_device_map", {}) or {}).items()},
            "placement_receipt": placement.get("receipt") if placement else None,
            "load_seconds": round(self.load_seconds, 1),
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "gpu": torch.cuda.get_device_name(0),
            "vram_free_after_load_bytes": int(free),
            "vram_total_bytes": int(total),
        }
        if placement and placement.get("mode") in ("hybrid", "hybrid_disk"):
            self.engine_identity["hybrid_streamed_layers"] = placement["streamed_layers"]
            self.engine_identity["streamed_layer_count"] = len(placement["streamed_layers"])
        print(f"[q3o-rocm] model ready in {self.load_seconds:.0f}s params={n_params/1e9:.2f}B free={free/2**30:.1f}GiB", flush=True)
        self.llm = HfGenerateEngine(self.model, self.processor, journal)

    def _install_hybrid(self, placement):
        """Build the hybrid layout on top of the layered load.

        transformers + accelerate leave cpu-mapped weights on the meta device
        and materialise them lazily inside the module's forward hook
        ("Some parameters are on the meta device because they were offloaded
        to the cpu"; RCA-H1). Reading them at load time therefore goes to the
        checkpoint shards directly: every streamed layer's experts are copied
        into one contiguous pinned bf16 buffer per expert and its dense parts
        (attention/qk-norm/layernorms/router) onto the GPU; the layer's
        accelerate hooks are then removed so the layer runs end-to-end on GPU
        with only expert weights streamed from host memory.
        """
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

        def get(name: str):
            shard = index[name]
            if shard not in handles:
                handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
            return handles[shard].get_tensor(name)

        loaded_tensors = 0
        # RoPE cos/sin are produced here for every layer; the removed hooks
        # no longer move them per layer, so compute them on the GPU outright
        self.model.thinker.model.rotary_emb.to("cuda")
        for i in placement["streamed_layers"]:
            layer = layers[i]
            block = layer.mlp
            prefix = f"thinker.model.layers.{i}"
            stage = Qwen3OmniMoeThinkerTextMLP(
                self.model.config.thinker_config.text_config, intermediate_size=cfg["moe_intermediate_size"]
            ).to("cuda", dtype=torch.bfloat16)
            for p in stage.parameters():
                p.requires_grad_(False)
            # experts -> pinned host buffers (read from the verified shards)
            pinned = []
            for e in range(block.num_experts):
                parts = [
                    get(f"{prefix}.mlp.experts.{e}.{n}.weight") for n in ("gate_proj", "up_proj", "down_proj")
                ]
                buf = torch.empty(sum(t.numel() for t in parts), dtype=torch.bfloat16, pin_memory=True)
                off = 0
                for t in parts:
                    buf[off : off + t.numel()].copy_(t.reshape(-1))
                    off += t.numel()
                pinned.append(buf)
                loaded_tensors += 3
            # dense parts -> GPU
            remove_hook_from_module(layer, recurse=True)
            for name, module in layer.named_modules():
                if name.startswith("mlp.experts"):
                    continue
                for pname, param in list(module.named_parameters(recurse=False)):
                    full = f"{prefix}.{name}.{pname}" if name else f"{prefix}.{pname}"
                    param.data = get(full).to("cuda", dtype=torch.bfloat16)
                    loaded_tensors += 1
            state = StreamedMoe(block, cfg, stage, pinned=pinned)
            self.streamed[i] = state
        torch.cuda.synchronize()
        print(
            f"[q3o-rocm] hybrid streaming installed on layers {placement['streamed_layers']} "
            f"({loaded_tensors} tensors read from shards)",
            flush=True,
        )

    def _install_hybrid_disk(self, placement):
        """v1.5 disk-backed hybrid on top of the layered load.

        Same contract as `_install_hybrid` (all dense parts of all 48 layers on
        GPU; experts of layers 0..K-1 resident) but the 35 streamed layers'
        experts are mmap-read from the existing safetensors shards on demand.
        No 39.38 GiB pinned host allocation is made."""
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

        def get(name: str):
            shard = index[name]
            if shard not in handles:
                handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
            return handles[shard].get_tensor(name)

        self.model.thinker.model.rotary_emb.to("cuda")
        store = DiskExpertStore(model_dir, placement["streamed_layers"], cfg["num_experts"])
        self.expert_store = store
        loaded_tensors = 0
        for i in placement["streamed_layers"]:
            layer = layers[i]
            block = layer.mlp
            prefix = f"thinker.model.layers.{i}"
            stage = Qwen3OmniMoeThinkerTextMLP(
                self.model.config.thinker_config.text_config, intermediate_size=cfg["moe_intermediate_size"]
            ).to("cuda", dtype=torch.bfloat16)
            for p in stage.parameters():
                p.requires_grad_(False)
            remove_hook_from_module(layer, recurse=True)
            for name, module in layer.named_modules():
                if name.startswith("mlp.experts"):
                    continue
                for pname, param in list(module.named_parameters(recurse=False)):
                    full = f"{prefix}.{name}.{pname}" if name else f"{prefix}.{pname}"
                    param.data = get(full).to("cuda", dtype=torch.bfloat16)
                    loaded_tensors += 1
            self.streamed[i] = DiskStreamedMoe(block, cfg, stage, store, i)
        torch.cuda.synchronize()
        print(
            f"[q3o-rocm] hybrid disk streaming installed on layers {placement['streamed_layers']} "
            f"({loaded_tensors} dense tensors read from shards, mmap store ready)",
            flush=True,
        )

    def _generate_text(self, inp: dict[str, Any]) -> str:
        outputs = self.llm.generate(
            [inp],
            sampling_params=self._SamplingParams(
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                max_tokens=self.config.max_tokens,
            ),
        )
        if not outputs or not getattr(outputs[0], "outputs", None):
            raise ValueError("local ROCm judge returned no outputs")
        return str(outputs[0].outputs[0].text)


def install_judge_patch(placement: dict[str, Any] | None = None, journal=None) -> dict[str, Any]:
    """Point the frozen PaperQ3OScorer at this ROCm judge engine.

    `wsb_q3o.PaperQ3OScorer.__init__` imports LocalVllmQwenJudge from
    eval_control.open_format_judge *at call time* and constructs it as
    `LocalVllmQwenJudge(LocalVllmConfig(...))`; replacing the module attribute
    swaps only the engine. The frozen `flash_attn==2.8.3` admission check and
    the frozen llm.generate capture wrapper keep running unmodified.
    """
    import importlib

    ofj = importlib.import_module("eval_control.open_format_judge")
    original = ofj.LocalVllmQwenJudge

    class LocalVllmQwenJudgeROCm(RocmJudgeCore, original):
        """MRO: engine __init__/_generate_text from RocmJudgeCore;
        judge_score/_build_audio_input/_build_text_input inherited verbatim
        from the frozen LocalVllmQwenJudge."""

    LocalVllmQwenJudgeROCm.__name__ = "LocalVllmQwenJudge"
    LocalVllmQwenJudgeROCm.__qualname__ = "LocalVllmQwenJudge"

    holder = {"instance": None}

    def factory(config, *a, **kw):
        holder["instance"] = LocalVllmQwenJudgeROCm(config, placement=placement, journal=journal)
        return holder["instance"]

    ofj.LocalVllmQwenJudge = factory
    return {
        "original_class": f"{original.__module__}.{original.__qualname__}",
        "patched_class": "scripts.q3o_rocm_engine.LocalVllmQwenJudgeROCm",
        "engine_variant": variant_for(placement),
        "get_instance": lambda: holder["instance"],
    }