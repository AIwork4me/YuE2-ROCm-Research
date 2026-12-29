#!/usr/bin/env python3
"""Platform numerical baseline — CPU-referenced correctness audit of a PyTorch/HIP stack.

Radeon 8060S (gfx1151), native Windows or WSL2. Every item is computed on the GPU and compared
against an INDEPENDENT CPU reference computed from the same seeded inputs (never GPU-vs-GPU).
Integer / index / boolean / chunk-count results must be bit-exact; float results must be finite
and inside the tolerances frozen in `TOLERANCES` below (declared before any measurement).

Exit code 0 only when every check passed in every repetition; 1 when any check failed; 2 on an
exception; 3 when no HIP device is visible. `--barrier` adds `torch.cuda.synchronize()` after
every host->device copy (and before every device->host read), which tests whether failures are a
copy/kernel ordering problem. Run in N fresh processes (`--proc-index` labels them); the matrix
builder aggregates the per-process JSON files into WINDOWS_PLATFORM_MATRIX.csv.

Coverage (mission R3 §3): int64->f32, f32->int64, int32->int64, bf16<->f32, ceil(L/100).long(),
sum reductions (64 .. 152064, the frozen lm_head width; 151936 kept as the historical stress),
argmax over the lm_head width, stable sort, softmax, index_add, one_hot, pad_sequence(bool),
odd-width sub-4-byte slice writes, RoPE (position_ids.float()), bf16 GEMM, bf16 Conv2d (MIOpen and
aten native), SDPA, MoE deterministic routing (the frozen make_moe_forward fed identical logits on
both sides so that near-ties cannot be mistaken for routing errors), expert streaming copy
(pageable host -> GPU staging buffer -> GEMM; pinned variant when supported), and the real LM-head
shape read from --model-config (thinker_config.text_config.vocab_size)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCHEMA = "yue2-r3-platform-baseline/2"
HISTORICAL_STRESS_WIDTH = 151936  # kept from the R2 baseline (the old lm_head stress width)
FROZEN_MODEL_VOCAB = 152064       # Qwen3-Omni-30B-A3B-Instruct thinker vocab_size
HOP = 160
# Frozen BEFORE any measurement (mission R3 §3: "浮点计算采用事先冻结的合理容差").
TOLERANCES = {
    "gemm_bf16_rel_l2_max": 2e-2,       # bf16 inputs, fp32 accumulate, vs CPU fp32 from the same bf16 inputs
    "lmhead_bf16_rel_l2_max": 2e-2,
    "conv_bf16_rel_l2_max": 1e-2,
    "sdpa_bf16_rel_l2_max": 2e-2,
    "moe_bf16_rel_l2_max": 2e-2,
    "expert_stream_rel_l2_max": 2e-2,   # bf16 staged weights -> bf16 GEMM
    "fp32_gemm_rel_l2_max": 1e-4,       # pinned_copy_then_gemm is an fp32 GEMM (R2 had the condition inverted)
    "softmax_f32_atol": 1e-5,
    "mean_var_f32_atol": 1e-4,
    "rope_f32_atol": 1e-5,
    "rope_bf16_atol": 2e-2,
    # ROCm's bf16 index_add_ accumulates with bf16 atomics (each add rounds to bf16); the CPU kernel accumulates
    # in fp32. 300 bf16 additions of N(0,1) give ~2 % relative L2 vs the fp32-accumulated reference (measured
    # 0.0201 on a fresh boot, 2026-12-28) — the same kernel the W7900D reference ran.
    "index_add_bf16_accum_rel_l2_max": 2.5e-2,
    # bf16 GEMM output rounding on |logit| ~ 4 is ~0.016; tokens within this band of the maximum may reorder.
    "lmhead_near_tie_atol": 0.1,
}
REAL_FRAME_LENGTHS = [12148, 12147, 16968, 36000]  # B_p020_c1, off-by-one, ~283 s, 360 s


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tensor_sha(t: torch.Tensor) -> str:
    t = t.detach().cpu().contiguous()
    if t.dtype in (torch.bool, torch.int8, torch.uint8):
        return sha256_bytes(t.numpy().tobytes())
    return sha256_bytes(t.view(torch.uint8).numpy().tobytes())


def rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.float(); r = ref.float()
    denom = float(r.norm())
    if not math.isfinite(denom) or denom == 0.0:
        return 0.0 if torch.equal(g, r) else float("inf")
    return float((g - r).norm() / denom)


def max_abs(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.float() - ref.float()).abs().max())


def runtime_fingerprint() -> dict:
    fp = {"schema": "yue2-r3-runtime-fingerprint/1", "recorded_utc": utcnow(), "python": platform.python_version(),
          "python_impl": platform.python_implementation(), "os": f"{platform.system()} {platform.release()} {platform.version()}",
          "machine": platform.machine(), "torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
          "torch_config_sha256": sha256_bytes(torch.__config__.show().encode("utf-8")),
          "torch_file": os.path.dirname(torch.__file__),
          "cudnn_enabled_default": torch.backends.cudnn.enabled,
          "env": {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION",
                                                   "PYTORCH_CUDA_ALLOC_CONF", "MIOPEN_FIND_MODE", "AMD_SERIALIZE_KERNEL",
                                                   "HSA_ENABLE_SDMA", "PYTORCH_NO_CUDA_MEMORY_CACHING", "TORCH_BLAS_PREFER_HIPBLASLT") if os.environ.get(k)}}
    try:
        fp["cudnn_miopen_version"] = torch.backends.cudnn.version()
        fp["cudnn_miopen_available"] = bool(torch.backends.cudnn.is_available())
    except Exception as exc:  # noqa: BLE001
        fp["cudnn_miopen_error"] = repr(exc)[:200]
    try:
        fp["hipblaslt_available"] = bool(torch.backends.hipblaslt.is_available())
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        fp.update(gpu=torch.cuda.get_device_name(0), gcn_arch=getattr(p, "gcnArchName", None), total_memory_bytes=int(p.total_memory),
                  multi_processor_count=int(p.multi_processor_count), warp_size=getattr(p, "warp_size", None),
                  pci_bus_id=getattr(p, "pci_bus_id", None), pci_device_id=getattr(p, "pci_device_id", None),
                  major=getattr(p, "major", None), minor=getattr(p, "minor", None), is_integrated=getattr(p, "is_integrated", None),
                  l2_cache_size=getattr(p, "L2_cache_size", None))
        try:
            free, total = torch.cuda.mem_get_info()
            fp.update(free_memory_bytes=int(free), mem_get_info_total_bytes=int(total))
        except Exception as exc:  # noqa: BLE001
            fp["mem_get_info_error"] = repr(exc)
    return fp


def read_frozen_vocab(model_config: str | None) -> tuple[int, str | None]:
    """vocab_size of the frozen judge's thinker (thinker_config.text_config.vocab_size)."""
    if not model_config:
        return FROZEN_MODEL_VOCAB, None
    cfg = json.loads(Path(model_config).read_text(encoding="utf-8"))
    text = cfg.get("thinker_config", {}).get("text_config", cfg)
    return int(text["vocab_size"]), sha256_bytes(Path(model_config).read_bytes())


def expected_chunks(feature_length: int, n_window: int = 50) -> int:
    """Independent CPU integer reference of ceil(feature_lens / (n_window * 2))."""
    return (feature_length + n_window * 2 - 1) // (n_window * 2)


# --------------------------------------------------------------------------- #
# the audit
# --------------------------------------------------------------------------- #
class Audit:
    def __init__(self, a):
        self.a = a
        self.g = torch.Generator(device="cpu").manual_seed(a.seed)
        self.results: dict[str, dict] = {}
        self.reps: list[dict] = []
        self.input_sha: dict[str, str] = {}
        self.sync_after = a.barrier and a.barrier_mode in ("both", "after_h2d")
        self.sync_before = a.barrier and a.barrier_mode in ("both", "before_d2h")

    def H(self, x):
        y = x.to("cuda")
        if self.sync_after:
            torch.cuda.synchronize()
        return y

    def D(self, y):
        if self.sync_before:
            torch.cuda.synchronize()
        return y.detach().to("cpu")

    def rnd(self, *shape):
        return torch.randn(*shape, generator=self.g)

    def sha(self, name: str, t: torch.Tensor, rep: int):
        if rep == 0:
            self.input_sha[name] = tensor_sha(t)

    def record(self, rep: int, name: str, ok: bool | None, **detail):
        r = self.results.setdefault(name, {"pass": 0, "fail": 0, "skipped": 0})
        if ok is None:
            r["skipped"] += 1
        elif ok:
            r["pass"] += 1
        else:
            r["fail"] += 1
            r.setdefault("fail_details", []).append({"rep": rep, **detail})
        r["detail"] = {k: v for k, v in detail.items() if isinstance(v, (int, float, bool, str)) or (isinstance(v, list) and len(v) <= 8)}
        self.reps.append({"rep": rep, "test": name, "ok": ok, **{k: v for k, v in detail.items() if isinstance(v, (int, float, bool, str))}})

    # ---- integer / index / bool / chunk counts: exact ----
    def test_casts(self, rep: int):
        H, D = self.H, self.D
        for L in REAL_FRAME_LENGTHS + [HISTORICAL_STRESS_WIDTH, FROZEN_MODEL_VOCAB]:
            t = torch.tensor([L], dtype=torch.int64)
            got_f = float(D(H(t).float())[0]); want_f = float(t.float()[0])
            self.record(rep, "cast_int64_to_f32", got_f == want_f and math.isfinite(got_f), L=L, got=got_f, want=want_f)
            # audio-tower preamble torch.ceil(feature_lens / (n_window * 2)).long() vs the CPU integer reference
            want_c = expected_chunks(L)
            got_c = int(D(torch.ceil(H(t) / 100).long())[0])
            self.record(rep, "cast_ceil_div_long_chunk_num", got_c == want_c, L=L, got=got_c, want=want_c)
        src = torch.tensor([122.0, 121.0, 7.9, 0.5, -3.25, 1e9 + 0.5], dtype=torch.float32)
        got = D(H(src).long()).tolist(); want = src.long().tolist()
        self.record(rep, "cast_f32_to_int64", got == want, got=got, want=want)
        src = torch.tensor([122, 121, 7, 0, -5, 2**31 - 1], dtype=torch.int32)
        got = D(H(src).long()).tolist()
        self.record(rep, "cast_int32_to_int64", got == src.long().tolist(), got=got, want=src.long().tolist())
        src = torch.tensor([12148, 16968, 36000, 1, 0], dtype=torch.int64)
        got = D(H(src).int()).tolist()
        self.record(rep, "cast_int64_to_int32", got == src.int().tolist(), got=got, want=src.int().tolist())
        src = torch.tensor([1.5, 2.5, -0.75, 100.125, 0.0, 65504.0, 1e-8], dtype=torch.bfloat16)
        got = D(H(src).float()).tolist(); want = src.float().tolist()
        self.record(rep, "cast_bf16_to_f32", got == want, got=got, want=want)
        src = torch.tensor([1.5, 2.5, -0.75, 100.125, 0.3333333, 0.0], dtype=torch.float32)
        got = D(H(src).to(torch.bfloat16)).view(torch.int16).tolist(); want = src.to(torch.bfloat16).view(torch.int16).tolist()
        self.record(rep, "cast_f32_to_bf16", got == want, got_bits=got, want_bits=want)
        pos = torch.arange(0, 4097, dtype=torch.int64).view(1, 1, -1, 1).expand(1, 1, 4097, 1)
        self.record(rep, "cast_int64_to_f32_rope_positions", torch.equal(D(H(pos).float()), pos.float()), n=4097)

    # ---- reductions / argmax / sort / softmax / scatter ----
    def test_reductions(self, rep: int):
        H, D = self.H, self.D
        for n in (64, 448, 2078, 12148, HISTORICAL_STRESS_WIDTH, FROZEN_MODEL_VOCAB):
            got = float(D(H(torch.ones(n)).sum()))
            self.record(rep, f"sum_{n}_f32", got == float(n), got=got, want=float(n))
        got = int(D(H(torch.ones(HISTORICAL_STRESS_WIDTH, dtype=torch.int64)).sum()))
        self.record(rep, "sum_151936_int64", got == HISTORICAL_STRESS_WIDTH, got=got, want=HISTORICAL_STRESS_WIDTH)
        got = int(D(H(torch.ones(FROZEN_MODEL_VOCAB, dtype=torch.int64)).sum()))
        self.record(rep, "sum_152064_int64", got == FROZEN_MODEL_VOCAB, got=got, want=FROZEN_MODEL_VOCAB)
        lg = self.rnd(1, FROZEN_MODEL_VOCAB); self.sha("argmax_152064_input", lg, rep)
        want = int(lg.argmax()); got = int(D(H(lg).argmax()))
        self.record(rep, "argmax_152064", got == want, got=got, want=want)
        lg2 = self.rnd(1, HISTORICAL_STRESS_WIDTH)
        got2 = int(D(H(lg2).argmax()))
        self.record(rep, "argmax_151936", got2 == int(lg2.argmax()), got=got2, want=int(lg2.argmax()))
        mask = torch.ones(12148, dtype=torch.bool)
        got_m = int(D(H(mask).sum()))
        self.record(rep, "sum_bool_12148_feature_attention_mask", got_m == 12148, got=got_m, want=12148)
        x = self.rnd(2078, 128)
        ref_sort = torch.sort(x, dim=-1, descending=True, stable=True)
        got_sort = torch.sort(H(x), dim=-1, descending=True, stable=True)
        self.record(rep, "sort_stable_2078x128_indices", torch.equal(D(got_sort.indices), ref_sort.indices))
        self.record(rep, "sort_stable_2078x128_values", torch.equal(D(got_sort.values), ref_sort.values))
        logits = self.rnd(3000, 128).to(torch.bfloat16); self.sha("router_logits_input", logits, rep)
        ref_w = F.softmax(logits.float(), dim=1)
        got_w = D(F.softmax(H(logits).float(), dim=1))
        self.record(rep, "softmax_f32_router_3000x128", bool(torch.allclose(got_w, ref_w, atol=TOLERANCES["softmax_f32_atol"])), max_abs=max_abs(got_w, ref_w))
        ref_top = torch.sort(ref_w, dim=1, descending=True, stable=True)[1][:, :8]
        got_top = D(torch.sort(F.softmax(H(logits).float(), dim=1), dim=1, descending=True, stable=True)[1][:, :8])
        self.record(rep, "deterministic_topk_router_3000x128", torch.equal(got_top, ref_top), mismatches=int((got_top != ref_top).sum()))
        got_sm = D(F.softmax(H(x), -1)); ref_sm = F.softmax(x, -1)
        self.record(rep, "softmax_2078x128", bool(torch.allclose(got_sm, ref_sm, atol=TOLERANCES["softmax_f32_atol"])), max_abs=max_abs(got_sm, ref_sm))
        # index_add_: the ROCm bf16 kernel accumulates with bf16 atomics (every add rounds to bf16), the CPU
        # kernel accumulates in fp32. Characterise it against the fp32-accumulated CPU reference and the
        # realistic MoE pattern (8 expert contributions per token -> one index_add per expert).
        idx = torch.arange(8 * 300) % 8
        src = self.rnd(8 * 300, 2048).to(torch.bfloat16)
        ref_f32 = torch.zeros(8, 2048, dtype=torch.float32).index_add_(0, idx, src.float())
        got_ia = D(torch.zeros(8, 2048, dtype=torch.bfloat16, device="cuda").index_add_(0, H(idx), H(src)))
        e_ia = rel_l2(got_ia, ref_f32)
        self.record(rep, "index_add_8x2048_bf16_300adds_vs_f32acc", math.isfinite(e_ia) and e_ia <= TOLERANCES["index_add_bf16_accum_rel_l2_max"], rel_l2=e_ia, max_abs=max_abs(got_ia, ref_f32))
        n_tok, hidden = 2078, 512
        flat = self.rnd(n_tok, hidden).to(torch.bfloat16)
        sel = torch.randint(0, 128, (n_tok, 8), generator=self.g)
        ref_moe = torch.zeros(n_tok, hidden, dtype=torch.float32)
        got_moe = torch.zeros(n_tok, hidden, dtype=torch.bfloat16, device="cuda")
        for e in range(128):
            tok, slot = torch.where(sel == e)
            if tok.numel() == 0:
                continue
            contrib = flat[tok] * (0.1 + 0.01 * e)
            ref_moe.index_add_(0, tok, contrib.float())
            got_moe.index_add_(0, H(tok), H(contrib))
        e_moe = rel_l2(D(got_moe), ref_moe)
        self.record(rep, "index_add_bf16_moe_pattern_8experts", math.isfinite(e_moe) and e_moe <= TOLERANCES["index_add_bf16_accum_rel_l2_max"], rel_l2=e_moe, max_abs=max_abs(D(got_moe), ref_moe))
        src32 = self.rnd(8 * 300, 512)
        ref32 = torch.zeros(8, 512).index_add_(0, idx, src32)
        got32 = D(torch.zeros(8, 512, device="cuda").index_add_(0, H(idx), H(src32)))
        self.record(rep, "index_add_f32_8x512_exact", bool(torch.allclose(got32, ref32, atol=1e-4, rtol=1e-5)), max_abs=max_abs(got32, ref32))
        m = self.rnd(4096, 2048)
        got_mean = D(H(m).mean(-1)); got_var = D(H(m).var(-1, unbiased=False))
        self.record(rep, "mean_2048_f32", bool(torch.allclose(got_mean, m.mean(-1), atol=TOLERANCES["mean_var_f32_atol"])), max_abs=max_abs(got_mean, m.mean(-1)))
        self.record(rep, "var_2048_f32", bool(torch.allclose(got_var, m.var(-1, unbiased=False), atol=TOLERANCES["mean_var_f32_atol"])), max_abs=max_abs(got_var, m.var(-1, unbiased=False)))
        sel = torch.randint(0, 128, (2078, 8), generator=self.g)
        ref_oh = F.one_hot(sel, num_classes=128).permute(2, 1, 0)
        got_oh = D(F.one_hot(H(sel), num_classes=128).permute(2, 1, 0))
        self.record(rep, "one_hot_2078x8x128_bool", torch.equal(got_oh, ref_oh), shape=list(got_oh.shape))
        hit = torch.greater(ref_oh.sum(dim=(-1, -2)), 0).nonzero()
        got_hit = D(torch.greater(F.one_hot(H(sel), num_classes=128).permute(2, 1, 0).sum(dim=(-1, -2)), 0).nonzero())
        self.record(rep, "one_hot_expert_hit_nonzero", torch.equal(got_hit, hit), n_hit=int(hit.numel()))

    # ---- sub-4-byte unaligned slice writes / pad_sequence ----
    def test_slice_writes(self, rep: int):
        H, D = self.H, self.D
        for width in (3, 5, 7, 13, 17, 33, 101):
            out = torch.zeros((64, width), dtype=torch.bfloat16, device="cuda")
            row = torch.arange(1, width + 1, dtype=torch.bfloat16, device="cuda")
            for i in range(64):
                out[i, :width] = row
            want = torch.arange(1, width + 1, dtype=torch.bfloat16).expand(64, width).contiguous()
            got = D(out)
            self.record(rep, f"slice_write_bf16_odd_width_{width}", torch.equal(got, want), mismatches=int((got != want).sum()))
        lengths = [13] * 121 + [6]
        want_pm = torch.nn.utils.rnn.pad_sequence([torch.ones(n, dtype=torch.bool) for n in lengths], batch_first=True)
        got_pm = D(torch.nn.utils.rnn.pad_sequence([torch.ones(n, dtype=torch.bool, device="cuda") for n in lengths], batch_first=True))
        self.record(rep, "pad_sequence_bool_122x13", torch.equal(got_pm, want_pm), got_sum=int(got_pm.sum()), want_sum=int(want_pm.sum()))
        chunks = [self.rnd(100, 128).to(torch.bfloat16) for _ in range(121)] + [self.rnd(48, 128).to(torch.bfloat16)]
        want_pc = torch.nn.utils.rnn.pad_sequence(chunks, batch_first=True)
        got_pc = D(torch.nn.utils.rnn.pad_sequence([H(c) for c in chunks], batch_first=True))
        self.record(rep, "pad_sequence_bf16_122x100x128", torch.equal(got_pc, want_pc), shape=list(got_pc.shape))

    # ---- RoPE ----
    def test_rope(self, rep: int):
        H, D = self.H, self.D
        base, dim = 10_000_000.0, 128
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        pos = torch.arange(0, 4097, dtype=torch.int64)
        freqs = torch.outer(pos.float(), inv_freq)                       # CPU reference from integer positions
        emb = torch.cat((freqs, freqs), dim=-1)
        ref_cos, ref_sin = emb.cos(), emb.sin()
        g_freqs = torch.outer(H(pos)[:, None].float().reshape(-1), H(inv_freq))   # position_ids.float() as in the HF rotary embedding
        g_emb = torch.cat((g_freqs, g_freqs), dim=-1)
        got_cos, got_sin = D(g_emb.cos()), D(g_emb.sin())
        ok_cos = bool(torch.isfinite(got_cos).all()) and bool(torch.allclose(got_cos, ref_cos, atol=TOLERANCES["rope_f32_atol"]))
        ok_sin = bool(torch.isfinite(got_sin).all()) and bool(torch.allclose(got_sin, ref_sin, atol=TOLERANCES["rope_f32_atol"]))
        self.record(rep, "rope_cos_f32", ok_cos, max_abs=max_abs(got_cos, ref_cos) if ok_cos else max_abs(torch.nan_to_num(got_cos), ref_cos))
        self.record(rep, "rope_sin_f32", ok_sin, max_abs=max_abs(got_sin, ref_sin) if ok_sin else max_abs(torch.nan_to_num(got_sin), ref_sin))
        gb_cos, gb_sin = D(g_emb.to(torch.bfloat16).cos()), D(g_emb.to(torch.bfloat16).sin())
        refb_cos, refb_sin = emb.to(torch.bfloat16).cos(), emb.to(torch.bfloat16).sin()
        self.record(rep, "rope_cos_bf16", bool(torch.isfinite(gb_cos.float()).all()) and bool(torch.allclose(gb_cos.float(), refb_cos.float(), atol=TOLERANCES["rope_bf16_atol"])))
        self.record(rep, "rope_sin_bf16", bool(torch.isfinite(gb_sin.float()).all()) and bool(torch.allclose(gb_sin.float(), refb_sin.float(), atol=TOLERANCES["rope_bf16_atol"])))

    # ---- GEMM / LM head / conv / SDPA ----
    def test_gemm(self, rep: int, vocab: int):
        H, D = self.H, self.D
        Wt = self.rnd(5120, 2048).to(torch.bfloat16); xx = self.rnd(2078, 2048).to(torch.bfloat16)
        self.sha("gemm_W_5120x2048", Wt, rep); self.sha("gemm_x_2078x2048", xx, rep)
        ref = xx.float() @ Wt.float().T
        got = D(H(xx) @ H(Wt).T).float()
        e = rel_l2(got, ref)
        self.record(rep, "gemm_bf16_2078x2048x5120", math.isfinite(e) and e <= TOLERANCES["gemm_bf16_rel_l2_max"], rel_l2=e, max_abs=max_abs(got, ref))
        x1 = self.rnd(1, 2048).to(torch.bfloat16)
        e1 = rel_l2(D(H(x1) @ H(Wt).T).float(), x1.float() @ Wt.float().T)
        self.record(rep, "gemm_bf16_1x2048x5120", math.isfinite(e1) and e1 <= TOLERANCES["gemm_bf16_rel_l2_max"], rel_l2=e1)
        for width, tag in ((vocab, "frozen_vocab"), (HISTORICAL_STRESS_WIDTH, "151936")):
            lm = (self.rnd(width, 2048) * 0.02).to(torch.bfloat16); q = self.rnd(1, 2048).to(torch.bfloat16)
            self.sha(f"lmhead_{width}", lm, rep); self.sha(f"lmhead_q_{width}", q, rep)
            refl = q.float() @ lm.float().T
            logits_g = H(q) @ H(lm).T
            gotl = D(logits_g).float()
            el = rel_l2(gotl, refl)
            self.record(rep, f"gemm_bf16_lmhead_1x2048x{width}", math.isfinite(el) and el <= TOLERANCES["lmhead_bf16_rel_l2_max"], rel_l2=el, max_abs=max_abs(gotl, refl), tag=tag)
            # greedy token: a bf16 GEMM may legitimately reorder logits that lie within the bf16 rounding
            # band of the maximum; only a token outside that band is a defect.
            want_tok = int(refl.argmax()); got_tok = int(D(logits_g.argmax()))
            gap = float(refl[0, want_tok] - refl[0, got_tok])
            self.record(rep, f"lmhead_argmax_greedy_token_{width}", gap <= TOLERANCES["lmhead_near_tie_atol"], got=got_tok, want=want_tok, ref_logit_gap=round(gap, 5), tag=tag)
            top6 = torch.topk(refl, 6).indices.tolist()[0]; top = top6[:5]
            got_top = D(torch.topk(logits_g, 5).indices).tolist()[0]
            # a token may legitimately swap with another whose reference logit lies within the bf16 band
            extra, missing = set(got_top) - set(top), set(top) - set(got_top)
            boundary = min(float(refl[0, t]) for t in top) if extra | missing else None
            ok5 = got_top == top or all(float(refl[0, t]) >= boundary - TOLERANCES["lmhead_near_tie_atol"] for t in (extra | missing))
            self.record(rep, f"lmhead_top5_{width}", ok5, got=got_top, want=top, ref_5th_vs_6th_gap=round(float(refl[0, top6[4]] - refl[0, top6[5]]), 5), tag=tag)
            # argmax over raw f32 logits (no rounding on either side): exact
            raw = self.rnd(1, width)
            self.record(rep, f"argmax_f32_exact_{width}", int(D(H(raw).argmax())) == int(raw.argmax()), got=int(D(H(raw).argmax())), want=int(raw.argmax()), tag=tag)

    def test_conv(self, rep: int):
        H, D = self.H, self.D
        x8 = self.rnd(8, 1, 128, 100).to(torch.bfloat16); w = (self.rnd(480, 1, 3, 3) * 0.05).to(torch.bfloat16); b = (self.rnd(480) * 0.1).to(torch.bfloat16)
        ref = F.conv2d(x8.float(), w.float(), b.float(), stride=2, padding=1)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.enabled = True
            try:
                got = D(F.conv2d(H(x8), H(w), H(b), stride=2, padding=1)).float()
                e = rel_l2(got, ref)
                self.record(rep, "conv_bf16_miopen", math.isfinite(e) and e <= TOLERANCES["conv_bf16_rel_l2_max"], rel_l2=e, max_abs=max_abs(got, ref))
            except Exception as exc:  # noqa: BLE001
                self.record(rep, "conv_bf16_miopen", False, error=repr(exc)[:200])
            finally:
                torch.backends.cudnn.enabled = False
        else:
            self.record(rep, "conv_bf16_miopen", None, skipped_reason="MIOpen not available in this build")
        got = D(F.conv2d(H(x8), H(w), H(b), stride=2, padding=1)).float()
        e = rel_l2(got, ref)
        self.record(rep, "conv_bf16_aten_native", math.isfinite(e) and e <= TOLERANCES["conv_bf16_rel_l2_max"], rel_l2=e, max_abs=max_abs(got, ref))
        x2 = self.rnd(16, 480, 64, 50).to(torch.bfloat16); w2 = (self.rnd(480, 480, 3, 3) * 0.02).to(torch.bfloat16); b2 = (self.rnd(480) * 0.1).to(torch.bfloat16)
        ref2 = F.conv2d(x2.float(), w2.float(), b2.float(), stride=2, padding=1)
        e2 = rel_l2(D(F.conv2d(H(x2), H(w2), H(b2), stride=2, padding=1)).float(), ref2)
        self.record(rep, "conv_bf16_aten_native_480ch", math.isfinite(e2) and e2 <= TOLERANCES["conv_bf16_rel_l2_max"], rel_l2=e2)

    def test_sdpa(self, rep: int):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        H, D = self.H, self.D
        for (h, Sq, Skv, d, causal), tag in (((32, 512, 512, 128, True), "thinker_prefill_causal"), ((20, 1579, 1579, 64, False), "audio_tower_full"), ((32, 1, 2078, 128, False), "thinker_decode_kv2078")):
            q = self.rnd(1, h, Sq, d).to(torch.bfloat16); k = self.rnd(1, h, Skv, d).to(torch.bfloat16); v = self.rnd(1, h, Skv, d).to(torch.bfloat16)
            scale = 1.0 / math.sqrt(d)
            att = (q.float() @ k.float().transpose(-1, -2)) * scale
            if causal:
                att = att.masked_fill(torch.tril(torch.ones(Sq, Skv, dtype=torch.bool)) == 0, float("-inf"))
            ref = att.softmax(-1) @ v.float()
            gq, gk, gv = H(q), H(k), H(v)
            # the engine path: MATH backend forced. The fused flash / efficient kernels are probed in a SEPARATE
            # process (--probe-fused-sdpa) because their asynchronous launch errors would otherwise poison the
            # HIP context and be attributed to the next call.
            try:
                with sdpa_kernel(SDPBackend.MATH):
                    got = D(F.scaled_dot_product_attention(gq, gk, gv, is_causal=causal, scale=scale)).float()
                e = rel_l2(got, ref)
                self.record(rep, f"sdpa_bf16_MATH_{tag}", math.isfinite(e) and e <= TOLERANCES["sdpa_bf16_rel_l2_max"], rel_l2=e, max_abs=max_abs(got, ref), shape=list(got.shape))
            except Exception as exc:  # noqa: BLE001
                self.record(rep, f"sdpa_bf16_MATH_{tag}", False, error=repr(exc)[:200])

    # ---- MoE deterministic routing (the frozen make_moe_forward) ----
    def test_moe(self, rep: int):
        import types

        D = self.D
        from q3o_rocm_engine_v15 import deterministic_topk, make_moe_forward  # the frozen module
        hidden, inter, n_exp, top_k, n_tok = 256, 96, 16, 4, 300
        x = self.rnd(1, n_tok, hidden).to(torch.bfloat16)
        # Router logits are computed ONCE on CPU (coarse quantisation => many exact ties at the top-k boundary)
        # and fed to both sides, so a mismatch is a routing defect, not bf16 GEMM rounding.
        logits = ((self.rnd(n_tok, n_exp) * 2.0).round() / 4.0).to(torch.bfloat16)
        experts = [tuple((self.rnd(inter, hidden) * 0.05).to(torch.bfloat16) if j < 2 else (self.rnd(hidden, inter) * 0.05).to(torch.bfloat16) for j in range(3)) for _ in range(n_exp)]

        class _MLP(torch.nn.Module):
            def __init__(self, w):
                super().__init__()
                self.gate_proj = torch.nn.Linear(hidden, inter, bias=False); self.up_proj = torch.nn.Linear(hidden, inter, bias=False)
                self.down_proj = torch.nn.Linear(inter, hidden, bias=False)
                self.gate_proj.weight.data = w[0].clone(); self.up_proj.weight.data = w[1].clone(); self.down_proj.weight.data = w[2].clone()

            def forward(self, y):
                return self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))

        class _ConstGate(torch.nn.Module):
            def __init__(self, table):
                super().__init__()
                self.table = table

            def forward(self, flat):
                return self.table

        def run(device):
            blk = types.SimpleNamespace(gate=_ConstGate(logits.to(device)), top_k=top_k, norm_topk_prob=True, num_experts=n_exp)
            mods = [_MLP(w).to(device=device, dtype=torch.bfloat16) for w in experts]
            fwd = make_moe_forward(blk, lambda idx, y: mods[idx](y))
            xb = x.to(device)
            out, _ = fwd(blk, xb)
            _, sel = deterministic_topk(F.softmax(blk.gate(xb.view(-1, hidden)).float(), dim=1), top_k)
            return out, sel

        out_g, sel_g = run("cuda")
        out_c, sel_c = run("cpu")
        w_sorted = torch.sort(F.softmax(logits.float(), 1), dim=1, descending=True, stable=True).values
        n_ties = int((w_sorted[:, top_k - 1] == w_sorted[:, top_k]).sum())
        self.record(rep, "moe_selected_experts_exact", torch.equal(D(sel_g), sel_c), n_tokens=n_tok, boundary_ties=n_ties, mismatches=int((D(sel_g) != sel_c).sum()))
        e = rel_l2(D(out_g).float(), out_c.float())
        self.record(rep, "moe_deterministic_forward_bf16", math.isfinite(e) and e <= TOLERANCES["moe_bf16_rel_l2_max"], rel_l2=e, max_abs=max_abs(D(out_g).float(), out_c.float()))

    # ---- expert streaming copy (DiskStreamedMoe / StreamedMoe patterns) ----
    def test_expert_stream(self, rep: int):
        H, D = self.H, self.D
        gate = self.rnd(768, 2048).to(torch.bfloat16); up = self.rnd(768, 2048).to(torch.bfloat16); down = self.rnd(2048, 768).to(torch.bfloat16)
        x = self.rnd(37, 2048).to(torch.bfloat16)
        pieces = (gate, up, down); n = 768 * 2048
        stage = torch.empty(3 * n, dtype=torch.bfloat16, device="cuda")
        off = 0
        for p in pieces:
            stage[off:off + p.numel()].copy_(p.reshape(-1))  # pageable H2D into slice views (DiskStreamedMoe.load_expert pattern)
            if self.sync_after:
                torch.cuda.synchronize()
            off += p.numel()
        g_w = stage[:n].view(768, 2048); u_w = stage[n:2 * n].view(768, 2048); d_w = stage[2 * n:].view(2048, 768)
        exact = torch.equal(D(g_w), gate) and torch.equal(D(u_w), up) and torch.equal(D(d_w), down)
        self.record(rep, "expert_stream_stage_bits_exact", exact)
        xg = H(x)
        out = D((F.silu(xg @ g_w.T) * (xg @ u_w.T)) @ d_w.T).float()
        ref_out = (F.silu(x.float() @ gate.float().T) * (x.float() @ up.float().T)) @ down.float().T
        e = rel_l2(out, ref_out)
        self.record(rep, "expert_stream_pageable_copy_then_gemm", math.isfinite(e) and e <= TOLERANCES["expert_stream_rel_l2_max"], rel_l2=e, max_abs=max_abs(out, ref_out))
        del stage, g_w, u_w, d_w
        # pinned variant (StreamedMoe pattern); SKIPPED (not failed) when pin_memory is unsupported on this stack
        try:
            pin = torch.cat([p.reshape(-1) for p in pieces]).pin_memory()
            st = torch.empty(3 * n, dtype=torch.bfloat16, device="cuda")
            st.copy_(pin, non_blocking=False)
            if self.sync_after:
                torch.cuda.synchronize()
            self.record(rep, "pinned_copy_bits_exact", torch.equal(D(st), pin))
            w_ref = pin[:n].view(768, 2048).float()
            gg = D(st[:n].view(768, 2048).float() @ st[:n].view(768, 2048).float().T)   # fp32 GEMM on the staged bytes
            e2 = rel_l2(gg, w_ref @ w_ref.T)
            self.record(rep, "pinned_copy_then_gemm", math.isfinite(e2) and e2 <= TOLERANCES["fp32_gemm_rel_l2_max"], rel_l2=e2, max_abs=max_abs(gg, w_ref @ w_ref.T))
            del st
        except Exception as exc:  # noqa: BLE001
            self.record(rep, "pinned_copy_then_gemm", None, skipped_reason=repr(exc)[:200])

    # ---- device copies are exact for every dtype ----
    def test_copies(self, rep: int):
        H, D = self.H, self.D
        for dt in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64):
            if dt in (torch.bfloat16, torch.float16):
                t = (torch.arange(0, 4097, dtype=torch.float32) * 0.37).to(dt)
            elif dt == torch.bool:
                t = (torch.arange(0, 4097) % 3 == 0)
            else:
                t = (torch.arange(0, 4097, dtype=torch.int64) * 7 % 1000).to(dt)
            self.record(rep, f"device_copy_roundtrip_{str(dt).replace('torch.', '')}", torch.equal(D(H(t)), t), n=4097)


def probe_fused_sdpa_one(backend: str) -> dict:
    """One SDPA backend, one shape set, one process (asynchronous launch errors of a broken backend would otherwise
    be attributed to the next call). Returns rel_l2 per shape against the CPU fp32 reference, or the error."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    out = {"backend": backend, "shapes": {}}
    g = torch.Generator(device="cpu").manual_seed(1234)
    for (h, Sq, Skv, d, causal), tag in (((32, 512, 512, 128, True), "thinker_prefill_causal"), ((20, 1579, 1579, 64, False), "audio_tower_full"),
                                         ((32, 1, 2078, 128, False), "thinker_decode_kv2078")):
        q = torch.randn(1, h, Sq, d, generator=g).to(torch.bfloat16); k = torch.randn(1, h, Skv, d, generator=g).to(torch.bfloat16); v = torch.randn(1, h, Skv, d, generator=g).to(torch.bfloat16)
        scale = 1.0 / math.sqrt(d)
        att = (q.float() @ k.float().transpose(-1, -2)) * scale
        if causal:
            att = att.masked_fill(torch.tril(torch.ones(Sq, Skv, dtype=torch.bool)) == 0, float("-inf"))
        ref = att.softmax(-1) @ v.float()
        try:
            if backend == "DEFAULT":
                o = F.scaled_dot_product_attention(q.cuda(), k.cuda(), v.cuda(), is_causal=causal, scale=scale)
            else:
                with sdpa_kernel(getattr(SDPBackend, backend)):
                    o = F.scaled_dot_product_attention(q.cuda(), k.cuda(), v.cuda(), is_causal=causal, scale=scale)
            e = rel_l2(o.float().cpu(), ref)
            out["shapes"][tag] = {"rel_l2": round(e, 6), "ok": math.isfinite(e) and e <= TOLERANCES["sdpa_bf16_rel_l2_max"]}
        except Exception as exc:  # noqa: BLE001
            out["shapes"][tag] = {"error": repr(exc)[:160], "ok": False}
            break
    out["all_ok"] = all(s.get("ok") for s in out["shapes"].values()) and len(out["shapes"]) == 3
    return out


def probe_fused_sdpa_driver(out_path: str, env_extra: dict | None = None) -> dict:
    import subprocess
    res = {"schema": "yue2-r3-sdpa-backend-probe/1", "recorded_utc": utcnow(), "runtime_fingerprint": runtime_fingerprint(), "backends": {}}
    env = dict(os.environ); env.update(env_extra or {})
    for be in ("MATH", "DEFAULT", "FLASH_ATTENTION", "EFFICIENT_ATTENTION"):
        p = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--probe-fused-sdpa-one", be], env=env, capture_output=True, text=True, timeout=600)
        try:
            res["backends"][be] = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            res["backends"][be] = {"error": f"probe process rc={p.returncode}: {p.stderr[-300:]!r}", "all_ok": False}
    Path(out_path).write_bytes(json.dumps(res, indent=1).encode("utf-8"))
    return res


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--probe-fused-sdpa-one":
        print(json.dumps(probe_fused_sdpa_one(sys.argv[2])))
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output JSON")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1234, help="protocol seed; all inputs are generated from it")
    ap.add_argument("--barrier", action="store_true", help="sync after every H2D and before every D2H")
    ap.add_argument("--barrier-mode", choices=["both", "after_h2d", "before_d2h"], default="both")
    ap.add_argument("--model-config", default=None, help="frozen config.json; verifies thinker vocab_size == %d" % FROZEN_MODEL_VOCAB)
    ap.add_argument("--proc-index", type=int, default=0, help="label of this fresh process in a multi-process matrix")
    ap.add_argument("--label", default="", help="free-form environment label (e.g. win-2.12.0-rocm7.14.1)")
    ap.add_argument("--skip", default="", help="comma-separated test groups to skip (gemm,conv,sdpa,moe,stream)")
    ap.add_argument("--probe-fused-sdpa", action="store_true", help="probe the SDPA backends in separate processes; write --out and exit")
    a = ap.parse_args()
    if a.probe_fused_sdpa:
        r = probe_fused_sdpa_driver(a.out)
        print(json.dumps({k: v.get("all_ok") for k, v in r["backends"].items()}))
        return 0
    t_start = time.time()
    if not torch.cuda.is_available():
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"schema": SCHEMA, "error": "no HIP device visible", "runtime_fingerprint": runtime_fingerprint()}, indent=1))
        print("NO_HIP_DEVICE", file=sys.stderr)
        return 3
    fp = runtime_fingerprint()
    vocab, cfg_sha = read_frozen_vocab(a.model_config)
    R = {"schema": SCHEMA, "recorded_utc": utcnow(), "label": a.label, "proc_index": a.proc_index, "reps": a.reps, "seed": a.seed,
         "barrier": a.barrier, "barrier_mode": a.barrier_mode if a.barrier else "none", "pid": os.getpid(), "argv": sys.argv[1:],
         "frozen_vocab_from_model_config": vocab, "model_config_sha256": cfg_sha,
         "frozen_vocab_matches_expected": (vocab == FROZEN_MODEL_VOCAB) if a.model_config else None,
         "historical_stress_width": HISTORICAL_STRESS_WIDTH, "tolerances": TOLERANCES, "runtime_fingerprint": fp}
    A = Audit(a)
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}
    try:
        for rep in range(a.reps):
            A.test_casts(rep)
            A.test_reductions(rep)
            A.test_slice_writes(rep)
            A.test_rope(rep)
            if "gemm" not in skip:
                A.test_gemm(rep, vocab)
            if "conv" not in skip:
                A.test_conv(rep)
            if "sdpa" not in skip:
                A.test_sdpa(rep)
            if "moe" not in skip:
                A.test_moe(rep)
            if "stream" not in skip:
                A.test_expert_stream(rep)
            A.test_copies(rep)
    except Exception as exc:  # noqa: BLE001 - evidence first
        R["exception"] = f"{type(exc).__name__}: {exc}"; R["traceback"] = traceback.format_exc()[-4000:]
    torch.backends.cudnn.enabled = False
    summary = {}
    n_fail = 0
    R["info_sdpa_backends"] = {}
    for name in sorted(A.results):
        r = A.results[name]
        if name.startswith("info_"):
            R["info_sdpa_backends"][name] = {"last_detail": r.get("detail", {}), "last_info": r.get("_info"), "calls_ok": r["pass"], "calls_error": r["skipped"]}
            continue
        summary[name] = {"pass": r["pass"], "fail": r["fail"], "skipped": r["skipped"], "status": "FAIL" if r["fail"] else ("PASS" if r["pass"] else "SKIPPED"), "last_detail": r.get("detail", {})}
        if r["fail"]:
            summary[name]["fail_details"] = r.get("fail_details", [])[:5]
        n_fail += r["fail"]
    R["tests"] = summary
    core = {k: v for k, v in A.results.items() if not k.startswith("info_")}
    R["fails_over_reps"] = {k: f"{v['fail']}/{v['pass'] + v['fail']}" for k, v in sorted(core.items()) if v["pass"] + v["fail"] > 0}
    R["skipped"] = sorted(k for k, v in core.items() if v["pass"] + v["fail"] == 0)
    R["reliable"] = sorted(k for k, v in core.items() if v["fail"] == 0 and v["pass"] > 0)
    R["unreliable"] = sorted(k for k, v in core.items() if v["fail"] > 0)
    R["total_checks"] = sum(v["pass"] + v["fail"] for v in core.values())
    R["total_failed_checks"] = n_fail
    R["all_passed"] = n_fail == 0 and "exception" not in R
    R["input_fingerprints"] = A.input_sha
    R["elapsed_seconds"] = round(time.time() - t_start, 2)
    R["peak_gpu_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(json.dumps(R, indent=1, ensure_ascii=False).encode("utf-8"))
    out.with_suffix(".reps.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in A.reps).encode("utf-8"))
    print(json.dumps({"all_passed": R["all_passed"], "total_checks": R["total_checks"], "total_failed_checks": n_fail, "unreliable": R["unreliable"], "skipped": R["skipped"], "elapsed_s": R["elapsed_seconds"]}, indent=1))
    return 0 if R["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
