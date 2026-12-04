"""ROCm Fast NAR research arm (RC7.4-X PERF-05/07, arm N1).

The upstream fast path (`nar_fast.SessionNAR` + `_VelocityGraph`) is gated on
`sgl_kernel` (CUDA-only fused rmsnorm/qk-norm-rope/varlen-attention/silu),
so the frozen B3 runtime runs with `SGLANG_YUE2_FAST_NAR=0` and pays the
reference NAR cost: a full AR-prefix prefill through 28 layers per chunk
plus an unfused, graph-less velocity loop.

This module removes the `sgl_kernel` dependency while keeping the two real
fast-path benefits:

  1. **Borrowed AR session KV** — the AR prefix K/V are copied from the
     AR decode session once per song instead of being recomputed by an
     AR-branch prefill forward pass (the reference `CachedNAR._prefill`).
     The K/V values are the same weights applied to the same tokens at the
     same positions; the only numeric difference vs the reference prefill
     is the kernel that produced them (decode-path GEMV vs prefill GEMM),
     a legal floating-point implementation difference of the same class as
     the F02 GEMV A/B (1-ulp-level per element).
  2. **Velocity HIP graph** — the whole velocity evaluation is captured as
     a CUDA graph with input buffers (state, shifted timestep), removing
     per-eval kernel-launch overhead across the 2*steps solver calls.
     Capture pattern copied from `nar_fast._VelocityGraph`.

The velocity computation itself uses the model's own modules
(`nar_self_attn.project_qkv`, `nar_self_attn.o_proj`, `nar_mlp`,
`nar_input_layernorm`, `nar_pre_mlp_layernorm`, `model.model.norm`,
`vae2llm`, `llm2vae`, `time_embedder`, `latent_pos_embed`) in exactly the
reference (`nar.CachedNAR.velocity`) op order, so per-layer math matches the
reference implementation.

Gates (see rc74x PERF-05 driver):
  * `SGLANG_YUE2_FAST_NAR_ROCM=1` — enable this arm (off by default).
  * `SGLANG_YUE2_VELOCITY_GRAPH` — reuse of the graph pool (default on,
    same variable as the upstream fast path).
"""
from __future__ import annotations

import os
import threading
import time
from typing import Sequence

import torch
import torch.nn.functional as F

from .protocol import CODEC_OFFSET, CONTEXT, MUSIC_END


class RocmSessionNAR:
    """Velocity evaluations for one acoustic chunk on borrowed AR KV.

    Mirrors `nar_fast.SessionNAR` structure; velocity math mirrors
    `nar.CachedNAR.velocity` (reference op order, model's own modules).
    """

    def __init__(self, model, session, ar_length, noise, branch=0):
        self.model, self.session = model, session
        config = model.config
        self.device = session.device
        self.dtype = session.dtype
        self.ar_length = int(ar_length)
        self.branch = int(branch)
        self.noise = noise
        self.nar_length = noise.shape[0] + 2
        total = self.ar_length + self.nar_length

        # Per-layer KV: [AR KV | NAR KV], exact length, no masking.
        shape = (1, total, config.num_key_value_heads, config.head_dim)
        self.keys = [torch.empty(shape, device=self.device, dtype=self.dtype)
                     for _ in model.model.layers]
        self.values = [torch.empty(shape, device=self.device, dtype=self.dtype)
                       for _ in model.model.layers]
        with torch.no_grad():
            for index in range(len(model.model.layers)):
                self.keys[index][0, :self.ar_length].copy_(
                    session.keys[index][self.branch, :self.ar_length])
                self.values[index][0, :self.ar_length].copy_(
                    session.values[index][self.branch, :self.ar_length])

        positions = torch.arange(self.ar_length, total, device=self.device)[None]
        self.cos, self.sin = model.model.rotary_emb(positions)
        local = torch.arange(self.nar_length, device=self.device).clamp(
            max=config.max_latent_frames - 1)
        self.pos_emb = model.latent_pos_embed(local)[None]
        self.layers = model.model.layers

    @torch.inference_mode()
    def velocity(self, state, raw_t, shifted=None):
        model = self.model
        if shifted is None:
            shifted = model._shift_t_value(raw_t, self.device, self.dtype)
        x_nar = F.pad(state, (0, 0, 1, 1))
        x = model.vae2llm(x_nar[None])
        x = x + model.time_embedder(shifted.expand(self.nar_length))[None]
        x = x + self.pos_emb
        for index, layer in enumerate(self.layers):
            q, k, v = layer.nar_self_attn.project_qkv(
                layer.nar_input_layernorm(x), self.cos, self.sin)
            keys, values = self.keys[index], self.values[index]
            keys[0, self.ar_length:] = k[0]
            values[0, self.ar_length:] = v[0]
            # [tokens, heads, dim] SDPA exactly like the reference attention()
            h = F.scaled_dot_product_attention(
                q[0].transpose(0, 1).unsqueeze(0),
                keys[0].transpose(0, 1).unsqueeze(0),
                values[0].transpose(0, 1).unsqueeze(0),
                enable_gqa=q.shape[1] != keys.shape[1],
            )
            h = h[0].transpose(0, 1)
            x = x + layer.nar_self_attn.o_proj(h.reshape(1, self.nar_length, -1))
            x = x + layer.nar_mlp(layer.nar_pre_mlp_layernorm(x))
        return model.llm2vae(model.model.norm(x))[0, 1:-1]

    @torch.inference_mode()
    def solve(self, steps):
        state = self.noise.to(device=self.device, dtype=self.dtype)
        dt = 1.0 / steps
        for step in range(steps):
            t = 1.0 - step * dt
            raw = torch.logit(torch.tensor(t, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
            first = self.velocity(state, raw)
            mid = state - first * (dt / 2)
            raw_mid = torch.logit(torch.tensor(t - dt / 2, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
            state = state - self.velocity(mid, raw_mid) * dt
        result = state.float().cpu()
        if not torch.isfinite(result).all():
            raise FloatingPointError("Acoustic flow matching produced non-finite latents")
        return result


class _RocmVelocityGraph(RocmSessionNAR):
    """RocmSessionNAR whose velocity is a captured HIP graph replay.

    Capture pattern copied from `nar_fast._VelocityGraph`: ODE state and
    shifted timestep live in input buffers; replay never bakes
    request-specific scalars into the capture.
    """

    def __init__(self, model, session, ar_length, noise, branch=0):
        super().__init__(model, session, ar_length, noise, branch=branch)
        self.state_buf = self.noise.to(device=self.device, dtype=self.dtype).clone()
        self.shifted_buf = torch.zeros(1, device=self.device, dtype=self.dtype)

        warmup = torch.cuda.Stream(device=self.device)
        warmup.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(warmup):
            for _ in range(2):
                self._velocity_impl(self.state_buf)
        torch.cuda.current_stream(self.device).wait_stream(warmup)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output_buf = self._velocity_impl(self.state_buf)

    def load(self, session, ar_length, noise, branch=0):
        self.ar_length = int(ar_length)
        self.branch = int(branch)
        self.noise = noise
        self.nar_length = noise.shape[0] + 2
        with torch.no_grad():
            for index in range(len(self.layers)):
                self.keys[index][0, :self.ar_length].copy_(
                    session.keys[index][self.branch, :self.ar_length])
                self.values[index][0, :self.ar_length].copy_(
                    session.values[index][self.branch, :self.ar_length])
        self.state_buf.copy_(noise.to(device=self.device, dtype=self.dtype))

    @torch.inference_mode()
    def velocity(self, state, raw_t, shifted=None):
        self.state_buf.copy_(state)
        self.shifted_buf.copy_(self.model._shift_t_value(raw_t, self.device, self.dtype))
        self.graph.replay()
        return self.output_buf

    @torch.inference_mode()
    def _velocity_impl(self, state):
        return super().velocity(state, None, self.shifted_buf)


class RocmVelocityGraphPool:
    """Pools captured velocity graphs keyed by (ar_length, latent_frames)."""

    def __init__(self, max_shapes: int = 8):
        self.max_shapes = int(max_shapes)
        self._graphs: dict[tuple[int, int], _RocmVelocityGraph] = {}
        self._lock = threading.Lock()

    def acquire(self, model, session, ar_length, noise, branch=0):
        key = (int(ar_length), int(noise.shape[0]))
        with self._lock:
            graph = self._graphs.get(key)
            if graph is None and len(self._graphs) < self.max_shapes:
                graph = _RocmVelocityGraph(model, session, ar_length, noise, branch=branch)
                self._graphs[key] = graph
                return graph
        if graph is not None:
            graph.load(session, ar_length, noise, branch=branch)
            return graph
        return RocmSessionNAR(model, session, ar_length, noise, branch=branch)

    def stats(self) -> dict:
        with self._lock:
            return {"shapes": sorted(self._graphs.keys())}


rocm_velocity_pool = RocmVelocityGraphPool()


def _rocm_ranges(codec_len: int, prefix_len: int, context: int):
    from .nar import chunk_ranges
    return chunk_ranges(codec_len, prefix_len, context)


@torch.inference_mode()
def synthesize_rocm(model, session, *, prefix_len: int, codec: Sequence[int],
                    seed: int, fed_codec: int = 0, steps: int = 32,
                    context: int | None = None, branch: int = 0,
                    feed_tail: bool = True, on_stats=None):
    """ROCm fast-NAR entry point (upstream `synthesize_from_session` shape).

    Single-chunk only (same restriction as upstream). Feeds the remaining
    codec tokens + MUSIC_END into the session exactly like upstream so the
    AR session state matches, borrows the session KV, solves the ODE.
    """
    context = context or CONTEXT
    ranges = _rocm_ranges(len(codec), prefix_len, context)
    if len(ranges) != 1:
        raise ValueError("rocm fast NAR path supports single-chunk songs only")
    start, end = ranges[0]
    if start != 0 or end != len(codec):
        raise ValueError("rocm fast NAR path requires full codec coverage")

    if feed_tail:
        for value in [value + CODEC_OFFSET for value in codec[fed_codec:]] + [MUSIC_END]:
            session.step(torch.tensor([[value]], dtype=torch.long, device=session.device))

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn((len(codec), 64), dtype=torch.float32, device="cpu", generator=generator)

    stats = {"engine": "SessionNAR"}
    t0 = time.perf_counter()
    if os.environ.get("SGLANG_YUE2_VELOCITY_GRAPH", "1") == "1":
        try:
            engine = rocm_velocity_pool.acquire(
                model, session, prefix_len + len(codec) + 1, noise, branch=branch)
            stats["engine"] = type(engine).__name__
        except Exception as exc:  # graph capture failure -> eager fallback
            stats["engine"] = f"SessionNAR(capture_failed:{type(exc).__name__})"
            engine = RocmSessionNAR(model, session, prefix_len + len(codec) + 1, noise,
                                    branch=branch)
    else:
        engine = RocmSessionNAR(model, session, prefix_len + len(codec) + 1, noise,
                                branch=branch)
    stats["engine_acquire_seconds"] = round(time.perf_counter() - t0, 3)
    stats["pool"] = rocm_velocity_pool.stats()
    try:
        latents = engine.solve(steps)
    finally:
        if isinstance(engine, RocmSessionNAR) and not isinstance(engine, _RocmVelocityGraph):
            engine.keys = engine.values = None
    if on_stats is not None:
        on_stats(stats)
    return latents
