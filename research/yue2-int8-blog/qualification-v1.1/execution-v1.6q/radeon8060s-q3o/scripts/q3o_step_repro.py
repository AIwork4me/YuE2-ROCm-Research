#!/usr/bin/env python3
"""Step-by-step micro-reproduction of the Qwen3OmniMoeAudioEncoder.forward preamble on the 8060S.

Each --step runs ONE operator (same op, same dtype, same shapes as the real forward for B_p020_c1:
12148 mel frames -> 122 chunks of 100) in a fresh process under the memory watchdog, so a hang or a
host-memory blast is attributed to exactly one op. Writes STEP_RESULT.json with wall time, RssAnon
delta and torch alloc delta. Observation only."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def host_mem():
    out = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "RssAnon", "VmSwap")):
            k, v = line.split(":", 1)
            out[k + "_kB"] = int(v.split()[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=12148)
    ap.add_argument("--chunksize", type=int, default=500)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"STEP_{a.step}.json").write_text(json.dumps({"step": a.step, "state": "started", "pid": os.getpid(), "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    import faulthandler
    fh = open(out / f"STEP_{a.step}.faulthandler.log", "a")
    faulthandler.enable(file=fh); faulthandler.dump_traceback_later(5, repeat=True, file=fh, exit=False)
    import signal

    def _sig(signum, frame):
        faulthandler.dump_traceback(file=fh, all_threads=True); fh.flush(); os.fsync(fh.fileno())
        (out / f"STEP_{a.step}.json").write_text(json.dumps({"step": a.step, "state": f"KILLED signal {signum}", "host": host_mem()}))
        os._exit(128 + signum)
    signal.signal(signal.SIGTERM, _sig); signal.signal(signal.SIGINT, _sig)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    import torch
    import torch.nn.functional as F
    h0 = host_mem(); t0 = time.perf_counter()
    torch.cuda.synchronize()
    dev = "cuda"
    L = a.frames
    n_window = 50
    step = a.step
    desc = {}
    if step == "cuda_init":
        x = torch.ones(1, device=dev); torch.cuda.synchronize(); desc = {"ok": True}
    elif step == "int64_mod":
        fl = torch.tensor([L], device=dev)
        il = fl % 100; f = (il - 1) // 2 + 1; o = ((f - 1) // 2 + 1 - 1) // 2 + 1 + (fl // 100) * 13
        torch.cuda.synchronize(); desc = {"aftercnn": o.item()}
    elif step == "ceil_div":
        fl = torch.tensor([L], device=dev); cn = torch.ceil(fl / (n_window * 2)).long(); torch.cuda.synchronize(); desc = {"chunk_num": cn.tolist()}
    elif step == "list_mul_sum":
        fl = torch.tensor([L], device=dev); cn = torch.ceil(fl / 100).long(); n = cn.sum(); lst = [100] * n; torch.cuda.synchronize(); desc = {"len": len(lst), "type_n": type(n).__name__}
    elif step == "tensor_from_list":
        cl = torch.tensor([100] * 122, dtype=torch.long, device=dev); torch.cuda.synchronize(); desc = {"shape": list(cl.shape)}
    elif step == "constant_pad":
        cn = torch.tensor([122], device=dev); p = F.pad(cn, (1, 0), value=-1); torch.cuda.synchronize(); desc = {"padded": p.tolist()}
    elif step == "cumsum":
        p = torch.tensor([-1, 122], device=dev); c = p.cumsum(0)[1:]; torch.cuda.synchronize(); desc = {"tail": c.tolist()}
    elif step == "index_put":
        cl = torch.tensor([100] * 122, dtype=torch.long, device=dev); tail = torch.tensor([121], device=dev); fl = torch.tensor([L], device=dev)
        cl[tail] = fl % 100; cl[cl == 0] = 100; torch.cuda.synchronize(); desc = {"last": cl[-121:].tolist()[:1], "len": cl.tolist().__len__()}
    elif step == "tolist":
        cl = torch.tensor([100] * 122, dtype=torch.long, device=dev); v = cl.tolist(); torch.cuda.synchronize(); desc = {"n": len(v)}
    elif step == "split_padseq":
        x = torch.randn(128, L, device=dev, dtype=torch.bfloat16)
        lens = [100] * 121 + [48]
        chunks = x.T.split(lens, dim=0)
        padded = torch.nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(1, 2).unsqueeze(1)
        torch.cuda.synchronize(); desc = {"padded": list(padded.shape), "contig": padded.is_contiguous()}
    elif step == "padseq_mask":
        lens = [100] * 121 + [48]
        after = [(l - 1) // 2 + 1 for l in lens]; after2 = [((v - 1) // 2 + 1 - 1) // 2 + 1 for v in after]
        m = torch.nn.utils.rnn.pad_sequence([torch.ones(n, dtype=torch.bool, device=dev) for n in after2], batch_first=True)
        torch.cuda.synchronize(); desc = {"mask": list(m.shape), "after2_max": max(after2)}
    elif step == "conv2d1_only":
        x = torch.randn(122, 1, 128, 100, device=dev, dtype=torch.bfloat16)
        w = torch.randn(480, 1, 3, 3, device=dev, dtype=torch.bfloat16) * 0.05; b = torch.zeros(480, device=dev, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t1 = time.perf_counter(); y = F.conv2d(x, w, b, stride=2, padding=1); torch.cuda.synchronize()
        desc = {"out": list(y.shape), "conv_wall_s": round(time.perf_counter() - t1, 3), "finite": bool(torch.isfinite(y).all())}
    elif step == "conv2d2_only":
        x = torch.randn(122, 480, 64, 50, device=dev, dtype=torch.bfloat16)
        w = torch.randn(480, 480, 3, 3, device=dev, dtype=torch.bfloat16) * 0.05; b = torch.zeros(480, device=dev, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t1 = time.perf_counter(); y = F.conv2d(x, w, b, stride=2, padding=1); torch.cuda.synchronize()
        desc = {"out": list(y.shape), "conv_wall_s": round(time.perf_counter() - t1, 3), "finite": bool(torch.isfinite(y).all())}
    elif step == "conv2d3_only":
        x = torch.randn(122, 480, 32, 25, device=dev, dtype=torch.bfloat16)
        w = torch.randn(480, 480, 3, 3, device=dev, dtype=torch.bfloat16) * 0.05; b = torch.zeros(480, device=dev, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t1 = time.perf_counter(); y = F.conv2d(x, w, b, stride=2, padding=1); torch.cuda.synchronize()
        desc = {"out": list(y.shape), "conv_wall_s": round(time.perf_counter() - t1, 3), "finite": bool(torch.isfinite(y).all())}
    elif step == "conv_chain":
        x = torch.randn(122, 1, 128, 100, device=dev, dtype=torch.bfloat16)
        ws = [(torch.randn(480, 1 if i == 0 else 480, 3, 3, device=dev, dtype=torch.bfloat16) * 0.05, torch.zeros(480, device=dev, dtype=torch.bfloat16)) for i in range(3)]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for w, b in ws:
            x = F.gelu(F.conv2d(x, w, b, stride=2, padding=1))
        torch.cuda.synchronize()
        desc = {"out": list(x.shape), "conv_wall_s": round(time.perf_counter() - t1, 3), "finite": bool(torch.isfinite(x).all())}
    elif step == "conv_chain_chunked":
        x = torch.randn(122, 1, 128, 100, device=dev, dtype=torch.bfloat16)
        ws = [(torch.randn(480, 1 if i == 0 else 480, 3, 3, device=dev, dtype=torch.bfloat16) * 0.05, torch.zeros(480, device=dev, dtype=torch.bfloat16)) for i in range(3)]
        torch.cuda.synchronize()
        t1 = time.perf_counter(); outs = []
        for chunk in x.split(a.chunksize, dim=0):
            y = chunk
            for w, b in ws:
                y = F.gelu(F.conv2d(y, w, b, stride=2, padding=1))
            outs.append(y)
        y = torch.cat(outs, 0); torch.cuda.synchronize()
        desc = {"out": list(y.shape), "chunksize": a.chunksize, "conv_wall_s": round(time.perf_counter() - t1, 3), "finite": bool(torch.isfinite(y).all())}
    elif step == "kerneldiag":
        # pin down WHICH elementwise kernel is broken on gfx1151 (int64 -> float32 -> ceil -> int64)
        fl = torch.tensor([12148], device=dev)
        cpu = torch.tensor([12148])
        d = {}
        def chk(name, gpu_t, cpu_t):
            g = gpu_t.detach().cpu(); c = cpu_t
            same = (g.dtype == c.dtype) and torch.equal(g, c)
            d[name] = {"gpu_dtype": str(g.dtype).replace("torch.", ""), "gpu": g.tolist(), "cpu_dtype": str(c.dtype).replace("torch.", ""), "cpu": c.tolist(), "equal": bool(same)}
            if not same:
                try:
                    import struct
                    gv = g.view(torch.int32).tolist() if g.dtype == torch.float32 else None
                    d[name]["gpu_raw_int32_bits"] = gv; d[name]["gpu_bits_as_float"] = [struct.unpack("f", struct.pack("i", b))[0] for b in gv] if gv else None
                except Exception as e:
                    d[name]["decode_err"] = str(e)[:100]
        chk("true_divide_int64", fl / 100, cpu / 100)
        chk("true_divide_int64_explicit_f32", fl.to(torch.float32) / 100, cpu.to(torch.float32) / 100)
        chk("to_float32", fl.to(torch.float32), cpu.to(torch.float32))
        chk("to_float64", fl.to(torch.float64), cpu.to(torch.float64))
        chk("ceil_f32", torch.ceil(torch.tensor([121.48], device=dev)), torch.ceil(torch.tensor([121.48])))
        chk("ceil_f64", torch.ceil(torch.tensor([121.48], device=dev, dtype=torch.float64)), torch.ceil(torch.tensor([121.48], dtype=torch.float64)))
        chk("long_from_f32", torch.tensor([122.0, 121.0, 7.9, 0.5], device=dev).long(), torch.tensor([122.0, 121.0, 7.9, 0.5]).long())
        chk("to_int64_from_f32", torch.tensor([122.0, 121.0, 7.9, 0.5], device=dev).to(torch.int64), torch.tensor([122.0, 121.0, 7.9, 0.5]).to(torch.int64))
        chk("int_from_f32", torch.tensor([122.0, 121.0, 7.9, 0.5], device=dev).int(), torch.tensor([122.0, 121.0, 7.9, 0.5]).int())
        chk("long_from_f64", torch.tensor([122.0, 121.0, 7.9], device=dev, dtype=torch.float64).long(), torch.tensor([122.0, 121.0, 7.9], dtype=torch.float64).long())
        chk("long_from_int32", torch.tensor([122, 121, 7], device=dev, dtype=torch.int32).long(), torch.tensor([122, 121, 7], dtype=torch.int32).long())
        chk("float32_from_int64_multi", torch.tensor([1, 2, 3, 12148, 100, 50], device=dev).to(torch.float32), torch.tensor([1, 2, 3, 12148, 100, 50]).to(torch.float32))
        chk("long_from_float32_multi", torch.tensor([1.5, 2.5, 3.0, 12148.0, 100.0], device=dev).long(), torch.tensor([1.5, 2.5, 3.0, 12148.0, 100.0]).long())
        chk("add_int64", fl + 99, cpu + 99)
        chk("floordiv_int64", (fl + 99) // 100, (cpu + 99) // 100)
        chk("mul_int64_f32_scalar", fl * 0.01, cpu * 0.01)
        chk("div_scalar_int", fl / 100, cpu / 100)
        chk("int_ceil_via_float", torch.ceil((fl + 99).to(torch.float32) / 100).long(), torch.ceil((cpu + 99).to(torch.float32) / 100).long())
        chk("round_f32", torch.tensor([121.48, 121.5, 0.5, 1.5], device=dev).round(), torch.tensor([121.48, 121.5, 0.5, 1.5]).round())
        chk("floor_f32", torch.floor(torch.tensor([121.48, 121.5], device=dev)), torch.floor(torch.tensor([121.48, 121.5])))
        chk("argmax_int64", torch.tensor([5, 9, 3], device=dev).argmax(), torch.tensor([5, 9, 3]).argmax())
        chk("cumsum_int64", torch.tensor([1, 2, 3], device=dev).cumsum(0), torch.tensor([1, 2, 3]).cumsum(0))
        chk("arange_f32", torch.arange(3, device=dev, dtype=torch.float32), torch.arange(3, dtype=torch.float32))
        chk("sum_int64_to_f32", torch.tensor([1, 2, 3], device=dev).sum(dtype=torch.float32), torch.tensor([1, 2, 3]).sum(dtype=torch.float32))
        desc = {"kernel_diag": d, "broken": sorted(k for k, v in d.items() if not v["equal"])}
        torch.cuda.synchronize()
    elif step == "castmatrix":
        # exhaustive dtype-cast fidelity matrix on this GPU: for every (src,dst) pair x vector length,
        # cast on GPU and compare BIT-EXACT against the same cast on CPU. Also device-copy fidelity.
        import struct
        dts = {"f32": torch.float32, "f64": torch.float64, "bf16": torch.bfloat16, "f16": torch.float16, "i64": torch.int64, "i32": torch.int32, "i16": torch.int16, "u8": torch.uint8, "bool": torch.bool}
        lens = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 257, 1000, 4097, 16384]
        def make(dt, n):
            if dt in (torch.float32, torch.float64, torch.bfloat16, torch.float16):
                base = torch.arange(n, dtype=torch.float64) * 0.37 + 0.5
                return base.to(dt)
            if dt is torch.bool: return (torch.arange(n) % 3 == 0)
            return (torch.arange(n, dtype=torch.int64) * 7 + 1).to(dt)
        res = {"pairs": {}, "device_copy": {}, "lens": lens}
        broken_pairs = []
        for sn, sdt in dts.items():
            for dn, ddt in dts.items():
                if sn == dn: continue
                bad_lens = []
                for n in lens:
                    x = make(sdt, n)
                    try: ref = x.to(ddt)
                    except Exception: ref = None
                    if ref is None: continue
                    g = x.to(dev).to(ddt).cpu()
                    ok = (g.dtype == ref.dtype) and torch.equal(g, ref)
                    if not ok: bad_lens.append(n)
                if bad_lens:
                    res["pairs"][f"{sn}->{dn}"] = {"bad_lengths": bad_lens, "n_bad": len(bad_lens), "n_tested": len(lens)}
                    broken_pairs.append(f"{sn}->{dn}")
        for sn, sdt in dts.items():
            bad = []
            for n in lens:
                x = make(sdt, n); g = x.to(dev).cpu()
                if not torch.equal(g, x): bad.append(n)
            res["device_copy"][sn] = {"bad_lengths": bad, "ok": not bad}
        # promoted arithmetic (what the MoE forward actually does): bf16 * f32, f32 -> bf16 after softmax dtype
        x = make(torch.bfloat16, 100); w = make(torch.float32, 100)
        ref_prom = (x.float() * w).to(torch.bfloat16)
        g_prom = (x.to(dev) * w.to(dev)).to(torch.bfloat16).cpu()
        res["promoted_bf16_times_f32_to_bf16_equal"] = bool(torch.equal(g_prom, ref_prom))
        sm_ref = torch.softmax(make(torch.bfloat16, 1000).float(), dim=0).to(torch.bfloat16)
        sm_g = torch.softmax(make(torch.bfloat16, 1000).to(dev), dim=0, dtype=torch.float32).to(torch.bfloat16).cpu()
        res["softmax_bf16_dtype_f32_to_bf16_equal"] = bool(torch.equal(sm_g, sm_ref))
        sm_g2 = torch.softmax(make(torch.bfloat16, 1000).to(dev), dim=0).cpu()
        sm_ref2 = torch.softmax(make(torch.bfloat16, 1000), dim=0)
        res["softmax_bf16_native_equal"] = bool(torch.equal(sm_g2, sm_ref2))
        ln_cpu = torch.nn.LayerNorm(1000); ln_dev = torch.nn.LayerNorm(1000)
        ln_dev.load_state_dict(ln_cpu.state_dict()); ln_dev = ln_dev.to(dev, torch.bfloat16); ln_cpu = ln_cpu.to(torch.bfloat16)
        xx = make(torch.bfloat16, 1000).unsqueeze(0)
        res["layernorm_bf16_equal"] = bool(torch.equal(ln_dev(xx.to(dev)).cpu(), ln_cpu(xx)))
        # int64 -> f32 via .float() in the sizes the model uses (position ids)
        pos = torch.arange(4097, dtype=torch.int64)
        res["arange_int64_float_equal"] = bool(torch.equal(pos.to(dev).float().cpu(), pos.float()))
        res["broken_pairs"] = broken_pairs
        desc = {"cast_matrix": res}
        torch.cuda.synchronize()
    elif step == "castworkaround":
        # candidate WORKING paths for the broken int<->float casts, verified bit-exact vs CPU over lengths/shapes
        lens = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 257, 1000, 4097, 16384]
        shapes = [(n,) for n in lens] + [(3, 1, 4097), (2, 3, 128), (1, 2078), (12148,)]
        def mkint(shape): return (torch.arange(int(np.prod(shape)), dtype=torch.int64).reshape(shape) * 3 + 1)
        def mkf(shape): return (torch.arange(int(np.prod(shape)), dtype=torch.float64).reshape(shape) * 0.37 + 0.5)
        def mkbool(shape): return (torch.arange(int(np.prod(shape))).reshape(shape) % 3 == 0)
        def trial(shape, make, ref_fn, gpu_fn):
            x = make(shape); ref = ref_fn(x); g = gpu_fn(x.to(dev)).cpu()
            return (g.dtype == ref.dtype) and torch.equal(g, ref)
        R = {}
        for cname, fn in [("int64_mul_1.0", lambda t: t * 1.0), ("int64_add_0.0", lambda t: t + 0.0), ("int64_add_zerof32", lambda t: t + torch.zeros_like(t, dtype=torch.float32)),
                          ("int64_to_f32_native", lambda t: t.to(torch.float32)), ("int64_float_native", lambda t: t.float()), ("int64_to_bf16_f32", lambda t: t.to(torch.bfloat16).float()),
                          ("int64_cpu_roundtrip", lambda t: t.cpu().to(torch.float32).to(dev)), ("int64_div_1.0", lambda t: t / 1.0), ("int64_mul_ones_f32", lambda t: t * torch.ones_like(t, dtype=torch.float32))]:
            bad = [sh for sh in shapes if not trial(sh, mkint, lambda x: x.to(torch.float32), fn)]
            R[cname] = {"bad_shapes": bad, "ok": not bad}
        for cname, fn in [("bool_mul_1.0", lambda t: t * 1.0), ("bool_add_0.0", lambda t: t + 0.0), ("bool_to_f32_native", lambda t: t.to(torch.float32)), ("bool_where", lambda t: torch.where(t, 1.0, 0.0))]:
            bad = [sh for sh in shapes if not trial(sh, mkbool, lambda x: x.to(torch.float32), fn)]
            R[cname] = {"bad_shapes": bad, "ok": not bad}
        for cname, fn in [("f32_long_native", lambda t: t.long()), ("f32_to_int64_native", lambda t: t.to(torch.int64)),
                          ("f32_cpu_roundtrip", lambda t: t.cpu().long().to(dev))]:
            bad = []
            for sh in shapes:
                x = mkf(sh) * 100
                ref = x.long()
                try: g = fn(x.to(dev)).cpu()
                except Exception as e: bad.append((sh, str(e)[:40])); continue
                if not ((g.dtype == ref.dtype) and torch.equal(g, ref)): bad.append(sh)
            R[cname] = {"bad_shapes": bad[:6], "ok": not bad}
        L = torch.tensor([12148, 12149, 12100, 1, 99, 100, 36000, 36001], dtype=torch.int64)
        ref = torch.ceil(L.to(torch.float32) / 100).long()
        g = ((L.to(dev) + 99) // 100).cpu()
        R["int_ceil_div"] = {"gpu": g.tolist(), "cpu_ref": ref.tolist(), "ok": bool(torch.equal(g, ref))}
        sys.path[:0] = ["/root/yue2-q3o-16q/wsb_eval_rocm", "/root/yue2-q3o-16q/wsb_eval_rocm/src", "/root/yue2-q3o-16q/wsb_eval_rocm/vendor"]
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeThinkerTextRotaryEmbedding
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeTextConfig
        import transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe as M
        cfg = json.load(open("/root/yue2-q3o-16q/model/config.json"))["thinker_config"]["text_config"]
        tc = Qwen3OmniMoeTextConfig(**cfg)
        rot_cpu = Qwen3OmniMoeThinkerTextRotaryEmbedding(tc)
        pos = torch.stack([torch.arange(2078), torch.arange(2078), torch.arange(2078)]).unsqueeze(1)
        x = torch.randn(1, 2078, 2048, dtype=torch.bfloat16)
        cos_c, sin_c = rot_cpu(x, pos)
        rot_gpu = Qwen3OmniMoeThinkerTextRotaryEmbedding(tc).to(dev)
        xg, pg = x.to(dev), pos.to(dev)
        cos_g, sin_g = rot_gpu(xg, pg)
        R["rotary_native_gpu_vs_cpu"] = {"cos_equal": bool(torch.equal(cos_g.cpu(), cos_c)), "sin_equal": bool(torch.equal(sin_g.cpu(), sin_c)),
                                         "cos_max_abs_diff": float((cos_g.float().cpu() - cos_c.float()).abs().max()), "cos_cpu_sample": cos_c.flatten()[:4].tolist(), "cos_gpu_sample": cos_g.flatten()[:4].tolist()}
        _orig_float = torch.Tensor.float
        def _shim_float(self):
            if self.dtype in (torch.int64, torch.int32, torch.bool) and self.is_cuda:
                return self * 1.0
            return _orig_float(self)
        torch.Tensor.float = _shim_float
        try:
            cos_s, sin_s = rot_gpu(xg, pg)
            R["rotary_shim_gpu_vs_cpu"] = {"cos_equal": bool(torch.equal(cos_s.cpu(), cos_c)), "sin_equal": bool(torch.equal(sin_s.cpu(), sin_c)),
                                           "cos_max_abs_diff": float((cos_s.float().cpu() - cos_c.float()).abs().max()), "cos_shim_sample": cos_s.flatten()[:4].tolist()}
        finally:
            torch.Tensor.float = _orig_float
        desc = {"cast_workaround": R}
        torch.cuda.synchronize()
    elif step == "sdpa_full":
        q = torch.randn(1, 20, 1579, 64, device=dev, dtype=torch.bfloat16); k, v = q.clone(), q.clone()
        torch.cuda.synchronize(); t1 = time.perf_counter()
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False); torch.cuda.synchronize()
        desc = {"out": list(y.shape), "wall_s": round(time.perf_counter() - t1, 3), "finite": bool(torch.isfinite(y).all()), "can_flash": bool(torch.backends.cuda.can_use_flash_attention(q, k, v, False))}
    elif step == "linear_ffn":
        x = torch.randn(1579, 1280, device=dev, dtype=torch.bfloat16); w = torch.randn(5120, 1280, device=dev, dtype=torch.bfloat16) * 0.03
        torch.cuda.synchronize(); t1 = time.perf_counter(); y = F.gelu(F.linear(x, w)); torch.cuda.synchronize()
        desc = {"out": list(y.shape), "wall_s": round(time.perf_counter() - t1, 3), "finite": bool(torch.isfinite(y).all())}
    else:
        raise SystemExit(f"unknown step {step}")
    h1 = host_mem()
    res = {"step": step, "state": "OK", "wall_s": round(time.perf_counter() - t0, 3), "torch_alloc_bytes": int(torch.cuda.memory_allocated()), "torch_peak_bytes": int(torch.cuda.max_memory_allocated()),
           "rss_anon_delta_mib": round((h1["RssAnon_kB"] - h0["RssAnon_kB"]) / 1024, 1), "host_after": h1,
           "miopen_find_mode": os.environ.get("MIOPEN_FIND_MODE"), "cudnn_enabled": torch.backends.cudnn.enabled, "desc": desc,
           "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    faulthandler.cancel_dump_traceback_later()
    (out / f"STEP_{a.step}_cs{a.chunksize}.json").write_text(json.dumps(res, indent=1))
    (out / f"STEP_{a.step}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
