#!/usr/bin/env python3
"""Isolated REAL audio-tower probe for the 8060S Q3O judge (observation only; never scores).

Purpose: root-cause the host-memory blow-up / stall that happens inside
`Qwen3OmniMoeAudioEncoder` during the first `generate()` of the 30B thinker, WITHOUT loading the
30B model. Only the frozen `thinker.audio_tower.*` BF16 weights are loaded (selectively, straight
from the safetensors index; the rest of the checkpoint is never touched), through the official
`Qwen3OmniMoeAudioEncoder` class, and driven with the exact frozen WildSongBench input path
(`PaperQ3OScorer` -> `LocalVllmQwenJudge._build_audio_input` -> `process_mm_info` ->
`HfGenerateEngine.generate` preprocessing: pad_to_hop_length + Qwen3OmniMoeProcessor(truncation=False)
-> `get_audio_features` slicing).

Sub-commands
  tower   load the isolated tower, run one real song through it, record per-operator
          entry/exit/peak (shapes, dtype, device, wall time, GPU alloc/reserved/peak, RssAnon, VmRSS,
          VmSwap, WSL MemAvailable) into STAGES.jsonl (fsync'ed per event), the CSV evidence files,
          and the audio embedding (safetensors, LOCAL ONLY).
  sdpa    isolated SDPA backend matrix on the recorded real q/k/v shape (forced backend per run,
          actual kernel names via profiler) -> SDPA_BACKEND_MATRIX.json.

Stage markers are written by this process; q3o_mem_watchdog.py (separate process) samples memory
and kills this worker before the host thrashes. The LAST entered-but-not-exited operator is always
on disk (LAST_OPEN_OPERATOR.json is rewritten by the watchdog on every sample)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import signal
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

GIB = 2**30
MIB = 2**20
MODEL_REVISION = "26291f793822fb6be9555850f06dfe95f2d7e695"
PREFIX = "thinker.audio_tower."


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def host_mem() -> dict:
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                k = line.split(":", 1)[0]
                if k in ("VmRSS", "VmHWM", "VmSwap", "RssAnon", "RssFile", "RssShmem"):
                    out[k + "_kB"] = int(line.split()[1])
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(("MemAvailable", "SwapFree", "MemTotal")):
                    k, v = line.split(":", 1)
                    out["wsl_" + k + "_kB"] = int(v.split()[0])
    except OSError:
        pass
    return out


# --------------------------------------------------------------------------- #
# stage journal (fsync per event) + operator tracker
# --------------------------------------------------------------------------- #
class StageJournal:
    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "a", encoding="utf-8")
        self.t0 = time.time()
        self.depth = 0

    def write(self, ev: dict):
        ev = {"ts": utcnow(), "elapsed_s": round(time.time() - self.t0, 3), **ev}
        self.f.write(json.dumps(ev, default=str) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        try:
            self.f.close()
        except OSError:
            pass


class OpTracker:
    """enter()/exit() around one named operator; records shapes, time, GPU + host memory."""

    def __init__(self, journal: StageJournal, sync: bool = True, max_detail_calls: int = 2):
        self.j = journal
        self.sync = sync
        self.calls: dict[str, int] = {}
        self.records: list[dict] = []
        self.max_detail_calls = max_detail_calls

    def _shapes(self, x):
        if isinstance(x, (tuple, list)):
            return [self._shapes(v) for v in x]
        if hasattr(x, "shape"):
            return {"shape": list(x.shape), "dtype": str(x.dtype).replace("torch.", ""), "device": str(x.device)}
        return type(x).__name__

    def enter(self, op: str, inputs=None, detail: str = ""):
        import torch
        n = self.calls.get(op, 0) + 1
        self.calls[op] = n
        # NO synchronize before the marker: a stuck GPU call must never hide which operator is open.
        # (the previous operator's exit already synced; exit() measures the wall time)
        if n <= self.max_detail_calls:
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:  # noqa: BLE001
                pass
        rec = {"ev": "enter", "op": op, "call": n, "depth": self.j.depth, "detail": detail,
               "inputs": self._shapes(inputs) if n <= self.max_detail_calls else None,
               "alloc": int(torch.cuda.memory_allocated()), "reserved": int(torch.cuda.memory_reserved()), **host_mem()}
        self.j.depth += 1
        self.j.write(rec)
        return {"op": op, "call": n, "t": time.perf_counter(), "alloc": rec["alloc"], "reserved": rec["reserved"], "host": {k: v for k, v in rec.items() if k.endswith("_kB")}}

    def exit(self, st: dict, outputs=None, detail_out: str = ""):
        import torch
        if self.sync:
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
        n = st["call"]
        h = host_mem()
        rec = {"ev": "exit", "op": st["op"], "call": n, "depth": self.j.depth - 1,
               "outputs": self._shapes(outputs) if n <= self.max_detail_calls else None,
               "wall_s": round(time.perf_counter() - st["t"], 4),
               "alloc": int(torch.cuda.memory_allocated()), "reserved": int(torch.cuda.memory_reserved()),
               "peak": int(torch.cuda.max_memory_allocated()), "in": st["inputs"] if "inputs" in st else None, **h}
        self.j.depth -= 1
        self.j.write(rec)
        self.records.append({"op": st["op"], "call": n, "wall_s": rec["wall_s"],
                             "alloc_entry_bytes": st["alloc"], "alloc_exit_bytes": rec["alloc"],
                             "reserved_entry_bytes": st["reserved"], "reserved_exit_bytes": rec["reserved"],
                             "peak_alloc_bytes": rec["peak"], "peak_delta_over_entry_bytes": rec["peak"] - st["alloc"],
                             **{f"{k}_entry": v for k, v in st["host"].items()}, **{f"{k}_exit": v for k, v in h.items() if k.endswith("_kB")}})
        return rec


# --------------------------------------------------------------------------- #
# selective audio-tower load (safetensors index; nothing else is read)
# --------------------------------------------------------------------------- #
def load_audio_tower(model_dir: Path, device: str = "cuda", attn_implementation: str = "sdpa") -> dict:
    import torch
    from safetensors import safe_open
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    keys = sorted(k for k in index if k.startswith(PREFIX))
    assert keys, "no thinker.audio_tower.* tensors in the safetensors index"
    shards: dict[str, list[str]] = {}
    for k in keys:
        shards.setdefault(index[k], []).append(k)
    handles, sd, origins, nbytes = {}, {}, {}, 0
    for shard, ks in shards.items():
        handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
        for k in ks:
            t = handles[shard].get_tensor(k)
            sd[k[len(PREFIX):]] = t
            origins[k] = {"shard": shard, "dtype": str(t.dtype).replace("torch.", ""), "shape": list(t.shape), "bytes": t.numel() * t.element_size()}
            nbytes += t.numel() * t.element_size()
    full = json.loads((model_dir / "config.json").read_text())
    cfg = Qwen3OmniMoeAudioEncoderConfig(**full["thinker_config"]["audio_config"])
    cfg._attn_implementation = attn_implementation
    t0 = time.perf_counter()
    tower = Qwen3OmniMoeAudioEncoder(cfg)
    init_s = time.perf_counter() - t0
    # key census BEFORE loading: every parameter/buffer the module expects must be in the shards with the
    # same shape (the fresh module is float32 by default; dtype is converted by .to(bfloat16) below and
    # then every tensor is re-compared byte-for-byte against the shard)
    expected = {k: list(v.shape) for k, v in tower.state_dict().items()}
    got = {k: origins[PREFIX + k]["shape"] for k in sd}
    missing = sorted(set(expected) - set(got)); unexpected = sorted(set(got) - set(expected))
    mismatched = sorted(k for k in set(expected) & set(got) if expected[k] != got[k])
    assert not missing and not unexpected and not mismatched, (missing[:5], unexpected[:5], mismatched[:5])
    non_persistent = sorted(n for n, _ in tower.named_buffers() if n not in tower.state_dict())
    missing_keys = tower.load_state_dict(sd, strict=True)
    assert not missing_keys.missing_keys and not missing_keys.unexpected_keys, missing_keys
    del sd
    tower = tower.to(device=device, dtype=torch.bfloat16)
    tower.eval()
    tower.requires_grad_(False)
    # byte-identity proof: each loaded parameter must equal the shard bytes (compare raw bytes via sha of a few + full equal)
    verified_equal = 0
    for shard, ks in shards.items():
        for k in ks:
            short = k[len(PREFIX):]
            p = dict(tower.named_parameters())[short] if short in dict(tower.named_parameters()) else dict(tower.named_buffers())[short]
            src = handles[shard].get_tensor(k).to(device)
            verified_equal += int(torch.equal(p.detach(), src))
            del src
    # weight fingerprint (sha256 over the concatenated raw bytes in key order, from the shards)
    h = hashlib.sha256()
    for shard, ks in shards.items():
        for k in sorted(ks):
            h.update(handles[shard].get_tensor(k).contiguous().view(torch.uint8).cpu().numpy().tobytes())
    groups: dict[str, int] = {}
    for k, o in origins.items():
        g = re.sub(r"\.\d+\.", ".N.", k[len(PREFIX):]).rsplit(".", 1)[0]
        groups[g] = groups.get(g, 0) + o["bytes"]
    n_params = sum(p.numel() for p in tower.parameters())
    receipt = {
        "schema": "yue2-v16q-audio-tower-load-receipt/1", "recorded_utc": utcnow(),
        "model_dir": str(model_dir), "model_revision": MODEL_REVISION,
        "load_method": "selective: safetensors index -> thinker.audio_tower.* only (full model never instantiated)",
        "class": "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe.Qwen3OmniMoeAudioEncoder",
        "config_source": "config.json:thinker_config.audio_config", "attn_implementation": attn_implementation,
        "n_tensors": len(keys), "total_bytes": nbytes, "total_gib": round(nbytes / GIB, 4), "n_params": n_params,
        "shards": {s: len(ks) for s, ks in shards.items()}, "dtypes": sorted({o["dtype"] for o in origins.values()}),
        "all_bfloat16": all(o["dtype"] == "bfloat16" for o in origins.values()),
        "state_dict_keys_match_exactly": True, "non_persistent_buffers": non_persistent,
        "params_byte_equal_to_shard": f"{verified_equal}/{len(keys)}",
        "weights_sha256_in_key_order": h.hexdigest(),
        "per_group_bytes": dict(sorted(groups.items())),
        "conv": {n: origins[PREFIX + n + ".weight"]["shape"] for n in ("conv2d1", "conv2d2", "conv2d3")},
        "conv_out": origins[PREFIX + "conv_out.weight"]["shape"], "n_encoder_layers": cfg.encoder_layers,
        "d_model": cfg.d_model, "n_window": cfg.n_window, "n_window_infer": cfg.n_window_infer, "conv_chunksize": cfg.conv_chunksize,
        "cpu_init_seconds": round(init_s, 2), "device": device, "dtype_after_move": str(next(tower.parameters()).dtype),
    }
    return {"tower": tower, "receipt": receipt, "origins": origins, "cfg": cfg}


# --------------------------------------------------------------------------- #
# frozen WildSongBench input path (verbatim) with a processor-only judge stub
# --------------------------------------------------------------------------- #
def build_frozen_input(root: Path, row: dict, journal=None) -> dict:
    sys.path[:0] = [str(root), str(root / "src"), str(root / "vendor")]
    os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
    os.environ.setdefault("WSB_ROCM_TORCH_OVERRIDE", "1")
    import importlib
    ofj = importlib.import_module("eval_control.open_format_judge")
    original = ofj.LocalVllmQwenJudge
    from eval_control.open_format_judge import LocalVllmConfig, OpenEvalItem, _active_dimensions, render_score_prompt, _user_text

    class ProcessorOnlyJudge:
        """Frozen LocalVllmQwenJudge with ONLY the processor (no vLLM, no 30B model); _build_audio_input inherited verbatim."""
        _build_audio_input = original._build_audio_input
        _build_text_input = original._build_text_input

        def __init__(self, config):
            self.config = config
            from qwen_omni_utils import process_mm_info
            from transformers import Qwen3OmniMoeProcessor
            self._process_mm_info = process_mm_info
            self.processor = Qwen3OmniMoeProcessor.from_pretrained(config.model_path)
            # the frozen PaperQ3OScorer.__init__ wraps judge.llm.generate for its raw_decode capture; the
            # isolated tower never generates, so this is a no-op stand-in (no model behind it)
            import types
            self.llm = types.SimpleNamespace(generate=lambda *args, **kw: None, last_metrics={})

    ofj.LocalVllmQwenJudge = ProcessorOnlyJudge
    from wsb_q3o import PaperQ3OScorer
    config = json.loads((root / "configs/evaluation.json").read_text())
    scorer = PaperQ3OScorer(root, config)
    judge = scorer.judge
    t = row["target"]
    item = OpenEvalItem(sample_id=row["clip_id"], generation_id=row["id"], model="YuE2", audio_path=row["audio_path"],
                        prompt=t["control_prompt"], tags_full=t["tags_full"], genre_raw=t["genre_raw"], title=t["title"], lang=row["control_lang"])
    pair = (row["prompt_index"], row["candidate_index"])
    weight = {"judgement": json.loads(json.dumps(scorer.weights[pair]["weight_judgement"]))}
    system_prompt = render_score_prompt(scorer.audio_prompt, _active_dimensions(weight))
    t0 = time.perf_counter()
    inp = judge._build_audio_input(system_prompt, _user_text(item), Path(row["audio_path"]))
    decode_s = time.perf_counter() - t0
    return {"inp": inp, "processor": judge.processor, "system_prompt": system_prompt, "user_text": _user_text(item), "decode_seconds": round(decode_s, 3)}


def engine_preprocess(inp: dict, processor, journal) -> dict:
    """Verbatim HfGenerateEngine.generate preprocessing (frozen v15 lines: pad_to_hop_length + processor)."""
    import numpy as np
    import q3o_rocm_engine_v15 as frozen
    audios = (inp.get("multi_modal_data") or {}).get("audio")
    proc_kwargs = dict(text=[inp["prompt"]], return_tensors="pt", truncation=False)
    packed, input_samples, raw_shapes = [], 0, []
    for a in audios:
        arr = np.asarray(a[0] if isinstance(a, (tuple, list)) else a, dtype=np.float32)
        raw_shapes.append(list(arr.shape))
        input_samples += int(arr.size)
        packed.append(frozen.pad_to_hop_length(arr, processor.feature_extractor.hop_length))
    proc_kwargs["audio"] = packed
    t0 = time.perf_counter()
    batch = processor(**proc_kwargs)
    return {"batch": batch, "input_samples": input_samples, "raw_audio_shapes": raw_shapes, "processor_seconds": round(time.perf_counter() - t0, 3)}


# --------------------------------------------------------------------------- #
# tower sub-command
# --------------------------------------------------------------------------- #
def tower_main(a) -> int:
    import torch
    import torch.nn.functional as F
    import torch.nn as nn
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
    root = Path(a.wsb_root).resolve()
    model_dir = Path(a.model_dir) if a.model_dir else root / json.loads((root / "configs/evaluation_assets.json").read_text())["models"]["q3o"]["path"]
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    stages = out / "STAGES.jsonl"
    if stages.exists():
        stages.unlink()
    J = StageJournal(stages)
    T = OpTracker(J, sync=not a.no_sync)
    # periodic Python-stack dump to stderr (faulthandler runs from a watchdog thread, so it fires even
    # while the main thread is blocked inside a GPU/HIP call): names the exact hanging line.
    import faulthandler
    fh_path = out / "worker_faulthandler.log"
    fh_file = open(fh_path, "a")
    faulthandler.enable(file=fh_file)
    if a.faulthandler_s > 0:
        faulthandler.dump_traceback_later(a.faulthandler_s, repeat=True, file=fh_file, exit=False)
    def _sig_dump(signum, frame):
        J.write({"ev": "signal", "op": "worker", "signal": signum, **host_mem()})
        faulthandler.dump_traceback(file=fh_file, all_threads=True)
        fh_file.flush(); os.fsync(fh_file.fileno())
        J.close()
        os._exit(128 + signum)
    signal.signal(signal.SIGTERM, _sig_dump); signal.signal(signal.SIGINT, _sig_dump)
    J.write({"ev": "meta", "op": "start", "pid": os.getpid(), "argv": sys.argv[1:], "torch": torch.__version__, "hip": torch.version.hip,
             "gpu": torch.cuda.get_device_name(0), "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
             "miopen_find_mode": os.environ.get("MIOPEN_FIND_MODE"), "cudnn_enabled": torch.backends.cudnn.enabled, **host_mem()})
    result = {"schema": "yue2-v16q-audio-tower-probe/1", "slot": a.slot, "recorded_utc": utcnow(), "steps": []}
    try:
        # ---- 0. gfx1151 cast-kernel fix (bit-exact self-test, fail-closed) ----
        if not a.no_cast_fix:
            import q3o_gfx1151_castfix as castfix
            st0 = T.enter("castfix.install")
            cfr = castfix.install(str(out / "GFX1151_CAST_FIX_RECEIPT.json"))
            T.exit(st0)
            result["cast_fix"] = {k: cfr[k] for k in ("installed", "self_test_all_ok" if "self_test_all_ok" in cfr else "self_test")} if "self_test" in cfr else cfr
            J.write({"ev": "meta", "op": "cast_fix_installed", "installed": cfr.get("installed"), "all_ok": (cfr.get("self_test") or {}).get("all_ok")})
        # ---- 1. isolated load ----
        st = T.enter("load.audio_tower")
        loaded = load_audio_tower(model_dir, "cuda", a.attn_impl)
        tower, cfg = loaded["tower"], loaded["cfg"]
        tower.conv_chunksize = a.conv_chunksize
        if a.log_miopen_level is not None:
            os.environ["MIOPEN_LOG_LEVEL"] = str(a.log_miopen_level)
        T.exit(st, detail_out=f"{loaded['receipt']['total_gib']} GiB")
        (out / "AUDIO_TOWER_LOAD_RECEIPT.json").write_text(json.dumps({**loaded["receipt"], "conv_chunksize_effective": a.conv_chunksize}, indent=1))
        J.write({"ev": "meta", "op": "audio_tower_loaded", "alloc": int(torch.cuda.memory_allocated()), "reserved": int(torch.cuda.memory_reserved()), **host_mem()})
        result["load_receipt"] = {k: loaded["receipt"][k] for k in ("n_tensors", "total_gib", "params_byte_equal_to_shard", "weights_sha256_in_key_order", "state_dict_keys_match_exactly")}
        result["conv_chunksize_effective"] = a.conv_chunksize

        # ---- 2. frozen input path ----
        rows = [json.loads(l) for l in Path(a.manifest).read_text().splitlines() if l.strip()]
        m = re.fullmatch(r"B_p(\d+)_c(\d+)", a.slot)
        row = next(r for r in rows if int(r["prompt_index"]) == int(m.group(1)) and int(r["candidate_index"]) == int(m.group(2)))
        audio_path = Path(row["audio_path"])
        sha = hashlib.sha256(audio_path.read_bytes()).hexdigest()
        assert sha == row["audio_sha256"], f"audio hash mismatch for {row['id']}"
        st = T.enter("input.audio_decode_frozen_path")
        fi = build_frozen_input(root, row)
        T.exit(st, detail_out=f"decode {fi['decode_seconds']}s")
        st = T.enter("input.audio_preprocess_frozen_path")
        pp = engine_preprocess(fi["inp"], fi["processor"], J)
        batch = pp["batch"]
        T.exit(st)
        result["input"] = {"id": row["id"], "slot_id": a.slot, "seed": row["seed"], "lang": row["lang"], "audio_path": str(audio_path),
                           "audio_sha256_mp3": sha, "raw_audio_shapes": pp["raw_audio_shapes"], "input_samples": pp["input_samples"],
                           "input_audio_seconds": round(pp["input_samples"] / 16000, 3), "padded_samples": int(sum(x[-1] for x in pp["raw_audio_shapes"]) if pp["raw_audio_shapes"] else 0),
                           "input_features_shape": list(batch["input_features"].shape), "input_features_dtype": str(batch["input_features"].dtype),
                           "feature_attention_mask_sum": int(batch["feature_attention_mask"].sum()),
                           "feature_attention_mask_shape": list(batch["feature_attention_mask"].shape),
                           "prompt_tokens": int(batch["input_ids"].shape[-1]), "batch_keys": {k: (list(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in batch.items()},
                           "batch_devices": {k: str(v.device) for k, v in batch.items() if hasattr(v, "device")},
                           "frozen_decode_seconds": fi["decode_seconds"], "processor_seconds": pp["processor_seconds"]}
        # get_audio_features semantics (frozen lines 1915-1917), with explicit device placement
        fam = batch["feature_attention_mask"]
        input_features = batch["input_features"]
        audio_feature_lengths = torch.sum(fam, dim=1)
        input_features = input_features.permute(0, 2, 1)[fam.bool()].permute(1, 0)
        st = T.enter("input.to_device")
        input_features = input_features.to("cuda", dtype=torch.bfloat16)  # frozen: input_features.to(audio_tower.dtype) + model device
        feature_lens = audio_feature_lengths.to("cuda")
        T.exit(st, outputs=(input_features, feature_lens))
        result["tower_input"] = {"input_features_shape": list(input_features.shape), "dtype": str(input_features.dtype), "device": str(input_features.device),
                                 "feature_lens": feature_lens.tolist(), "device_of_feature_lens": str(feature_lens.device)}
        result["placement_note"] = {"input_ids_device": str(batch["input_ids"].device), "attention_mask_device": str(batch.get("attention_mask").device) if batch.get("attention_mask") is not None else None,
                                    "note": "input_ids/attention_mask are NOT consumed by the isolated tower (thinker-only tensors); they stay on CPU exactly as the frozen engine passes them to generate(). "
                                            "input_features + feature_lens (the only tensors the tower reads) are placed on the tower device explicitly."}

        # ---- 3. instrument (module hooks + functional wrappers) ----
        saved: dict[str, torch.Tensor] = {}
        sdpa_calls: list[dict] = []
        gelu_calls: list[dict] = []
        pad_calls: list[dict] = []

        def save_once(name, t):
            if a.save_intermediates and name not in saved:
                saved[name] = t.detach().to("cpu", torch.bfloat16).clone()

        def pre_hook(name, save_as=None):
            def h(mod, args, kwargs=None):
                try:
                    x = args[0] if args else (kwargs or {}).get("hidden_states")
                    st = T.enter(name, inputs=x)
                    if save_as is not None and x is not None and hasattr(x, "detach"):
                        save_once(save_as, x)
                    mod._q3o_st = st
                except Exception:  # noqa: BLE001 - instrumentation must never break the forward
                    J.write({"ev": "hook_error", "op": name, "where": "pre", "tb": traceback.format_exc()[-800:]})
            return h

        def post_hook(name):
            def h(mod, args, output):
                try:
                    st = getattr(mod, "_q3o_st", None)
                    if st is not None:
                        T.exit(st, outputs=output if not isinstance(output, tuple) else output[0])
                except Exception:  # noqa: BLE001
                    J.write({"ev": "hook_error", "op": name, "where": "post", "tb": traceback.format_exc()[-800:]})
            return h

        hooks = []
        for name, mod in [("conv2d1", tower.conv2d1), ("conv2d2", tower.conv2d2), ("conv2d3", tower.conv2d3), ("conv_out", tower.conv_out),
                          ("ln_post", tower.ln_post), ("proj1", tower.proj1), ("act.gelu_proj", tower.act), ("proj2", tower.proj2)]:
            save = {"conv2d1": "conv1_input", "conv2d2": "conv2_input", "conv2d3": "conv3_input"}.get(name)
            hooks.append(mod.register_forward_pre_hook(pre_hook(name, save), with_kwargs=True))
            hooks.append(mod.register_forward_hook(post_hook(name)))
        for i, layer in enumerate(tower.layers):
            for sub, mod in [(f"layer{i:02d}", layer), (f"layer{i:02d}.self_attn_layer_norm", layer.self_attn_layer_norm), (f"layer{i:02d}.self_attn", layer.self_attn),
                             (f"layer{i:02d}.fc1", layer.fc1), (f"layer{i:02d}.activation_fn", layer.activation_fn), (f"layer{i:02d}.fc2", layer.fc2), (f"layer{i:02d}.final_layer_norm", layer.final_layer_norm)]:
                hooks.append(mod.register_forward_pre_hook(pre_hook(sub), with_kwargs=True))
                hooks.append(mod.register_forward_hook(post_hook(sub)))
        orig_gelu, orig_sdpa, orig_pad = F.gelu, F.scaled_dot_product_attention, nn.utils.rnn.pad_sequence

        def _can_flash(q, k, v):
            # signature differs across torch versions: query-only or (query, key, value)
            fn = getattr(torch.backends.cuda, "can_use_flash_attention", None)
            if fn is None:
                return None
            try:
                return bool(fn(q, k, v))
            except TypeError:
                try:
                    return bool(fn(q))
                except Exception:  # noqa: BLE001
                    return None

        def gelu_w(*args, **kw):
            st = T.enter("F.gelu", inputs=args[0] if args else None)
            y = orig_gelu(*args, **kw)
            T.exit(st, outputs=y)
            if len(gelu_calls) < 3:
                gelu_calls.append({"call": len(gelu_calls) + 1, "in": list(args[0].shape), "out": list(y.shape), "dtype": str(y.dtype)})
            return y

        def sdpa_w(q, k, v, *args, **kw):
            st = T.enter("F.scaled_dot_product_attention", inputs=(q, k, v), detail=f"attn_mask={kw.get('attn_mask') is not None} is_causal={kw.get('is_causal')} scale={kw.get('scale')}")
            y = orig_sdpa(q, k, v, *args, **kw)
            T.exit(st, outputs=y)
            if len(sdpa_calls) < 2:
                sdpa_calls.append({"call": len(sdpa_calls) + 1, "q": list(q.shape), "k": list(k.shape), "v": list(v.shape), "out": list(y.shape), "dtype": str(q.dtype),
                                   "attn_mask": kw.get("attn_mask") is not None, "is_causal": kw.get("is_causal"), "scale": kw.get("scale"),
                                   "can_use_flash": _can_flash(q, k, v),
                                   "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(), "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled()})
                if a.save_intermediates and "sdpa_qkv" not in saved:
                    saved["sdpa_qkv"] = (q.detach().cpu().clone(), k.detach().cpu().clone(), v.detach().cpu().clone(), float(kw.get("scale") or 0))
            return y

        def pad_w(*args, **kw):
            st = T.enter("pad_sequence", inputs=args[0][0] if args and hasattr(args[0], "__getitem__") and len(args[0]) else None, detail=f"n_seqs={len(args[0]) if args else '?'}")
            y = orig_pad(*args, **kw)
            T.exit(st, outputs=y)
            if len(pad_calls) < 3:
                pad_calls.append({"call": len(pad_calls) + 1, "n_seqs": len(args[0]), "seq_shape": list(args[0][0].shape), "out": list(y.shape)})
            return y

        F.gelu, F.scaled_dot_product_attention, nn.utils.rnn.pad_sequence = gelu_w, sdpa_w, pad_w
        try:
            # ---- 4. real forward ----
            for rep in range(1, a.repeat + 1):
                torch.cuda.reset_peak_memory_stats()
                st = T.enter(f"forward.audio_tower[rep{rep}]", inputs=input_features)
                try:
                    with torch.inference_mode():
                        res = tower(input_features, feature_lens=feature_lens)
                except BaseException as exc:  # noqa: BLE001
                    J.write({"ev": "exception", "op": f"forward.audio_tower[rep{rep}]", "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-3000:], **host_mem()})
                    raise
                emb = res.last_hidden_state
                rec = T.exit(st, outputs=emb)
                J.write({"ev": "meta", "op": f"forward_done[rep{rep}]", "embedding_shape": list(emb.shape), "embedding_dtype": str(emb.dtype),
                         "peak_alloc_bytes": int(torch.cuda.max_memory_allocated()), **host_mem()})
                result["steps"].append({"rep": rep, "wall_s": rec["wall_s"], "embedding_shape": list(emb.shape), "peak_alloc_gib": round(rec["peak"] / GIB, 3),
                                        "host_after": {k: round(v / MIB, 1) for k, v in host_mem().items()}})
                print(f"[tower] rep{rep}: wall={rec['wall_s']:.2f}s emb={list(emb.shape)} peak={rec['peak']/GIB:.3f}GiB RssAnon={host_mem().get('RssAnon_kB',0)/MIB:.2f}GiB", flush=True)
                if rep == a.repeat:
                    emb_cpu = emb.detach().to("cpu", torch.float32).clone()
                    emb_bf16 = emb.detach().cpu().clone()
        finally:
            F.gelu, F.scaled_dot_product_attention, nn.utils.rnn.pad_sequence = orig_gelu, orig_sdpa, orig_pad
            for h in hooks:
                h.remove()
        # ---- 4b. CPU bf16 reference (same official class, same weights, same input) ----
        if a.cpu_reference:
            st = T.enter("reference.cpu_bf16_forward")
            tower_cpu = Qwen3OmniMoeAudioEncoder(cfg)  # fresh module (hooks were on `tower`)
            tower_cpu.load_state_dict({k: v.detach().cpu() for k, v in tower.state_dict().items()}, strict=True)
            tower_cpu = tower_cpu.to("cpu", dtype=torch.bfloat16).eval(); tower_cpu.requires_grad_(False)
            tower_cpu.conv_chunksize = a.conv_chunksize
            with torch.inference_mode():
                res_c = tower_cpu(input_features.cpu(), feature_lens=feature_lens.cpu())
            emb_c = res_c.last_hidden_state
            rec = T.exit(st, outputs=emb_c)
            g = emb_cpu  # fp32 view of the GPU bf16 embedding
            c = emb_c.to(torch.float32)
            result["cpu_reference"] = {"shape": list(c.shape), "wall_s": rec["wall_s"], "gpu_shape": list(g.shape),
                                       "shape_equal": list(c.shape) == list(g.shape),
                                       "max_abs": float((g - c).abs().max()) if c.shape == g.shape else None,
                                       "mean_abs": float((g - c).abs().mean()) if c.shape == g.shape else None,
                                       "rel_l2": float((g - c).norm() / c.norm()) if c.shape == g.shape else None,
                                       "bit_equal_bf16": bool(torch.equal(emb_bf16, emb_c)) if c.shape == g.shape else None,
                                       "cosine": float((g.flatten() @ c.flatten()) / (g.norm() * c.norm())) if c.shape == g.shape else None,
                                       "cpu_abs_max": float(c.abs().max()), "cpu_std": float(c.std())}
            print(f"[tower] CPU bf16 reference: wall={rec['wall_s']:.1f}s max_abs={result['cpu_reference']['max_abs']:.4e} rel_l2={result['cpu_reference']['rel_l2']:.3e}", flush=True)
            del tower_cpu
        # ---- 5. evidence ----
        result["sdpa_first_calls"] = sdpa_calls
        result["gelu_first_calls"] = gelu_calls
        result["pad_sequence_first_calls"] = pad_calls
        result["embedding"] = {"shape": list(emb_bf16.shape), "dtype": str(emb_bf16.dtype), "n_frames": int(emb_bf16.shape[0]), "out_dim": int(emb_bf16.shape[1])}
        emb_sha = hashlib.sha256(emb_bf16.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        result["embedding"]["sha256_bf16_bytes"] = emb_sha
        result["embedding"]["abs_max"] = float(emb_cpu.abs().max()); result["embedding"]["mean"] = float(emb_cpu.mean()); result["embedding"]["std"] = float(emb_cpu.std())
        result["embedding"]["is_finite"] = bool(torch.isfinite(emb_cpu).all())
        if a.save_intermediates:
            from safetensors.torch import save_file
            to_save = {k: v for k, v in saved.items() if isinstance(v, torch.Tensor)}
            if "sdpa_qkv" in saved:
                q, k, v, _ = saved["sdpa_qkv"]
                to_save.update({"sdpa_q": q, "sdpa_k": k, "sdpa_v": v})
            to_save["audio_embedding_bf16"] = emb_bf16
            save_file(to_save, str(out / "AUDIO_TOWER_INTERMEDIATES_LOCAL_ONLY.safetensors"))
            result["intermediates_saved"] = {k: {"shape": list(t.shape), "dtype": str(t.dtype)} for k, t in to_save.items()}
        # SDPA scale
        if "sdpa_qkv" in saved:
            result["sdpa_scale"] = saved["sdpa_qkv"][3]
        # CSV evidence
        recs = T.records
        first = {}
        for r in recs:
            first.setdefault(r["op"], r)
        with open(out / "AUDIO_ENCODER_OPERATOR_MEMORY.csv", "w", newline="", encoding="utf-8") as f:
            cols = ["op", "call", "wall_s", "alloc_entry_bytes", "alloc_exit_bytes", "reserved_entry_bytes", "reserved_exit_bytes", "peak_alloc_bytes", "peak_delta_over_entry_bytes",
                    "VmRSS_kB_entry", "VmRSS_kB_exit", "RssAnon_kB_entry", "RssAnon_kB_exit", "VmSwap_kB_entry", "VmSwap_kB_exit", "wsl_MemAvailable_kB_entry", "wsl_MemAvailable_kB_exit"]
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(recs)
        # aggregate per op name (across calls) + shapes from the journal
        ent = {}
        for line in stages.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("ev") == "enter" and e.get("op") not in ent:
                ent[e["op"]] = e
        agg = {}
        for r in recs:
            d = agg.setdefault(r["op"], {"op": r["op"], "calls": 0, "wall_s_total": 0.0, "wall_s_max": 0.0, "peak_alloc_bytes_max": 0, "peak_delta_bytes_max": 0})
            d["calls"] += 1; d["wall_s_total"] += r["wall_s"]; d["wall_s_max"] = max(d["wall_s_max"], r["wall_s"]); d["peak_alloc_bytes_max"] = max(d["peak_alloc_bytes_max"], r["peak_alloc_bytes"]); d["peak_delta_bytes_max"] = max(d["peak_delta_bytes_max"], r["peak_delta_over_entry_bytes"])
        with open(out / "AUDIO_ENCODER_REAL_SHAPES.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["op", "input_shape", "input_dtype", "input_device", "output_shape", "output_dtype", "output_device", "calls", "wall_s_total", "wall_s_max_s", "peak_alloc_gib", "peak_delta_over_entry_gib"])
            exits = {}
            for line in stages.read_text().splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("ev") == "exit" and e.get("call") == 1:
                    exits[e["op"]] = e
            for op in ent:
                i, o, d = ent[op].get("inputs"), exits.get(op, {}).get("outputs"), agg.get(op, {})
                ii = i[0] if isinstance(i, list) and i else i
                oo = o[0] if isinstance(o, list) and o else o
                fmt = lambda s: (str(s.get("shape")) if isinstance(s, dict) else str(s))
                dt = lambda s: (s.get("dtype") if isinstance(s, dict) else "")
                dv = lambda s: (s.get("device") if isinstance(s, dict) else "")
                w.writerow([op, fmt(ii), dt(ii), dv(ii), fmt(oo), dt(oo), dv(oo), d.get("calls", 0), round(d.get("wall_s_total", 0), 4), round(d.get("wall_s_max", 0), 4),
                            round(d.get("peak_alloc_bytes_max", 0) / GIB, 4), round(d.get("peak_delta_bytes_max", 0) / GIB, 4)])
        # timeline CSV (one row per event)
        with open(out / "AUDIO_ENCODER_OPERATOR_TIMELINE.csv", "w", newline="", encoding="utf-8") as f:
            cols = ["ts", "elapsed_s", "ev", "op", "call", "depth", "wall_s", "alloc", "reserved", "peak", "VmRSS_kB", "RssAnon_kB", "VmSwap_kB", "wsl_MemAvailable_kB", "detail", "inputs", "outputs"]
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
            for line in stages.read_text().splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("ev") in ("enter", "exit"):
                    e["inputs"] = json.dumps(e.get("inputs"), default=str)[:200] if e.get("inputs") else ""
                    e["outputs"] = json.dumps(e.get("outputs"), default=str)[:200] if e.get("outputs") else ""
                    w.writerow(e)
        result["per_op_aggregate"] = list(agg.values())
        result["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 3)
        result["host_mem_final"] = host_mem()
        try:
            import q3o_gfx1151_castfix as _cf
            result["cast_fix_calls_during_probe"] = _cf.call_counts()
        except Exception:  # noqa: BLE001
            pass
        result["status"] = "OK"
    except BaseException as exc:  # noqa: BLE001 - evidence first, then re-raise
        result["status"] = f"EXCEPTION {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
        result["host_mem_at_exception"] = host_mem()
        (out / "AUDIO_TOWER_PROBE_RESULT.json").write_text(json.dumps(result, indent=1, default=str))
        J.write({"ev": "fatal", "op": "tower_probe", "error": result["status"]})
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        J.close()
    (out / "AUDIO_TOWER_PROBE_RESULT.json").write_text(json.dumps(result, indent=1, default=str))
    print("[tower] DONE", json.dumps({k: result.get(k) for k in ("status", "peak_alloc_gib", "embedding")}), flush=True)
    return 0


# --------------------------------------------------------------------------- #
# SDPA backend matrix on the real q/k/v shape
# --------------------------------------------------------------------------- #
def sdpa_main(a) -> int:
    import contextlib
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from torch.nn.attention import SDPBackend, sdpa_kernel
    src = Path(a.intermediates)
    d = load_file(str(src))
    q, k, v = d["sdpa_q"].to("cuda", torch.bfloat16), d["sdpa_k"].to("cuda", torch.bfloat16), d["sdpa_v"].to("cuda", torch.bfloat16)
    scale = float(json.loads(Path(a.result_json).read_text()).get("sdpa_scale") or (q.shape[-1] ** -0.5))
    out = {"schema": "yue2-v16q-sdpa-backend-matrix/1", "recorded_utc": utcnow(), "q": list(q.shape), "k": list(k.shape), "v": list(v.shape), "scale": scale,
           "dtype": "bfloat16", "attn_mask": None, "is_causal": False, "backends": []}
    # CPU fp64 reference
    ref = F.scaled_dot_product_attention(q.double().cpu(), k.double().cpu(), v.double().cpu(), scale=scale)
    runs = [("default_dispatch", None)] + [(b.name, [b]) for b in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION)]
    for name, allowed in runs:
        r = {"requested": name, "forced": allowed is not None}
        try:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); gc0 = torch.cuda.memory_allocated()
            with (sdpa_kernel(allowed) if allowed is not None else contextlib.nullcontext()):
                y = F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=False)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(a.repeat):
                    y = F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=False)
                torch.cuda.synchronize()
                wall = (time.perf_counter() - t0) / a.repeat
            r.update({"ok": True, "wall_s": round(wall, 5), "peak_delta_bytes": int(torch.cuda.max_memory_allocated() - gc0),
                      "max_abs_vs_fp64": float((y.double().cpu() - ref).abs().max()), "mean_abs_vs_fp64": float((y.double().cpu() - ref).abs().mean()),
                      "out_shape": list(y.shape), "out_finite": bool(torch.isfinite(y).all())})
            # actual kernel names via a short profiler window
            try:
                from torch.profiler import profile, ProfilerActivity
                with (sdpa_kernel(allowed) if allowed is not None else contextlib.nullcontext()), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=False); torch.cuda.synchronize()
                names = sorted({e.key for e in prof.key_averages() if any(s in e.key.lower() for s in ("attention", "flash", "softmax", "fmha", "ck_", "mha", "gemm", "matmul"))})
                r["profiler_keys"] = names[:40]
            except Exception as exc:  # noqa: BLE001
                r["profiler_error"] = f"{type(exc).__name__}: {exc}"[:300]
        except Exception as exc:  # noqa: BLE001
            r.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]})
        out["backends"].append(r)
        print(json.dumps(r, default=str)[:600], flush=True)
    out["flags"] = {"flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(), "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled(),
                    "enable_flash_sdp": torch.backends.cuda.enable_flash_sdp if hasattr(torch.backends.cuda, "enable_flash_sdp") else None}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print("[sdpa] DONE", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tower")
    t.add_argument("--wsb-root", required=True); t.add_argument("--manifest", required=True)
    t.add_argument("--model-dir", default=""); t.add_argument("--slot", default="B_p020_c1")
    t.add_argument("--out", required=True); t.add_argument("--conv-chunksize", type=int, default=500)
    t.add_argument("--attn-impl", default="sdpa"); t.add_argument("--repeat", type=int, default=3)
    t.add_argument("--save-intermediates", action="store_true"); t.add_argument("--no-sync", action="store_true")
    t.add_argument("--log-miopen-level", type=int, default=None, help="set MIOPEN_LOG_LEVEL before the first conv (1..5)")
    t.add_argument("--faulthandler-s", type=float, default=20.0, help="periodic Python stack dump interval (0 = off)")
    t.add_argument("--no-cast-fix", action="store_true", help="A/B only: run with the broken native gfx1151 cast kernels")
    t.add_argument("--cpu-reference", action="store_true", help="also run the same tower forward on CPU bf16 and compare")
    s = sub.add_parser("sdpa")
    s.add_argument("--intermediates", required=True); s.add_argument("--result-json", required=True); s.add_argument("--out", required=True); s.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args()
    return tower_main(a) if a.cmd == "tower" else sdpa_main(a)


if __name__ == "__main__":
    raise SystemExit(main())
