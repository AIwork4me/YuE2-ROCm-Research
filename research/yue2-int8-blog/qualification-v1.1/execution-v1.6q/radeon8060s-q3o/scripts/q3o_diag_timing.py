#!/usr/bin/env python3
"""Diagnostic: where does the time go on the 8060S for one Q3O song? (observation only, never scores)

Builds the judge input exactly like the frozen judge (`_build_audio_input`), then calls the frozen
`HfGenerateEngine.generate` with max_tokens = 1 / 9 / 17 to split prefill(+audio tower) from per-token
decode cost; wraps decoder layers during one short generate for per-layer timing. Writes a JSON receipt.
"""
import argparse, gc, json, os, re, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsb-root", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--slot", default="B_p020_c1"); ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", default="1,9,17")
    a = ap.parse_args()
    root = Path(a.wsb_root).resolve()
    sys.path[:0] = [str(root), str(root / "src"), str(root / "vendor"), str(Path(__file__).resolve().parent)]
    os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
    os.environ.setdefault("WSB_ROCM_TORCH_OVERRIDE", "1")
    import torch
    import q3o_rocm_engine_v16q as eng
    import q3o_rocm_runner_v16q as runner
    from eval_control.open_format_judge import LocalVllmConfig, OpenEvalItem, _active_dimensions, render_score_prompt, _user_text
    from wsb_q3o import PaperQ3OScorer
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    journal = runner._Journal(out / "diag_journal.jsonl")
    placement = runner.build_placement(root, "auto", str(out / "Q3O_MEMORY_BUDGET.json"))
    patch = eng.install_judge_patch_v16q(placement=placement, journal=journal, timeline_path=str(out / "Q3O_MEMORY_TIMELINE.csv"))
    config = json.loads((root / "configs/evaluation.json").read_text())
    scorer = PaperQ3OScorer(root, config)  # frozen scorer -> builds the patched judge
    engine = patch["get_instance"]()
    judge = scorer.judge
    rows = [json.loads(l) for l in Path(a.manifest).read_text().splitlines() if l.strip()]
    m = re.fullmatch(r"B_p(\d+)_c(\d+)", a.slot)
    row = next(r for r in rows if int(r["prompt_index"]) == int(m.group(1)) and int(r["candidate_index"]) == int(m.group(2)))
    t = row["target"]
    item = OpenEvalItem(sample_id=row["clip_id"], generation_id=row["id"], model="YuE2", audio_path=row["audio_path"],
                        prompt=t["control_prompt"], tags_full=t["tags_full"], genre_raw=t["genre_raw"], title=t["title"], lang=row["control_lang"])
    pair = (row["prompt_index"], row["candidate_index"])
    weight = {"judgement": json.loads(json.dumps(scorer.weights[pair]["weight_judgement"]))}
    system_prompt = render_score_prompt(scorer.audio_prompt, _active_dimensions(weight))
    res = {"slot": a.slot, "placement": placement["mode"], "streamed_layers": len(placement["streamed_layers"])}
    def mem(tag):
        d = eng._proc_status_kb(); g = torch.cuda.mem_get_info()
        print(f"[mem] {tag}: " + " ".join(f"{k}={v/2**20:.1f}G" for k, v in d.items()) + f" gpu_free={g[0]/2**30:.1f}G gpu_alloc={torch.cuda.memory_allocated()/2**30:.1f}G", flush=True)
        res.setdefault("mem_stages", {})[tag] = {**d, "gpu_free": int(g[0])}
    mem("after_load")
    inp = judge._build_audio_input(system_prompt, _user_text(item), Path(row["audio_path"]))
    mem("after_build_input")

    SP = eng.frozen.ShimSamplingParams
    llm = engine.llm
    for n in [int(x) for x in a.tokens.split(",")]:
        torch.cuda.reset_peak_memory_stats(); gc.collect(); torch.cuda.empty_cache()
        t0 = time.perf_counter(); outs = llm.generate([inp], sampling_params=SP(max_tokens=n)); torch.cuda.synchronize(); wall = time.perf_counter() - t0
        lm = dict(llm.last_metrics)
        res[f"generate_{n}_tokens"] = {"wall_seconds": round(wall, 2), "engine_seconds": lm.get("seconds"), "prompt_tokens": lm.get("prompt_tokens"),
                                       "feature_frames": lm.get("feature_frames"), "input_samples": lm.get("input_samples"), "generated_tokens": lm.get("generated_tokens"),
                                       "finish_reason": lm.get("finish_reason"), "vram_peak_alloc_gib": lm.get("vram_peak_alloc_gib"),
                                       "gpu_max_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        mem(f"after_generate_{n}")
        print(f"max_tokens={n}: wall={wall:.1f}s prompt={lm.get('prompt_tokens')} frames={lm.get('feature_frames')} gen={lm.get('generated_tokens')} finish={lm.get('finish_reason')} peak={res[f'generate_{n}_tokens']['gpu_max_alloc_gib']}GiB", flush=True)
    ts = sorted(int(x) for x in a.tokens.split(","))
    if len(ts) >= 3:
        t1, t2, t3 = (res[f"generate_{n}_tokens"]["wall_seconds"] for n in ts[:3])
        res["prefill_plus_audio_seconds_est"] = round(t1, 2); res["seconds_per_decode_token_est"] = round((t3 - t2) / (ts[2] - ts[1]), 3)
        print("prefill+audio ~", res["prefill_plus_audio_seconds_est"], "s | per decode token ~", res["seconds_per_decode_token_est"], "s", flush=True)
    layers = engine.model.thinker.model.layers; times = [0.0] * len(layers); cnt = [0] * len(layers)
    orig = [l.forward for l in layers]
    def wrap(i, f):
        def g(*args, **kw):
            torch.cuda.synchronize(); t1 = time.perf_counter(); r = f(*args, **kw); torch.cuda.synchronize(); times[i] += time.perf_counter() - t1; cnt[i] += 1; return r
        return g
    for i, l in enumerate(layers): l.forward = wrap(i, l.forward)
    llm.generate([inp], sampling_params=SP(max_tokens=3)); torch.cuda.synchronize()
    for i, l in enumerate(layers): l.forward = orig[i]
    ns = len(placement["streamed_layers"]); nr = len(layers) - ns
    dec_r = [times[i] - (times[i] / cnt[i]) for i in range(nr)]
    res["per_layer_timing"] = {"calls_per_layer": cnt[0],
                               "resident_layer_first_call_ms_mean": round(sum(times[i] / cnt[i] for i in range(nr)) / nr * 1e3, 1),
                               "streamed_layer_first_call_ms_mean": round(sum(times[i] / cnt[i] for i in range(nr, len(layers))) / ns * 1e3, 1),
                               "resident_layer_decode_ms_mean": round(sum(times[i] / (cnt[i] - 1) for i in range(nr)) / nr * 1e3, 2),
                               "streamed_layer_decode_ms_mean": round(sum(times[i] / (cnt[i] - 1) for i in range(nr, len(layers))) / ns * 1e3, 2)}
    print(json.dumps(res["per_layer_timing"]), flush=True)
    for l in open("/proc/self/status"):
        if l.startswith(("VmRSS", "VmHWM", "VmSwap")): print(l.strip(), flush=True)
    res["host_mem"] = eng._proc_status_kb()
    (out / f"diag_{a.slot}.json").write_text(json.dumps(res, indent=1))
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
