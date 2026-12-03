"""Compare the pinned AMD wrapper, guarded output, and stable CPU reference."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time

import torch

from scripts.yr_perf_1_4.topk_guard import verify_selection


def run(wrapper, repetitions):
    props = torch.cuda.get_device_properties(0)
    arch = props.gcnArchName.split(":")[0]
    if not torch.version.hip or arch != "gfx1151":
        raise RuntimeError("gfx1151 under HIP is required")

    records = []
    for batch, width in ((1, 32769), (1, 65536), (1, 184704), (2, 32769)):
        generator = torch.Generator(device="cpu").manual_seed(1405)
        shape = (batch, width)
        random = torch.rand(shape, generator=generator, dtype=torch.float64) * 254
        clipped = torch.arange(width, dtype=torch.float64).repeat(batch, 1) * 0.001 - 600
        clipped[:, 0] = 0
        for case, values in (
            ("masked_under", random.masked_fill(random < 20, -torch.inf)),
            ("span_255", random * (255 / 254)),
            ("wide", random * 2**12),
            ("clipped_tail", clipped),
            ("same_rank_scaled_tail", clipped * 0.25),
            ("rank_preserving_scaled", random * 0.25),
            ("ties", random.floor()),
        ):
            if case == "span_255":
                values[:, 0] = 255
                values[:, 1] = 0
            cpu_scores = values.to(torch.float32)
            device_scores = cpu_scores.cuda()
            ndim_ranks = torch.argsort(cpu_scores.double(), dim=1, stable=True, descending=True)
            for k in (30, 100, 512):
                reference = ndim_ranks[:, :k]
                baseline_times, guard_times, torch_times = [], [], []
                fallback = []
                wrapper_correct = []
                guarded_correct = []
                for repeat in range(repetitions + 1):
                    start = time.perf_counter()
                    _, raw = wrapper.topk(device_scores, k, sorted=True, indices_type=torch.int64)
                    torch.cuda.synchronize()
                    end = time.perf_counter()
                    result = verify_selection(device_scores, raw, k)
                    torch.cuda.synchronize()
                    guard_end = time.perf_counter()
                    torch.topk(device_scores, k, sorted=True)
                    torch.cuda.synchronize()
                    if repeat:
                        torch_times.append((time.perf_counter() - guard_end) * 1000)
                        baseline_times.append((end - start) * 1000)
                        guard_times.append((guard_end - start) * 1000)
                        wrapper_correct.append(torch.equal(raw.cpu(), reference))
                        guarded_correct.append(torch.equal(result.indices.cpu(), reference)
                                               and torch.equal(result.values.cpu(), cpu_scores.gather(1, reference)))
                        fallback.append(result.fallback)

                records.append({"case": case, "batch": batch, "width": width, "k": k,
                                "wrapper_exact": all(wrapper_correct),
                                "guarded_exact": all(guarded_correct),
                                "fallbacks": sum(reason is not None for reason in fallback),
                                "fallback_reasons": sorted(set(filter(None, fallback))),
                                "wrapper_ms_p50": statistics.median(baseline_times),
                                "guarded_wrapper_ms_p50": statistics.median(guard_times),
                                "torch_topk_ms_p50": statistics.median(torch_times)})
    return {"device": props.name, "arch": arch, "hip": torch.version.hip,
            "repetitions": repetitions, "rows": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wrapper")
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 1 or "HSA_OVERRIDE_GFX_VERSION" in os.environ:
        parser.error("A positive repeat count and genuine device identity are required")
    wrapper_sha256 = hashlib.sha256(Path(args.wrapper).read_bytes()).hexdigest()
    if wrapper_sha256 != "62dc7e4247fca83bd0f16f1fca5d4fd81127a88bebfd23e7b3cf42fe7e9fe38b":
        parser.error("Wrapper SHA-256 differs from the author source pin")
    spec = importlib.util.spec_from_file_location("yr14_author_wrapper", args.wrapper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not module.is_deepselect_supported():
        parser.error("The pinned author kernel could not load")
    output = run(module, args.repetitions)
    output["wrapper_sha256"] = wrapper_sha256
    print(json.dumps(output, indent=2))
    raise SystemExit(not all(row["guarded_exact"] for row in output["rows"]))
