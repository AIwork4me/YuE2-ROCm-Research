"""Check the pinned SGLang wrapper at sampler-sized k on synthetic scores."""

import argparse
import importlib.util
import json
import os
from pathlib import Path

import torch


def run(wrapper_path):
    if not torch.version.hip or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        raise RuntimeError("Physical gfx1151 required")
    spec = importlib.util.spec_from_file_location("author_topk", wrapper_path)
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    device = "cuda:0"
    generator = torch.Generator(device=device).manual_seed(1305)
    observations = []
    for width in (32769, 184704):
        regular = torch.rand((1, width), generator=generator, device=device) * 50 - 25
        regular[:, -1024:] = -torch.inf
        adversarial = torch.arange(width, device=device, dtype=torch.float32).reshape(1, -1) * 0.001 - 600
        adversarial[:, 0] = 0
        cases = (("range_under_255_masked", regular), ("range_over_255", adversarial),
                 ("same_ranking_range_under_255", adversarial * 0.25))
        for scores_name, scores in cases:
            for k in (30, 100):
                expected, reference = torch.topk(scores, k, sorted=True)
                result = {"width": width, "k": k, "scores": scores_name, "bucket": wrapper._k_pad(k),
                          "reference_same_ranking": torch.equal(reference, torch.topk(adversarial, k).indices)
                          if scores_name == "same_ranking_range_under_255" else None}
                try:
                    actual, indices = wrapper.topk(scores, k, sorted=True, indices_type=torch.int64)
                    torch.cuda.synchronize()
                    result["values_exact"] = torch.equal(actual, expected)
                    result["indices_exact"] = torch.equal(indices, reference)
                    result["overlap"] = int(torch.isin(indices, reference).sum().item()) / k
                except (RuntimeError, ValueError) as error:
                    result["error_type"] = type(error).__name__
                    result["message"] = str(error)
                observations.append(result)
    return {"environment": "WSL2", "arch": "gfx1151", "precision": "float32", "scope": "synthetic scores",
            "hip": torch.version.hip, "results": observations}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wrapper", type=Path)
    args = parser.parse_args()
    if "HSA_OVERRIDE_GFX_VERSION" in os.environ:
        parser.error("architecture override is present")
    print(json.dumps(run(args.wrapper), indent=2))
