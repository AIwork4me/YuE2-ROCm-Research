"""Certify an eager TopK candidate against raw scores before using it."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Selection:
    values: torch.Tensor
    indices: torch.Tensor
    fallback: str | None


def reference_selection(scores, k, reason):
    # Stable sort resolves ties by lower vocabulary index.
    indices = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
    return Selection(scores.gather(1, indices), indices, reason)


def verify_selection(scores, indices, k):
    """Validate the candidate's membership and sort it by score and index.

    The strict cutoff proves membership when all omitted scores are smaller.
    A tied boundary, missing/invalid index, or incompletely returned selection
    uses the exact reference on the same device. NaN has no ranking contract.
    This research guard synchronizes the host and is for eager execution.
    """
    if scores.ndim != 2 or scores.dtype != torch.float32 or not 1 <= k <= scores.shape[1]:
        raise ValueError("Expected rank-2 F32 scores and a valid k")
    if torch.isnan(scores).any().item():
        raise ValueError("TopK scores contain NaN")

    batch, width = scores.shape
    if (indices.shape != (batch, k) or indices.device != scores.device
            or indices.dtype not in (torch.int32, torch.int64)):
        return reference_selection(scores, k, "indices")

    ordered = indices.to(torch.int64).sort(dim=1).values
    invalid = (ordered < 0).any() | (ordered >= width).any()
    invalid = invalid | (ordered[:, 1:] == ordered[:, :-1]).any()
    if invalid.item():
        return reference_selection(scores, k, "indices")

    selected = scores.gather(1, ordered)
    if k < width:
        included = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, ordered, True)
        best_omitted = scores.masked_fill(included, -torch.inf).amax(dim=1)
        if (selected.amin(dim=1) <= best_omitted).any().item():
            return reference_selection(scores, k, "cutoff")

    values, permutation = selected.sort(dim=1, descending=True, stable=True)
    return Selection(values, ordered.gather(1, permutation), None)
