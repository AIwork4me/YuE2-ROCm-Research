import pytest

torch = pytest.importorskip("torch")

from scripts.yr_perf_1_4.topk_guard import verify_selection


@pytest.mark.parametrize(
    ("scores", "indices", "expected", "reason"),
    [
        ([0, -600, -590, -580], [0, 1], [0, 3], "cutoff"),
        ([2, 8, 7, 8, 0], [3, 2, 1], [1, 3, 2], None),
        ([2, 8, 7, 8, 0], [3], [1], "cutoff"),
        ([2, 8, 7], [1, 1], [1, 2], "indices"),
        ([2, 8, 7], [1, -1], [1, 2], "indices"),
        ([-float("inf"), 8, -float("inf")], [1, 2], [1, 0], "cutoff"),
        ([float("inf"), 8, float("inf")], [0, 2], [0, 2], None),
    ],
)
def test_exact_selection_or_deterministic_fallback(scores, indices, expected, reason):
    scores = torch.tensor([scores], dtype=torch.float32)
    result = verify_selection(scores, torch.tensor([indices]), len(indices))
    assert result.indices.tolist() == [expected]
    assert torch.equal(result.values, scores[:, expected])
    assert result.fallback == reason


def test_batch_fallback_recovers_every_row():
    scores = torch.tensor([[8.0, 7.0], [2.0, 9.0]])
    result = verify_selection(scores, torch.tensor([[0], [0]]), 1)
    assert result.indices.tolist() == [[0], [1]]
    assert result.fallback == "cutoff"


def test_nan_is_rejected_at_boundary():
    with pytest.raises(ValueError, match="NaN"):
        verify_selection(torch.tensor([[float("nan"), 1.0]]), torch.tensor([[1]]), 1)
