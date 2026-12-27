#!/usr/bin/env python3
"""CPU regression tests for plan_placement_v16q (reserve plumbing + hybrid_disk wiring) and the receipt.

Cfg values are the frozen Qwen3-Omni-30B thinker config (48 layers, 128 experts, 2048 hidden, 768 MoE
inter, 32 heads / 4 KV heads, head_dim 128, vocab 151936) so the per-layer byte costs are the real ones:
per_layer_expert_bytes = 1_207_959_552, per_layer_dense_bytes = 38_273_536 (as in the run receipts)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import q3o_rocm_engine_v16q as eng  # noqa: E402

CFG = {"num_hidden_layers": 48, "hidden_size": 2048, "moe_intermediate_size": 768, "num_experts": 128,
       "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 151936, "audio_tower_bytes": 1259520000}
POOL = 50 * 1024**3          # measured usable 8060S pool (Q3O_USABLE_POOL_GIB)
NOMINAL = 110508012339       # HIP-reported total (not what is budgeted)


def test_per_layer_byte_costs_are_the_real_ones():
    assert eng.frozen.layer_expert_bytes(CFG) == 1_207_959_552
    assert eng.frozen.layer_dense_bytes(CFG) == 38_273_536


@pytest.mark.parametrize("reserve_gib,expected", [(4.5, (36, 12)), (8.0, (33, 15)), (12.0, (30, 18))])
def test_reserve_drives_the_hybrid_layer_count(reserve_gib, expected):
    plan = eng.plan_placement_v16q(CFG, POOL, NOMINAL, "hybrid", reserve_gib=reserve_gib)
    r, s = expected
    assert plan["mode"] == "hybrid"
    assert plan["resident_layers"] == r and len(plan["streamed_layers"]) == s
    assert plan["streamed_layers"] == list(range(r, 48))
    # the SAME reserve appears in the unified receipt and in the frozen planner's receipt
    assert plan["receipt"]["reserve_gib"] == reserve_gib
    assert plan["receipt"]["reserve_bytes"] == int(reserve_gib * 1024**3)
    assert plan["receipt"]["unified_pool_receipt"]["reserve_gib"] == reserve_gib
    assert plan["receipt"]["unified_pool_receipt"]["reserve_bytes"] == int(reserve_gib * 1024**3)
    assert plan["receipt"]["reserve_source"].endswith("frozen.plan_placement(reserve_bytes)")


def test_reserve_changes_the_plan_not_only_the_receipt():
    p45 = eng.plan_placement_v16q(CFG, POOL, NOMINAL, "hybrid", reserve_gib=4.5)
    p8 = eng.plan_placement_v16q(CFG, POOL, NOMINAL, "hybrid", reserve_gib=8.0)
    p12 = eng.plan_placement_v16q(CFG, POOL, NOMINAL, "hybrid", reserve_gib=12.0)
    assert (p45["resident_layers"], p8["resident_layers"], p12["resident_layers"]) == (36, 33, 30)
    assert p45["receipt"]["expert_bytes_resident"] > p8["receipt"]["expert_bytes_resident"] > p12["receipt"]["expert_bytes_resident"]


def test_default_reserve_is_8_and_legacy_none_falls_back_to_4_5():
    assert eng.plan_placement_v16q(CFG, POOL, NOMINAL, "hybrid")["resident_layers"] == 33
    assert eng.plan_placement_v16q(CFG, POOL, NOMINAL, "hybrid", reserve_gib=None)["resident_layers"] == 36
    assert eng.plan_placement_v16q(CFG, POOL, NOMINAL, "hybrid", reserve_gib=None, reserve_fallback_gib=6.0)["receipt"]["reserve_gib"] == 6.0


def test_hybrid_disk_is_wired_with_the_same_arithmetic():
    os.environ.pop("Q3O_USABLE_POOL_GIB", None)
    hd = eng.plan_placement_v16q(CFG, POOL, NOMINAL, "hybrid_disk", reserve_gib=8.0)
    hy = eng.plan_placement_v16q(CFG, POOL, NOMINAL, "hybrid", reserve_gib=8.0)
    assert hd["mode"] == "hybrid_disk"
    assert hd["resident_layers"] == hy["resident_layers"] == 33 and hd["streamed_layers"] == hy["streamed_layers"]
    assert hd["load_layout"] == "layered"
    assert hd["receipt"]["disk_offload"] is True and hd["receipt"]["cpu_offload"] is False
    assert "DiskExpertStore" in " ".join(hd["effective_layout"]["disk_streamed"])
    assert hy["receipt"]["disk_offload"] is False and hy["receipt"]["cpu_offload"] is True
    # the frozen core dispatches on exactly this mode string
    assert "HYBRID_DISK" in eng.frozen.variant_for(hd)
    assert eng.variant_for(hd).endswith("+HYBRID_DISK")
    assert eng.variant_for(hy).endswith("+HYBRID")
    assert eng.variant_for({"mode": "resident"}) == eng.VARIANT_ID


def test_auto_falls_back_to_hybrid_and_unknown_mode_raises():
    auto = eng.plan_placement_v16q(CFG, POOL, NOMINAL, "auto", reserve_gib=8.0)
    assert auto["mode"] == "hybrid" and auto["resident_layers"] == 33
    with pytest.raises(ValueError, match="unknown placement mode"):
        eng.plan_placement_v16q(CFG, POOL, NOMINAL, "bogus")


def test_budget_never_exceeds_measured_pool_and_never_adds_host_ram():
    plan = eng.plan_placement_v16q(CFG, POOL, NOMINAL, "hybrid", reserve_gib=8.0)
    assert plan["receipt"]["unified_pool_receipt"]["planner_free_vram_bytes"] == POOL
    assert plan["receipt"]["free_vram_bytes"] == POOL   # nominal 102.9 GiB was NOT used


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
