from scripts.yr_perf_1_3.audit_effective_contract import audit


def request():
    return {
        "cot": "full", "steps": 32, "solver": "midpoint", "duration": 360,
        "lm_seed": 1, "seed": 1, "output_format": "wav16",
        "lm_batch_size": 1, "synth_batch_size": 1,
    }


def run_log():
    return """[AR] Score prefill: 10 ms, CFG=1.00, top_k=30, budget=4096, songs=1, batch=1
[AR] Score song 0: end token at step 300
[AR] Score song 0: 300 tokens
[Prompt] cot=full, songs=1, variations=1, 1 tracks
[AR] Frame budget clamped to 4500 by the KV cache (prompt 3600 tokens)
[AR] Semantic prefill: 10 ms, CFG=1.00, top_k=100, budget=4500, songs=1, batch=1
[AR] Semantic song 0: end token at step 1872
[AR] Semantic song 0: 1872 tokens
[NAR] Song 0: 1872 frames (74.9 s), prefix 902, 1 chunk of 9019, 1 variation
""" + "".join(f"[NAR] Step {i}/32, 10 ms\n" for i in range(1, 33))


def test_separates_requested_parsed_effective_and_actual():
    result = audit(request(), run_log().replace("\n", "\r\n"))
    assert result["requested"]["semantic_sampling"] is None
    assert result["parsed_source_projection"]["semantic_sampling"]["max_tokens"] == 9000
    assert result["effective_observed"]["semantic"][-1]["max_tokens"] == 4500
    assert result["actual"]["semantic"]["tokens"] == 1872
    assert result["actual"]["semantic"]["natural_eos"]
    assert result["actual"]["nar"]["complete_32_step_chunks"]
    assert result["actual"]["nar"]["velocity_evaluations_observed"] is None


def test_rejects_silently_ignored_sampling_override():
    body = request()
    body["semantic_sampling"] = {"max_tokens": "9000", "topK": 100}
    assert "E_IGNORED_SAMPLING" in audit(body, run_log())["violations"]


def test_stale_eos_cannot_qualify_later_retry():
    log = run_log().replace("[Prompt]", """[AR] Score prefill: 10 ms, CFG=1.00, top_k=30, budget=4096, songs=1, batch=1
[AR] Score song 0: 4096 tokens (truncated)
[Prompt]""")
    result = audit(request(), log)
    assert not result["actual"]["abc"]["natural_eos"]
    assert "E_ABC_EOS" in result["violations"]


def test_rejects_precomputed_tokens_and_cfg_branch_mismatch():
    body = request()
    body.update(abc="cached", semantic_tokens="cached", cfg_scale=1.2)
    result = audit(body, run_log())
    assert {"E_PRECOMPUTED_ABC", "E_PRECOMPUTED_SEMANTIC", "E_CFG_BRANCHES"} <= set(result["violations"])


def test_missing_nar_chunk_cannot_qualify():
    log = run_log().replace("1 chunk of", "2 chunks of")
    assert "E_NAR_STEPS" in audit(request(), log)["violations"]


def test_duration_clamp_is_independent_of_requested_semantic_maximum():
    body = request()
    body["duration"] = 2
    assert "E_DURATION_BUDGET" in audit(body, run_log())["violations"]


def test_sglang_maximum_at_ggml_top_level_is_an_ignored_override():
    body = request()
    body["semantic_max_tokens"] = 42
    assert "E_IGNORED_SAMPLING" in audit(body, run_log())["violations"]


def test_nar_frame_count_must_match_semantic_tokens():
    assert "E_NAR_FRAMES" in audit(request(), run_log().replace("1872 frames", "1 frames"))["violations"]
