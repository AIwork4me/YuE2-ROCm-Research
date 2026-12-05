# NUMERICAL_QUALIFICATION_TOOLKIT (RC7.4-CAUSE.2)

## Purpose

One reusable qualification frame for every ROCm kernel/runtime optimization
in this campaign. No optimization gets its own ad-hoc acceptance rule.

## Components and where they ran tonight

| Tool | Implementation | Evidence |
|---|---|---|
| `teacher_forced_replay` | `scripts/rc74p2_perf203_level_a2.py`, `scripts/rc74p2_d2_qualification.py` — same recorded token trajectory through both execution paths, same KV progression, per-step wall + logits capture | `reports/rc74p2/LEVEL_A2_SEMANTIC_START_REPLAY.json`, `D2_FUSED_GEMV_QUALIFICATION.json` |
| `layer_output_comparator` | logits diff vs the frozen-path reference over N steps (max abs err, bf16 ULP distance) | `D2_FUSED_GEMV_QUALIFICATION.json` `numerics` block |
| `kernel_intervention` | arm switch matrix B3f / D1 / D2 / B4 in one process, same model + trajectory | `rc74p2_d2_qualification.py::run(mode)` |
| `logits_comparator` | bit-exact and ULP-bounded comparison of per-step decode logits | as above |
| `topk_boundary_analyzer` | top-100 index-set overlap per step (min over steps) | as above |
| `sampling_rng_tracker` | graph-replay RNG advance check (no constant sequence) + same-seed determinism across server repeats | `GRAPH_SAFE_TOPK_PHYSICAL_ADMISSION.json` G2 block; A/B repeat audio hashes |
| `first_divergence_locator` | counterfactual per-row decision comparison (reference vs GraphSampler) | `scripts/rc74_cause2_counterfactual.py` |
| `audio_identity_binding` | sha256 of every generated wav bound to request+seed+runtime in receipts | `MATCHED_AB_SCOREBOARD.json` `audio_equivalence` |
| `numerical_gate_generator` | preregistered gate entries assembled into CANDIDATE_NUMERICAL_GATE_LEDGER.json | this report + ledger |

## Gates applied tonight (uniform for all candidates)

1. **Fixed-trajectory decode**: same trajectory, same KV, ≥3 repeats,
   mean ms/token + per-step curves.
2. **Logits qualification**: max abs error and top-100 overlap min vs the
   frozen path; bit-exact = strongest, ULP-bounded = acceptable with
   pre-registered tolerance, else NUMERICAL_BLOCKED.
3. **RNG qualification**: graph replay advances the generator; two
   same-seed server runs produce byte-identical audio.
4. **Natural-contract qualification**: dual EOS + ODE32 + no truncation on
   every natural-song receipt.
5. **Counterfactual**: identical logits + identical per-row RNG state ⇒
   decision agreement measured between sampler implementations.

## Results (summary)

- D2 (rows=1 GEMV + fused projections, looped path): **bit-identical logits
  (0.0 max abs err, 100/100 top-100 overlap, 400 steps)** — numerics gate
  PASS at the strongest level; same-seed audio identical to B3 (see
  equivalence receipts).
- D1 (graph-safe step graph sampler): capture/replay PASS (torch.topk chain
  graph-capturable on gfx1100); sampler semantics differ from the reference
  at the support-construction level — qualified via counterfactual, not
  bit-equality.
- GEMV kernel family: fp32 accumulation identical per-row math ⇒ fused and
  individual forms bit-identical.
