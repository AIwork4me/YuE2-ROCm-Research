# MATCHED_AB_ANALYSIS — RC7.4-PERF.2 Level B natural-song A/B (sealed receipt)

Source receipt: `reports/rc74p2/MATCHED_AB_SCOREBOARD.json` (surviving copy of
the prior-session Level B run; the raw per-request dirs under
`/data/yue2/overnight/rc74-perf2-cause2-rc807r1/perf/` were lost with the
`/data` mount — see `reports/rc807-r1/ENV_DATA_LOSS_INCIDENT.md`). This
document derives the honest accounting from that receipt and binds it to the
component-level re-verification completed on the fresh environment
(2026-12-05 continuation session).

## Arm provenance (from the receipt)

| Arm | Config | Sampler | Audio vs true B3 |
|---|---|---|---|
| smoke_b3 | TRUE frozen B3 (rows=4 GEMV, pre-patch, looped) | reference | — (reference) |
| smoke_d1 | D1 step graph, rows=4, pre-patch | deepselect_step_graph | different |
| ab_b3_r1 | B3' = B3 + rows=1 GEMV (looped) | reference | **identical (4/4)** |
| ab_d2p_r1 | D2-pure = rows=1 + fused projections (looped) | reference | **identical (4/4)** |
| ab_d2_r1 | B4 = step graph + rows=1 + fused | deepselect_step_graph | different |
| ab_b4_r1 | B4 (redundant repeats of the same config) | deepselect_step_graph | different |

All arms: 4 prompts (EN/ZH × short/long), same seeds per request id, dual
natural EOS 22/22 arm-requests, ODE32 all, zero truncations.

## Headline (natural-song, product path)

**B4 vs TRUE frozen B3 (smoke_b3):**

- Semantic AR ms/token: 20.836 → 16.315 = **1.277×**
- Aggregate AR+NAR RTF: 0.8254 → 0.6676 = **1.236× (19.1% reduction)**
- B4 redundant arm reproduces: 16.337 ms/token, RTF 0.6678 (repeat stability
  within 0.2%)

**B4 vs matched B3' (same GEMV patch, isolating step-graph+fusion):**
17.62 → 16.315 = 1.080× per token; RTF 0.7188 → 0.6676 = 1.077×.

## Decomposition of the 1.277× (all factors measured on the same roster)

1. **rows=1 GEMV** (B3 → B3'): 20.836 → 17.620 ms/token = 1.183×.
   Audio bit-identical to B3 (ab_b3_r1 hashes match smoke_b3 4/4) — the
   kernel change is sample-preserving, consistent with the kernel-level
   bit-identity independently re-verified this session
   (GEMV_ROWS1_STANDALONE_REVERIFICATION.json: rows4==rows1 at all 10 real
   shapes; aggregate 6320.7 → 4941.1 µs/token = 1.279× vs historical receipt
   1.277×).
2. **Fused projections** (B3' → D2-pure): 17.620 → 17.011 = 1.036×.
   Audio still bit-identical (fusion routes the same GEMV kernel over
   concatenated weights; per-row math unchanged).
3. **Step-graph sampler** (D2-pure → B4): 17.011 → 16.315 = 1.042×.
   Audio differs from B3: the graph-captured sampler deviates sub-ULP at the
   logits level (D2_FUSED_GEMV_QUALIFICATION.json: D1 max_abs_err 55.4 <
   1 bf16 ULP 164.8 at top-logit magnitude; boundary crossings change sampled
   tokens), producing a different but contract-valid natural trajectory
   (dual EOS, ODE32, no truncation).

Product: 1.183 × 1.036 × 1.042 = 1.277× ✓ (consistent with headline).

## Fixed-workload (Level A) cross-checks

- D2 qualification (400-step teacher-forced, real trajectory): B3f 17.376 →
  D2 13.505 = 1.287×; B4 14.091 = 1.233× (D2-pure outruns B4 in this
  GPU-fed harness — the step graph's additional win materializes in the
  natural host-dispatch path, not the GPU-fed replay loop).
- Level A2 semantic-start replay: B3 21.305 → D1 20.900 (1.019×; step graph
  alone, GPU-fed).
- Topk chain microbench (re-verified this session): graph replay+item-sync
  298.6 µs vs eager 331.0 µs (1.11× on the sampler chain).

## Disclosures (honesty ledger)

1. B4's natural trajectories differ from B3's (shorter songs for 3 of 4
   first-repeat requests: e.g. p2_en_short 84.88 s → 67.8 s audio). Per-token
   and RTF metrics normalize for this; raw per-request wall-clock deltas
   (e.g. AR 59.6 s → 37.0 s) are inflated by the shorter songs and must not
   be quoted as pure speedup.
2. The Level B receipt is a single-session, 2-repeat-per-config measurement;
   baseline self-noise is bounded by the redundant arms (16.315 vs 16.337)
   but no multi-session variance estimate exists.
3. The raw per-request receipts were lost with /data; this JSON is the
   surviving sealed copy written by `scripts/rc74p2_ab_analysis.py` (modified
   version committed alongside) at run time.
4. Five-metric music-quality pilot: NOT_RUN in any session (evaluator bundle
   lost before it could be executed). Performance qualification is therefore
   complete, quality qualification is pending.

## Verdict

- Fixed-workload decode speedup ≥1.10× vs B3: **MET** (1.233×–1.287× Level A;
  1.277× natural per-token).
- Natural-song aggregate RTF improvement ≥5%: **MET** (19.1% vs true B3;
  7.7% vs matched B3').
- No new failures/truncations: MET (dual EOS 100%).
- Numerical qualification: rows1+fusion **bit-identical** (sample-preserving);
  step-graph sub-ULP with boundary crossings (qualified as stochastic-path
  deviation, not corruption; separate quality screen still required).
- Music-quality acceptance: **NOT_ESTABLISHED** (pilot not run).
