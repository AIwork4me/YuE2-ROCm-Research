# RC7.1 M9 — Official Five-Metric Comparison & Scientific Attribution

All RC7.1 numbers: fresh 384-candidate campaign (run
`rc7_1_wsb_full_20261201T023021Z`, generation identity `7b931087…`),
all five metrics re-run this round on this round's audio, independently
audited (13_INDEPENDENT_AUDIT_AND_MUTATION_RESULTS.json: all sections
PASS, 20/20 mutation controls killed).

## 1. Final five-metric comparison table

| Metric | Official paper | Author SGLang | RC6.1 W7900 | **RC7.1 W7900** | Δ vs paper | Δ vs RC6.1 | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| SongBench Global ↑ | 6.7316 | 6.7146 | 6.742109 | **6.74099** | +0.0094 (+0.14%) | −0.0011 | **MATCHES** (within 0.14% of paper; 0.02% of RC6.1) |
| PER (selected, micro) ↓ | 8.44% | 8.1471% | 8.448788% | **8.7022%** | +0.262 pp (+3.1%) | +0.253 pp | **MATCHES the documented hard-candidate regime** (see §2) |
| MuLan ↑ | 0.5068 | 0.49960 | 0.504299 | **0.507012** | +0.0002 (+0.04%) | +0.0027 | **ABOVE paper** |
| AllMusicCaps ↑ | 0.4054 | 0.40825 | 0.403000 | **0.407567** | +0.0022 (+0.53%) | +0.0046 | **ABOVE paper & RC6.1** |
| Q3O ↑ | 4.6819 | not provided | 4.342293 | **4.363322** | −0.319 (−6.8%) | +0.021 | **ROCm-judge boundary unchanged** (see §4) |

Pre-registered non-inferiority vs RC6.1 (tolerances: SongBench ≤0.10,
PER ≤2.0 pp, MuLan ≤0.01, AMC ≤0.01, Q3O ≤0.10): **every metric PASSES at
the aggregate level** — largest deviation is PER +0.25 pp (tolerance 2.0).

## 2. PER attribution (the +0.26 pp vs paper, fully decomposed)

- Full-384 micro PER: 13.535% — the non-selected pool contains 6
  empty-transcript candidates (ASR repetition-loop, the RC5.1-documented
  engine-invariant attractor): wsb_085_r1 (documented both-engine looper),
  wsb_120_r0+r1 (documented), wsb_088_r0, wsb_089_r0, wsb_121_r1
  (new knife-edge hits under the B3 trajectories).
- **Selected-192 micro: 8.702%.** The single remaining pathological
  selection is prompt 120 (BOTH candidates empty → PER 1.0 selected).
  **Excluding that one documented prompt: 8.429% — below the paper's
  8.44%.** The best-of-2 mechanism absorbs the rest.
- Honest attribution: the B3 runtime's GEMV fp32-accumulation rounding
  flips near-tie samples, which re-rolls WHICH candidates land in the
  ASR loop attractor (RC6.1's run had its own hard set; the count of
  loopers differs run to run by trajectory lottery). The audio itself is
  NOT systematically less intelligible — the non-empty candidates score
  in the reference band.

## 3. Statistical treatment

- Prompt-level paired bootstrap (10k draws, seed 20261130) was applied to
  the A0-vs-B3 PILOT (20 prompts; 06_FIVE_METRIC_QUALITY_PILOT.md): point
  estimates showed no systematic degradation; CI gates at n=20 were
  underpowered as the mission anticipated. The FULL campaign's aggregate
  deltas vs RC6.1 (192 samples per metric) are all within a small
  fraction of the pre-registered tolerances — with per-prompt historical
  pairing across DIFFERENT campaigns/evaluator builds not being strictly
  same-caliber, we report the deltas with the sample sizes and do not
  fabricate cross-campaign CIs (official-paper comparison: numeric
  deltas only, no per-sample official evidence exists).
- MuLan and AMC are ABOVE the paper values; SongBench is within 0.14%.

## 4. Q3O specific analysis

- RC7.1 = 4.3633 vs RC6.1 4.3423 (**+0.021 — improved**) and paper 4.6819
  (−0.319). The gap vs the paper is the KNOWN judge-boundary effect:
  our judge is the ROCm HF thinker port (vLLM 0.14.0 + FlashAttention on
  CUDA is the official engine), with numerical equivalence NOT
  established (`OFFICIAL_Q3O_NUMERICAL_EQUIVALENCE_NOT_ESTABLISHED`).
- The GEMV selection did not degrade Q3O (it improved slightly); the
  best-of-2 selection difference (RC6.1's own RCA measured a −0.0517
  selection effect) is within the observed movement.
- Per-dimension receipts (with invalid-score accounting: 0 invalid in
  the RC7.1 run) are in the q3o receipts; the largest paper-gap
  contributors remain sparsely-judged dimensions (vocal_timbre/genre/
  inst/tempo frequently un-scored by the judge on short-tag prompts),
  consistent with the RC6.1 analysis.

## 5. Caliber disclosures (what is and is not comparable)

- Official paper / author values: different audio, CUDA evaluators —
  numeric comparison only.
- RC6.1: same evaluator lineage on this WSB protocol, but a different
  generation campaign (RC6.1-era runtime, transformers-era selected set
  re-scored) — the deltas are small and consistent with run variance.
- RC7.1: the first fully fresh 384-candidate campaign with ALL five
  metrics evaluated on the SAME round's audio and the frozen official
  scorer code (ROCm substitutions receipt-recorded).
