# Audio → PER causal analysis (RC7.4-Y)

## B4-Safe (Track A, closed)

The B4-Safe kernel changes are bitwise-neutral on the real-weight fixed
trajectories: 96 steps x 2 requests x 3 arms (rows1, fused, rows1+fused) with
`max_abs_err = 0.0` and `max_per_element_ulp = 0.0` against the B3
rows4/unfused reference (`reports/rc74-safe/B4_SAFE_FIXED_TRAJECTORY_REPLAY.json`,
`/data/yue2/experiments/out/D2_FUSED_GEMV_QUALIFICATION_RC807R2.json`).
Consequently every downstream edge (logits → sampling → tokens → audio → PER)
has no difference to explain: 8/8 paired natural songs were FLAC-identical
(`SAMPLE_PRESERVATION_MATRIX.csv`). The fresh 16-candidate pilot re-tests the
same preservation on new WBS prompts; S0/S3 FLAC hashes are compared in
`reports/rc74-y/eval/GENERATION_MANIFEST.jsonl`.

## B4-Graph (Track B, open)

The historical "graph numerical divergence" evidence is a stale-prefill
measurement bug (see `GRAPH_OBSERVABILITY_RCA.md`). The reconstructed gfx1100
tree does not expose an observable step-graph logits buffer, so
kernel→logits→sampling→token→audio→PER cannot be measured on B4-Graph here.
Status: `NOT_ESTABLISHED`. No graph claim may be used to block or admit
B4-Safe.

## PER backend caveat

PER is computed with the frozen formulas but a ROCm transformers ASR engine
under `WSB_ROCM_TORCH_OVERRIDE=1` (the vLLM CUDA path is preserved but not
usable on gfx1100). Therefore equal audio does not guarantee bit-equal CUDA
PER; within-host repeatability and batch sensitivity are reported separately
in `EVALUATOR_REPEATABILITY.json` and the PER root-cause report.
