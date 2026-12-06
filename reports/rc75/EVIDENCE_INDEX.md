# RC7.5 Evidence Index (NFS)

| Artifact | Path | Identity |
|---|---|---|
| Official evaluator tarball | `/workspace/rc74y_evidence/dataset/evaluation_wsb_metrics.tar.gz` | SHA-256 `bd550b36f1fc43cad3254a9897dd3a078e50c4eb9e8d4f295ac4b5e81d1fc4fd` |
| Dataset prompts/manifest | `/workspace/rc74y_evidence/dataset/` | revision `e361b85a…`; SHA256SUMS |
| armA state archive | `/workspace/rc75/recovery/historical_archives/armA_state_20261116T1145Z.tar.gz` | SHA-256 `45e7c0f9a443cdbd4e822536214155c9c3905da611e55a04c15cf98fe4c32da7` |
| armB 384 FLAC | `/workspace/armB_full_20261119T015756Z/` | per-file receipts `/workspace/rc75/recovery/armb_wav_to_flac_receipts.jsonl` |
| Legacy experiment evidence | `/workspace/rc75/recovery/legacy_evidence/` | 90 files, 798,689,560 B |
| Evaluator identity/patches/locks | `/workspace/rc75/assets/` | release/assets/patch SHA + dependency freezes |
| RC5.1 full-192 source reports | `/workspace/rc75/recovery/historical_full192_evidence/` | SHA256SUMS |
| ASR batch/empty reproducers | `/workspace/YuE2-SGLang-ROCm/reports/rc75/per/ASR_MINIMAL_REPRODUCERS/` | per-file |
| vLLM PER raw transcripts/receipts | `/workspace/rc75/evaluation/per_vllm/` | run identities in engine files |
| MuLan/AMC 64-audio runs | `/workspace/rc75/evaluation/qualification/scores_corpus64_mulan_amc{,_rep2}/` | per-song receipts + MP3 fixtures |
| SongBench repeat | `/workspace/rc75/evaluation/qualification/scores_songbench_rep2/` | per-song receipts |
| Q3O repeat | `/workspace/rc75/evaluation/q3o_rep2/` | journal frames/VRAM |
| Qualification corpus | `/workspace/YuE2-SGLang-ROCm/reports/rc75/equivalence/EVALUATOR_QUALIFICATION_CORPUS.json` | 64 samples, SHA/PCM/duration |
| Evaluator freeze | `/workspace/YuE2-SGLang-ROCm/reports/rc75/RC75_EVALUATOR_FROZEN.json` | full identity |
| vLLM build recipe | `/workspace/rc75/assets/build_recipes/build_vllm_rocm_0_19_1.sh` | source tag v0.19.1 |
