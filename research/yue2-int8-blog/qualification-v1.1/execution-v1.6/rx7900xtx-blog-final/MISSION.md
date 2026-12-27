# MISSION YuE2 INT8 1.6 — Final GPU Scientific Validation & Blog Evidence Freeze

This tree is the v1.6 campaign on the AMD Radeon RX 7900 XTX 24 GB (gfx1100), Windows 11 + WSL2 Ubuntu 24.04, ROCm 10.1.0, PyTorch 2.14.0+rocm10.1.0.

Anchors: branch `validation/yue2-int8-v16-blog-final`, base commit `452b5c3ce5d098576ff98f460c84f54272be03f5` (PR #57 head), E = `execution-v1.5/rx7900xtx-final-qualification`, D = `execution-v1.4/rx7900xtx-wsl2-int8-only`. F is this directory.

## Scope and hard exclusions
- Four formal metrics only: PER, SongBench, MuQ-MuLan, AllMusicCaps. Denominator: 384 candidates x 4 = 1536; selected 192 x 4 = 768. This is NOT a complete five-metric WildSongBench.
- Q3O = CANCELLED_BY_USER; IN_SCOPE = FALSE. No Q3O execution, download, offload study, or WMDD substitution. Historical status retained verbatim.
- No ROCm 7.2.4, no BF16 whole-model generation/scoring, no W7900D substitution, no WDDM shared memory counted as dedicated VRAM, no scoring-protocol relaxation, no new audition demo, no ACE/full-duplex work.
- All numbered thresholds, denominators, and selection rules are inherited unchanged. Previous FAILs remain.

## Workstreams (F00–F12)
- F00: freeze baseline, environment, hardware, preregistration, queue and status.
- F01: actually compile/load/execute B1 (fp64 butterfly) on GPU; independent R_legacy/R_exact/R_oracle validation over the full matrix; prove dispatch and ISA.
- F02: source-level first-divergence localization (first nonzero logits at step 27; first top1 at step 210), repeatability arms, full 9435-step B1 replay + >=3 independent trajectories.
- F03: continue INT8 kernel evolution (B2 if accuracy/performance needs it); accuracy/latency/RTF/VRAM trade-off; recommended production version.
- F04: complete VAE V0/V1 pairing (7 originals x c0,c1; extend to >=24 prompts / 48 latents), numerics, repeatability, four metrics and winner stability; p105 RCA.
- F05: ASR batch 1/2/4/8 causal experiments and environment-variable isolation.
- F06: Native ROCm vLLM truncation/empty-output anomaly audit and sensitivity validation.
- F07: expand HIP fused activation-quantization ablation: >=20 pairs 1024, >=20 pairs 2048, >=12 pairs 4096, >=24 natural pairs, >=8 fixed trajectories.
- F08: HIP Graph and actual production path regression.
- F09: final production version and four-metric qualification.
- F10: repair independent-audit data errors at the generating-script level; independent CPU recompute.
- F11: blog evidence freeze, claims, 12 figures, reports, reproduction.
- F12: GitHub publication, clean-clone verification, final acceptance.

## Status authority
`FINAL_ACCEPTANCE.json` and `MISSION_STATUS.json` are the authoritative gate snapshots. Raw data and independent recomputation outrank narrative text. `RECOVERY_CHECKPOINT.json` records the resume point. The single-GPU queue is `ops/gpu_queue.py` with state at `/home/rocm/yue2-int8-blog-1.4/state-v16`.
