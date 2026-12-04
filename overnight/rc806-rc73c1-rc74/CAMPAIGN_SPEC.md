# Campaign RC806 x RC7.3-C.1 x RC7.4 — Control Directory

- Started: 2026-12-03T14:20:40Z (host UTC)
- Budget: 8h default (no CAMPAIGN_DEADLINE_LOCAL set) -> deadline 2026-12-03T22:20:40Z
- Report reserve: 30 min -> stop new long GPU tasks at 21:50Z
- Host: Ubuntu 24.04.4, EPYC 9334 32C, 503G RAM
- GPU: AMD Radeon gfx1100 (device 0x744b, SKU D7070910, 48GB VRAM, UUID 31343538-3864-6231-6338-663963636261) — W7900-class
- Historical runtime venv: /data/yue2/environments/yue2-gfx1100 (sglang 0.0.0 src, torch 2.12.0+rocm7.14.1) — MATCHES historical stack
- Default venv /opt/venv (torch 2.10.0+rocm7.2.4, transformers 5.24.0) — separate identity, used for CPU-side current-version tests only
- Disk: /workspace NFS 97% full (796M) -> large artifacts on /data (1.5T free); /dev/shm 32G scratch
- Frozen assets: /data/yue2/models (YuE2-3B + VAE, 7.3G), /workspace/armB_full_20261119T015756Z (384 frozen audio, 16G), /data/yue2/rc7* historical receipts

## Inheritance (prior agent work, verified before reuse)
- /data/yue2/rc73_c1/repo: RC7.3-C.1 C10-C13 complete (6 unpushed commits on mission/rc73-c-scientific-governance), C14 uncommitted partial, C15-C17 empty
- /workspace/YuE2-SGLang-ROCm: branch mission/w7900-q3o-rocm-48g-full-scoring (Q3O ROCm 48G full-scoring track, clean tree) — DO NOT CLOBBER

## Worktrees
- RC806: /data/yue2/wt/rc806 (from origin/integration/rc805-dual-track-research) -> mission/rc806-integrated-physical-admission
- RC7.3-C.1: continue /data/yue2/rc73_c1/repo -> branch mission/rc73-c1-physical-scientific-closure
- RC7.4: /data/yue2/wt/rc74 (from origin/main) -> mission/rc74-w7900-performance-causal-research
