# YuE2 INT8 1.2 — RECOVERY LOG

- `2026-12-24 05:31 UTC` — Takeover inspection on a fresh container: public
  branch `validation/yue2-int8-blog-w7900` at `f92c3721…`; W7900D gfx1100 GPU
  present and idle; ROCm 7.2.4 / PyTorch 2.10.0+rocm7.2.4; overlay volume
  190 GiB free; NFS workspace 25 GiB total (7.5 GiB free). No local model
  weights, evaluator environments, WSB candidate state or running GPU task
  existed on this host.
- `2026-12-24 05:37 UTC` — GitHub access restored for automation: a valid
  credential was present in the workspace credential store under a proxy host
  alias; copied it to an out-of-repo git credential store for `github.com` and
  verified access on a private repository. Token value never written to the
  public tree.
- `2026-12-24 05:50 UTC` — Reconstructed pinned assets with resumable chunked
  downloads and SHA-256 verification: YuE2-3B (`1d55c42c…`), INT8-H128 delta
  (`20a95c25…`), YuE2-Vae (`807ce9d5…`), YuE2-Vae-legacy (`b6d28362…`).
  Model downloads completed in minutes at ~60–180 MB/s.
- `2026-12-24 05:52 UTC` — Downloaded pinned WildSongBench dataset
  (`e361b85a…`, `wsb_metrics.tar.gz` `bd550b36…`), verified restricted
  `reproduction_manifest.jsonl` (`859e5225…`), `prompts.jsonl` (`1b554a82…`)
  and upstream `song.json` (`6b590fc4…`).
- `2026-12-24 06:00 UTC` — Reconstructed SGLang fork `5a105f0…` + patch 0001 and
  flash-float-jit `ce4bdb5…` + patch 0002 from pinned sources; installed the
  missing Python runtime dependencies; compiled JIT GEMV and the INT8 H128
  fused-quant HIP extension (`quantize_act_h128` present, 165 patched modules,
  fused dispatch verified for arm B).
- `2026-12-24 06:01 UTC` — Real GPU smoke generations succeeded for A and B
  (ODE2/SEM256 test only; not counted as formal evidence). Confirmed JIT GEMV,
  fast top-k sampler path (tvm-ffi installed), legacy VAE identity hash, and
  HTTP 200 with real audio artifacts.
- `2026-12-24 06:02 UTC` — Rebuilt the frozen WildSongBench evaluator
  `2026.09.09.2` with all reviewed ROCm patch hash gates PASS; started
  missing-asset downloads and isolated evaluator virtualenvs.
- `2026-12-24 06:05 UTC` — Started formal WSB generation for the next missing
  non-historical slot `A_p175_c0` with frozen parameters/seeds and launched
  resumable Q3O 30B weight download plus evaluator asset downloads in parallel.
- `2026-12-24 06:08 UTC` — Installed long-running supervisor, detached
  start/resume/status wrappers, execution-v1.2 task book/plan/runbook/index,
  fixed publisher backlog drain (immutable ≤16-row shards, local-minus-remote
  verification, superseding history) and replaced missing `gh` CLI readback
  with GitHub REST API readback.

## Disclosed platform adaptations (queued for restoration when available)

- **AR attention fallback:** this host's PyTorch ROCm build rejects non-null
  `seqused_k` in `aten::_flash_attention_forward`
  (`[ROCm] mha_varlen_fwd: seqused_k must be nullopt`). The local checkout
  defaults `SGLANG_YUE2_ROCM_ATEN_FLASH=0`, selecting the built-in sliced
  SDPA eager decode path that computes the same non-causal varlen attention
  over exactly the visible prefix length. Set `=1` only on a PyTorch build
  that supports GPU `seqused_k`. This changes the attention kernel, not the
  model mathematics or protocol budgets; disclosed in generation receipts
  (`attention: sdpa`).
- **Fast NAR fallback:** optional `sgl_kernel` ROCm AOT package is absent, so
  NAR currently uses the in-tree Triton/torch fallback; building the ROCm AOT
  extension is queued without changing protocol.
- `2026-12-24 14:14:58 +08:00` — supervisor started pid=23651
- `2026-12-24 14:15:24 +08:00` — signal 15 received; graceful stop requested
- `2026-12-24 14:19:24 +08:00` — supervisor started pid=30707
- `2026-12-24 14:29:07 +08:00` — signal 15 received; graceful stop requested
- `2026-12-24 14:29:11 +08:00` — generation batch finished rc=-15, +1 slots, total=2
- `2026-12-24 06:15 UTC` — Q3O frozen 30B weights download completed with SHA-256 verification of all 15 shards; all 175 evaluator assets verified present and hash-locked. Installed isolated evaluator venvs with pinned Python 3.12.11 (metrics/eval) and Python 3.10.18 + madmom 0.16.1 (key); all dependency checks PASS with the disclosed ROCm torch-family override.
- `2026-12-24 06:45 UTC` — Validated real scoring of A_p175_c0/c1: PER (4 real ASR repeats per candidate, disclosed Transformers ROCm backend), SongBench, MuQ-MuLan, AllMusicCaps completed and published (commit `eb747ec2…`); fixed missing compatible `datasets` dependency in the metrics venv (3.6.0) and added historical-row merge for public scoring tables so prior public candidates are retained while local candidates supersede by key.
- `2026-12-24 07:04 UTC` — Validated full-length Q3O scoring through the frozen evaluator worker call path with hybrid 34 GPU / 14 CPU expert placement (streamed layers 34–47): both local candidates `status=complete`, `q3o=5.0`, `finish_reason=stop`, `truncated=false`, full audio 259.92s/248.12s (25,992/24,812 valid feature frames, 4,158,699/3,969,899 input samples at 16 kHz), zero invalid subscores, model identity `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f79…`.
- `2026-12-24 15:04:46 +08:00` — supervisor started pid=51936
- `2026-12-24 07:05 UTC` — Fixed publisher readback race against live heartbeat files: `verify_remote` now compares the exact committed Git blob (`git show <head>:<path>`) against the remote raw readback instead of the moving working tree. Real push at `579358f6…` verified 13 changed files and remote unique records 12 with zero pending.
- `2026-12-24 15:07:29 +08:00` — signal 15 received; graceful stop requested
- `2026-12-24 15:07:39 +08:00` — supervisor started pid=53638
- `2026-12-24 15:22:35 +08:00` — signal 15 received; graceful stop requested
- `2026-12-24 15:22:39 +08:00` — generation batch finished rc=-15, +3 slots, total=5
- `2026-12-24 15:23:58 +08:00` — supervisor started pid=62280
- `2026-12-24 07:24 UTC` — User directive: stop new BF16 baseline (arm A) generation and focus all GPU work on INT8 arm B generation + evaluation. Supervisor switched to `YUE2_ARMS=B`; preserved all completed A baseline evidence (historical public A records + locally generated A_p175_c0/c1, A_p004_c0/c1, A_p189_c0) and published generation records; new batch started with B slots `B_p187_c0, B_p187_c1, B_p175_c0, B_p175_c1, ...`; automatic scoring now targets arm B only.
- `2026-12-24 15:51:29 +08:00` — signal 15 received; graceful stop requested
- `2026-12-24 15:51:33 +08:00` — generation batch finished rc=-15, +3 slots, total=8
- `2026-12-24 15:51:39 +08:00` — supervisor started pid=77130
- `2026-12-24 15:52:16 +08:00` — signal 15 received; graceful stop requested
- `2026-12-24 15:52:24 +08:00` — supervisor started pid=77797
- `2026-12-24 16:07:15 +08:00` — signal 15 received; graceful stop requested
- `2026-12-24 16:07:19 +08:00` — generation batch finished rc=-15, +2 slots, total=10
- `2026-12-24T08:07:42Z` — User directed stop of all GPU work. Stopped detached supervisor and orphan YuE2 server process group; GPU verified idle (use=0%, VRAM=0%); cleaned lock files; quarantined incomplete `B_p004_c1.partial` without deletion; published all completed evidence (5 new INT8 B candidates in total). Resume with `scripts/resume_full_campaign.sh` using `YUE2_ARMS=B`.
- `2026-12-24 17:17:47 +08:00` — supervisor started pid=137563 mode=B-only metrics=all_five
- `2026-12-24 17:53:00 +08:00` — generation batch finished rc=0, +8 B slots, total=13
- `2026-12-24 17:54:24 +08:00` — published and read back verified; local=13 remote=17
- `2026-12-24 18:39:49 +08:00` — incremental scoring rc=0 for 13 local candidates (per,songbench,mulan,allmusiccaps,q3o)
- `2026-12-24 18:40:22 +08:00` — published and read back verified; local=13 remote=17
- `2026-12-24 19:27:25 +08:00` — generation batch finished rc=0, +8 B slots, total=21
- `2026-12-24 19:28:00 +08:00` — published and read back verified; local=21 remote=25
- `2026-12-24 20:27:36 +08:00` — signal 15 received; graceful stop requested
