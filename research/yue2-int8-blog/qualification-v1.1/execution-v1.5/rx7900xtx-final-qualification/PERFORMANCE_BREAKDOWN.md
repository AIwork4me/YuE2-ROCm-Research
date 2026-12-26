# PERFORMANCE_BREAKDOWN — v1.4 formal B 384, RX 7900 XTX / WSL2

Source: `generation_runs_B.jsonl` (384 rows), `RTF_FULL_384.csv` (per-candidate), `analysis/f10/rtf_stats.json`.
Formula (frozen): RTF = client_wall_s / audio_seconds, audio_seconds = audio.frames / 48000.
These are **offline** generation timings (request submitted → response received); no streaming/full-duplex claim.

## 1. Headline (recomputed from raw rows; matches v1.4 review reference)

| statistic | value |
|---|---:|
| n | 384 |
| weighted RTF = sum(client_wall_s)/sum(audio_seconds) | **0.93815195** |
| mean RTF | 0.921264 |
| P50 RTF | 0.910882 |
| P95 RTF | 1.106166 |
| min RTF | 0.726559 |
| max RTF | 1.223540 |
| RTF < 1 | **308/384** (80.2%) |
| sum client_wall_s | 81364.538 s (22.60 h) |
| sum audio_seconds | 86728.528 s (24.09 h) |

### By language (all candidates)

| lang | n | weighted RTF | P50 | P95 | RTF<1 |
|---|---:|---:|---:|---:|---:|
| zh | 188 | 0.9084 | 0.8864 | 1.0430 | 166 |
| en | 196 | 0.9653 | 0.9355 | 1.1505 | 142 |

### Selected 192 (post-selection snapshot, descriptive only)

n=192, weighted RTF 0.931221, P50 0.906276,
P95 1.097198, RTF<1 160/192.

## 2. Stage sums (device-reported seconds, all 384 candidates)

| stage | seconds | share of sum(abc+semantic+NAR+VAE) |
|---|---:|---:|
| AR ABC | 11815.1 | 14.5% |
| AR Semantic | 42853.4 | 52.7% |
| NAR | 23494.8 | 28.9% |
| VAE decode | 3068.0 | 3.8% |
| VAE write | 56.6 | — |
| server_inference_s | 81356.3 | — |

Whole-song RTF contribution of the VAE decode: VAE decode 3068.0 s is
3.77% of the 81365 s client wall;
an isolated VAE speedup would only change weighted RTF by that VAE share (≈3.77% of wall).

## 3. Successful-request timing vs full supervised run wall

| accounting | value |
|---|---:|
| sum client_wall_s over 384 successful requests | 81364.5 s = 22.60 h |
| sum supervisor batch wall_s (248 batches recorded) | 101,760.4 s = 28.27 h |
| supervisor window: 2026-12-25T00:50:56Z → 2026-12-26T20:31:51Z | 157,255.0 s = 43.68 h (includes one 7.24 h manual pause: 16:29:30Z→23:43:55Z) |
| active supervision window excluding that pause | 129,300.0 s = 35.92 h |
| supervisor process starts ("v1.4 generation supervisor started") | 35 |
| batch start events / batch records | 245 starts / 248 recorded batches |
| "isolated blocked slots after ..." events | 17 |
| attempts ledger (successful attempts) | 384, attempts_used all 1 |
| quarantined partial runs (stalled, retried) | 2: B_p021_c0, B_p185_c0 |
| client wall over sum audio (weighted RTF) | 0.93815195 |

Reading: the 384 successful requests cost 81365 s of client wall (22.60 h). The full supervised
campaign, including server load/warmup, restarts, blocked-slot retries and one 7.24 h manual pause, spans 43.68 h
(35.92 h excluding that pause). Batch-wall sum (28.27 h) is larger than client-wall sum because every batch restarts
the server (load + warmup + captures). These are wall clocks of a development campaign, not a steady-state throughput claim.

## 4. Caveats
- Timing comes from the frozen v1.4 runs (same WSL2 host, no other heavy GPU jobs); no new generation was performed in v1.5.
- Client wall includes HTTP transport; server_inference_s is the server-side number.
- The v1.5 R/B ablation (F10) is reported separately; historical W7900D speedups are not used.
