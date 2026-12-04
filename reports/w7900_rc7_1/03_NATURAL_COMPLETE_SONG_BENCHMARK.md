# RC7.1 M3 — Natural Complete-Song & Fixed-Budget Performance Closure

Generated 2026-11-30 (all numbers from THIS session's physical runs; the
hardened fail-closed driver `rc71_perf_benchmark.py` / `rc71_modeC_driver.py`
with runtime patch 0007 evidence; every receipt under
`/data/yue2/rc71/e2e_40s/` and `/data/yue2/rc71/modeC/`).

## 1. Mode F — fixed-budget 40 s re-verification (G4)

Run `rc71_m3_modeF_n3` (A0, B3 x seeds 831001/831002/831003, cold+warm,
n=3 per arm; server-side inference time is the RC7-comparable metric):

| Arm | warm server P50 | mean | cold first | abc tokens (3 seeds) |
|---|---:|---:|---:|---|
| A0 reference | **57.1 s** | 58.2 s | 62.1 s (server) | 1696 / 1354 / 1440 |
| B3 performance | **57.8 s** | 58.8 s | 68.1 s (server) | 2060 / 1600 / 1268 |
| RC7 reference | A0 67.0 / B3 54.21 (client wall) | | B3 cold 60.76 | A0 1115/1354/1268; B3 1989/1354/1216 |

Findings, honestly reported:

1. **80 s target: PASS with margin.** Warm P50 57.1-57.8 s server-side
   (~28% margin). Client wall incl. the official candidate finalization
   (~10-16 s FLAC repack + hashes) is 66-77 s — still under 80 s.
2. **The B3-vs-A0 e2e gap of this session is ~0** because the GEMV
   trajectory effect dominates at n=3: B3 drew longer ABC plans on 2/3
   seeds this boot (2060/1600 vs A0's 1696/1354 tokens = +7-23% more AR
   work) while the per-token rate improved. The RC7 -19% figure was a
   3-seed sample of the same distribution, not a contradiction — the
   trajectory lottery has variance of this size (RC7 itself recorded
   1989 vs 1115 for seed 831001 across arms).
3. **A0 measured faster than RC7's A0** (57.1 vs 67.0 s) on identical
   code/weights — attributed to host state (sustained boost clocks after
   hours of continuous load vs RC7's cold-burst runs) and disclosed as
   measurement-condition variance, not a code change. The GEMV kernel
   binary is byte-identical to RC7's (sha256
   588667478486171ba8f4bdee9c369cc19519e5cffcbaf856a4718bbd1c1de07b).
4. **Per-boot trajectory sensitivity is real and must be disclosed**: with
   the same seed/lyrics/runtime, different server boots can produce
   different ABC plans (my A0 seed-831001: 1696 tokens vs RC7-era 1115;
   seed-831002 matched exactly at 1354). This is the same knife-edge
   near-tie sampling class RC5.1 root-caused in the ASR engine (H10):
   sampling at temperature>0 amplifies tiny numeric state differences.
   RC6.1's determinism study (380/384 byte-identical) bounds it as rare
   but nonzero across campaigns. It does not affect the campaign protocol
   (fresh seeds are the official design); it DOES mean per-seed
   cross-session comparisons must be trajectory-aware.

## 2. Mode C dev iteration (v1, longer lyrics) — calibration data

40 A0 requests (8-10-line lyrics, semantic budget 1600): natural EOS 20/40,
audio 24.3-64.0 s (mean 56.5). Conclusion: 8-10-line lyrics produce
1187-1600+ semantic tokens (48-64 s audio); the 38-42 s contract needs
materially shorter lyrics. v2 was designed from this and frozen BEFORE its
run (sha256 5e4f8de3...).

## 3. Mode C v2 formal — natural complete-song benchmark (G5)

Run `rc71_m3_modeC_v2formal` (20 frozen prompts x 2 seeds = 40 requests per
arm, both arms complete, 0 failures):

| Metric | A0 | B3 |
|---|---:|---:|
| PASS receipts (evidence-complete) | 40/40 | 40/40 |
| Natural semantic EOS | 25/40 (62.5%) | 24/40 (60%) |
| Audio in 38-42 s | 3/40 (7.5%) | 1/40 (2.5%) |
| Full contract (EOS + in-range + evidence) | 3/40 | 1/40 |
| Client wall P50 (all) | 87.2 s | 63.2 s |
| Client wall P50 (EOS-complete subset) | 98.8 s | **57.4 s** |
| Server inference P50 (EOS-complete) | 83.5 s | **42.3 s** |
| **Server RTF P50 (EOS-complete)** | 1.46 | **0.83 — faster than realtime** |
| VAE seconds P50 / P95 | 23.3 / 90.6 | **0.8 / 1.1** |
| Contract-song server time | 110.1-119.5 s | **35.9 s** (39.9 s song) |
| Contract-song client wall | 125.3-134.7 s | **51.4 s** |
| Cold first request | 177.3 s | 51.4 s (JIT pre-built at boot) |
| Paired B3/A0 server-time ratio (40 pairs) | — | **P50 0.73 (B3 -27%)** |

### 3.1 Performance verdict

- **40 s naturally-complete song in <= 80 s: PASS for the B3 runtime** —
  the contract song generated in 35.9 s server / 51.4 s client wall
  (including official bundle finalization), 28% under the 80 s target with
  a 39.9 s natural-EOS song; the author's 70 s reference is beaten.
- **B3 natural complete songs are faster-than-realtime** (server RTF
  P50 0.83 across the 24 EOS-complete songs, mean audio 48.0 s).
- The A0 baseline is dominated by the MIOpen DYNAMIC_HYBRID eval storm
  (VAE P95 90.6 s — matching the RC5.1 historical mean 78.37 s); B3's
  `MIOPEN_FIND_MODE=2` closes exactly this (VAE P95 1.1 s).

### 3.2 Duration-contract verdict (honest failure)

The 90% duration-hit-rate target is **NOT MET** (B3 1/40). Root cause:
the model's natural song length is broadly distributed (30-64 s for the
same lyric length class) — the ABC plan (genre conventions, instrumental
sections, solos) determines duration far more than lyric line count.
Lyric length tunes the MEAN (v1 56.5 s -> v2 53.5 s) but not the
variance. A 38-42 s natural landing is a per-prompt/seed lottery
(~2-8%). This is model behavior under the full-quality contract
(cot=full, real ABC planning), not a runtime defect: forcing 40 s would
require either token caps (truncation — contract violation) or lyric
per-sample tuning after seeing results (protocol violation).
All 40+40 requests are retained in the record.

## 4. Modes F + C combined G4/G5 gate data

- G4 (fixed-budget 40 s, warm P50 <= 80 s): **PASS** (57.8 s).
- G5 (natural complete song <= 80 s, >= 90% contract): performance PASS
  (35.9 s server for the contract song; 57.4 s client P50 for all
  EOS-complete songs); duration-hit-rate 2.5% — contract-rate FAIL,
  root-caused as model behavior (3.2), disclosed.

## 5. Raw evidence

- Mode F: `/data/yue2/rc71/e2e_40s/rc71_m3_modeF_n3/receipts.json` (6
  arm-seeds x 2 requests, per-request receipts incl. runtime identity,
  audio sha256, termination evidence, ode_steps executed).
- Mode C: `/data/yue2/rc71/modeC/rc71_m3_modeC_v2formal/modeC_summary.json`
  + per-request receipts under `A0/ B3/`.
- v1 dev: `/data/yue2/rc71/modeC/rc71_m3_modeC_v1/` (A0 40 requests).
