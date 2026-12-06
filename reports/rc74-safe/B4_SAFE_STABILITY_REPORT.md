# B4-Safe stability report (gfx1100, W7900D, reconstructed runtime)

## Runs actually executed

| Class | Count | Result |
|---|---:|---|
| Real-weight kernel gate (10 shapes, 11 input families each) | 1 run | all finite; rows1≡rows4 bitwise |
| Fixed-trajectory replay (S0/S1/S2/S3, 96 steps, EN+ZH) | 2 requests | all arms bitwise vs S0 |
| Natural A/B songs (S0/S1/S2/S3, EN/ZH short + long) | 12 songs | 11 in final roster; 1 excluded protocol run (ABC cap 2048) |
| Repeat determinism (S0/S3 EN short, 2nd rep) | 2 songs | tokens + PCM identical to rep 1 |
| Consecutive in-process soak (S3) | 3 requests | 3 complete, dual EOS, no crash |
| HTTP server E2E (S0, S3) | 2 boots + 2 requests | both PASS; identical WAV SHA |
| Model loads (separate processes) | 16+ | all succeeded, 5.2–5.7 s each |

Failures/truncations in the final roster: **0**. The excluded en_long run
(`abc_max_tokens=2048`) hit the ABC cap without ABC EOS; it is a protocol-budget
artifact and is reported, not hidden. The accepted en_long run uses the official
4096 ABC budget and reaches natural ABC+semantic EOS.

## Numerical stability

- NaN/Inf in any GEMV output: **0** (all shapes, all families).
- PCM finite and non-silent in every song (peak 0.74–0.93, RMS 0.12–0.16).
- Same-seed repeats: identical ABC tokens, semantic tokens, WAV/PCM hashes.
- Fixed trajectory: identical logits for 96 steps including near-zero elements.

## Memory

- In-process soak: VRAM allocated 7720.9 → 7721.4 → 7720.1 MB
  (growth **−0.8 MB**); reserved 10.0–10.7 GB; peak allocated 12.84 GB.
- HTTP server peak reported by the engine: 13.76 GB (S0), 15.55 GB (S3);
  the +1.8 GB is the persistent fused qkv/gate-up weight copies (~1.9 GB).
- 48 GB card: no OOM, no allocator failure.

## Timing repeatability

| Arm | AR rep1 (s) | AR rep2 (s) | Δ |
|---|---:|---:|---:|
| S0 | 58.738 | 59.167 | 0.73% |
| S3 | 48.216 | 48.732 | 1.07% |

The measured S3-vs-S0 AR gain (~17–18% on this request) is far outside the
repeat noise.

## Not run (honest scope)

- server cancellation / timeout recovery
- long-context graph recapture (step graph is outside B4-Safe)
- multi-request concurrent serving
- cold GPU / clock-throttled soak
- 12-request sustained soak (only 3 consecutive requests executed)
