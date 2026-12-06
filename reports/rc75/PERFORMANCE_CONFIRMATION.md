# RC7.5 F08 — Performance Confirmation

No new performance campaign was run. RC7.5 used the GPU for correctness,
evaluator equivalence and repeatability.

## Frozen historical B4-Safe receipt

* client RTF: 0.9779900656364685 (realtime multiplier 1.022×)
* speedup vs B3 reconstruction: 1.1366207685628873×
* 96 steps × 2 requests fixed trajectory bitwise equal; 8/8 paired FLAC
  byte-identical; 16/16 natural dual EOS; no truncation.

## RC7.5 observations

* Pilot S0/S3 audio remains byte-identical (8/8).
* No quality regression attributable to B4-Safe in the measured pairs.
* The full 768 generation campaign was not admitted (NFS capacity), so no
  RC7.5 full-campaign RTF/P50/P95/peak-VRAM statistics exist.

Verdict: `PERFORMANCE_MAINTAINED_HISTORICALLY`, `FULL_CAMPAIGN_PERFORMANCE_NOT_RERUN`.
