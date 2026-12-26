# Pre-registered inclusion, failure and retry rules

## Generation (mechanism 93 + WSB 768)

A formal slot is accepted only if all hold:
1. HTTP 200 from the intended server process, whose live `/v1/audio/identity`
   and response runtime identity match the planned arm (base/delta/VAE weight
   hashes, source digest, INT8 flags, fused dispatch state, extension symbols).
2. Response timings positive and finite; started_utc precedes finished_utc;
   client duration measured with a monotonic clock.
3. Output WAV is decodable 48 kHz stereo with finite samples; the FLOAT source
   hash, clamped PCM24 decode hash and container hash are recorded distinctly.
4. Authoritative artifacts exist and verify: request hash, ABC semantics
   token hashes, latent shape/finite check, plan/config/result artifacts and
   PNG-free WAV cleanup/re-encode receipts.
5. Official result verification passes or an explicitly disclosed compatible
   adapter is recorded; INT8 variant is never relabeled BF16.

Early EOS, cap/truncation, short/empty output, high PER, loops, silence and
technical-looking anomalies are valid observed outcomes and must be retained.
Only technical invalidity (crash, timeout, corrupt artifact, wrong server
variant, non-decodable audio, missing required artifact) prevents inclusion.

Retry policy: same slot, same parameters, same seed; at most 2 automatic
retries after an initial attempt (3 attempts total). After that isolate the
slot, continue the rest of the shard, diagnose root cause, then restore the
original slot with the original parameters. No infinite retry, no seed
resampling, no substituting warmups/old data/pilot/other arms into the 768.

## Scoring

- A metric result is valid only with frozen evaluator identity, correct
  audio hash, complete audio input (no 30s truncation, no preview MP3/crop),
  finite numeric output, and recorded numerator/denominator where applicable.
- PER requires 4 real ASR generations per candidate (no copying repeat 1 into
  2–4); empty transcripts and cap/EOS outcomes are retained with status.
- Missing required repeat/candidate makes selection `provisional`, not final;
  never fill a missing arm by copying another arm or candidate.
- Metric total denominator: 768 extended per metric; 2×192 selected per
  metric. Standard selected scores are never replaced by extension means.
- Any evaluator/backend/preprocessing/selection-rule change invalidates and
  requires recomputation of all affected candidates, selection and metrics;
  no mixing of evaluator identities within the primary table.

## Upload and verification

- Every shard is atomic (temp → fsync → rename), hashed, pushed, then read
  back from the remote commit by path and verified (SHA-256, row count, keys,
  values). A local commit is never claimed as uploaded.
- Failure injection tests must cover missing rows, duplicates, wrong seed,
  wrong arm, variant mismatch, wrong hashes, PCM16 masquerading, missing ASR
  repeats, wrong denominators, changed selection, cross-arm copy, empty or
  truncated trace, wrong commit links, EOS marker tampering, Q3O 30-s
  truncation and duplicate resume counts.
- Source audio originals stay restricted; public cross-checks use hashes and
  numeric records.
