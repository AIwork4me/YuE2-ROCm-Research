# C03 — Cross-platform adaptive KV validation (RC7.4.1)

Question (from Windows YR-PERF-1.4): does oversized KV physical capacity
degrade Semantic AR performance on Linux SGLang?

## Structural answer

The Linux path cannot develop the Windows pathology by construction:
`GraphSessionPool.capacity_for()` sizes capacity per request
(`max(prefix)+max_tokens` rounded to a 256-token bucket), and the decode
attention uses the sliced/eager SDPA path (RC7 patch 0004) rather than a
capacity-wide masked SDPA. There is no fixed oversized physical allocation.

## Observational A/B from tonight's 32 fresh B3 receipts

Capacity spans 1024..9216 (budget-derived); decode-only per-token latency
(AR minus ABC fixed cost) isolates the capacity effect from the
small-song/ABC confound:

| capacity bucket | n | decode-only ms/token |
|---|---|---|
| [1000,2000) | 4 | 20.0 (std 0.2) |
| [2000,4000) | 2 | 18.6 (std 1.3) |
| [4000,9500) | 26 | 20.9 (std 1.2) |

corr(capacity, decode ms/token) = +0.364 — dominated by actual KV length
growth (attention over longer sequences), not capacity allocation; the
bucket means even invert between [2000,4000) and [4000,9500). Max
capacity-attributable effect ≈ 1 ms/token (≤5%) across a 9x capacity span.

## Verdict

NEGATIVE RESULT (do not invest GPU time here): the Windows
oversized-capacity degradation does NOT transfer to the Linux path at any
material magnitude. Recorded per the mission's stop-early rule for this
branch. Windows-side transfer (D05): the sliced-SDPA + bucketed-session
design is the PORTABLE_WITH_ADAPTATION lesson for the Windows native port.
