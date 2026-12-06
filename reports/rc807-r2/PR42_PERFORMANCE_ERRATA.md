# PR42 Performance Errata (RC807-R.2 ER-01)

Source: `reports/rc74p2/MATCHED_AB_SCOREBOARD.json` (sha256 `934c359960587a9b…`)

| Arm | Req | AR tokens | Aggregate AR ms/tok | Semantic-only ms/tok | AR+NAR RTF | Audio s |
|---|---:|---:|---:|---:|---:|---:|
| smoke_b3 | 4 | 15234 | 20.8359 | 21.4069 | 0.825439 | 459.04 |
| smoke_d1 | 4 | 13554 | 20.1207 | 20.6345 | 0.79426 | 411.2 |
| ab_b3_r1 | 8 | 30468 | 17.6203 | 18.2581 | 0.71876 | 918.08 |
| ab_d2_r1 | 8 | 27134 | 16.3149 | 16.8706 | 0.667616 | 824.52 |
| ab_b4_r1 | 8 | 27160 | 16.3375 | 16.8997 | 0.667824 | 826.64 |
| ab_d2p_r1 | 4 | 15234 | 17.0114 | 17.5869 | 0.698577 | 459.04 |

## Corrections

- 20.836 -> 16.315 ms/token is **aggregate AR** (1.2771x), not semantic decode. Semantic-only is 21.4069 -> 16.8706 (1.2689x).
- AR+NAR RTF is a compute proxy; it **excludes VAE, serialization, transfer** and is not Server E2E.
- The MATCHED_AB table has 36 request-rows; 22/22 belongs to the separate SONG audit and must not be used as this denominator.
- B4-Graph vs D2-pure ran different natural trajectories/audio durations; the ratio is not strictly matched-workload.

## Audio equivalence (SHA256 of audio files as receipted)

| Pair | Common | Identical | Different |
|---|---:|---:|---:|
| smoke_b3_vs_smoke_d1 | 4 | 0 | 4 |
| smoke_b3_vs_ab_b3_r1 | 4 | 4 | 0 |
| smoke_b3_vs_ab_d2_r1 | 4 | 0 | 4 |
| smoke_b3_vs_ab_b4_r1 | 4 | 0 | 4 |
| smoke_b3_vs_ab_d2p_r1 | 4 | 4 | 0 |
| smoke_d1_vs_ab_b3_r1 | 4 | 0 | 4 |
| smoke_d1_vs_ab_d2_r1 | 4 | 3 | 1 |
| smoke_d1_vs_ab_b4_r1 | 4 | 3 | 1 |
| smoke_d1_vs_ab_d2p_r1 | 4 | 0 | 4 |
| ab_b3_r1_vs_ab_d2_r1 | 4 | 0 | 4 |
| ab_b3_r1_vs_ab_b4_r1 | 4 | 0 | 4 |
| ab_b3_r1_vs_ab_d2p_r1 | 4 | 4 | 0 |
| ab_d2_r1_vs_ab_b4_r1 | 4 | 4 | 0 |
| ab_d2_r1_vs_ab_d2p_r1 | 4 | 0 | 4 |
| ab_b4_r1_vs_ab_d2p_r1 | 4 | 0 | 4 |
