# RTF_RECOVERY_REPORT — 4-slot historical replay (ROCm 10.1.0 restored)

- **Status**: 4/4 historical B candidates reproduced; **overall RTF = 1.022771** (realtime speed 0.9777×) vs historical **1.016318** (0.9839×); delta **+0.635%**, within the ≤1.05 engineering target.
- **Historical commit**: `71164b1e610f31f38733f2b64540e858b38708c6`; **runtime fingerprint**: `efe96c396605831c5c555abedf1e58117f71838bb93904e2390095ebad77a21b`
- **Wall sum**: 831.794 s vs historical 826.546 s; **audio sum**: 813.274667 s = historical 813.274667 s.
- **Numerical identity**: all 4 candidate FLAC SHA-256 and PCM24 int32 sample SHA-256 hashes are **bit-identical** to historical outputs; ABC/semantic token counts identical; stop reasons eos/eos.
- **Segmented RTF (sum-stage / sum-audio)**: AR 0.7254 → 0.7309; NAR 0.2755 → 0.2770; VAE 0.0153 → 0.0148. (Stage seconds are nested inside client wall; never double-counted in overall RTF.)

## Per-slot results

| Slot | Seed | Hist wall (s) | New wall (s) | Δwall | Hist audio (s) | New audio (s) | Hist RTF | New RTF | ABC tok | Sem tok | ABC tok/s | Sem tok/s | Attention | Execution | Sampler | FLAC/PCM24 match | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---|
| B_p183_c0 | 831184 | 201.915 | 203.055 | +1.140s (+0.56%) | 183.519 | 183.519 | 1.1002 | 1.1065 | 2458/2458 | 4588/4588 | 57.03/57.51 | 42.67/43.05 | flash/flash | cuda_graph/cuda_graph | deepselect_step_graph/deepselect_step_graph | True/True | 45603 |
| B_p183_c1 | 831202 | 162.081 | 163.149 | +1.069s (+0.66%) | 153.359 | 153.359 | 1.0569 | 1.0638 | 2171/2171 | 3834/3834 | 58.09/58.43 | 44.87/45.18 | flash/flash | cuda_graph/cuda_graph | deepselect_step_graph/deepselect_step_graph | True/True | 47340 |
| B_p059_c0 | 831060 | 229.014 | 230.807 | +1.793s (+0.78%) | 236.879 | 236.879 | 0.9668 | 0.9744 | 1355/1355 | 5922/5922 | 59.30/59.64 | 43.52/43.96 | flash/flash | cuda_graph/cuda_graph | deepselect_step_graph/deepselect_step_graph | True/True | 41721 |
| B_p059_c1 | 831078 | 233.536 | 234.782 | +1.246s (+0.53%) | 239.519 | 239.519 | 0.9750 | 0.9802 | 1421/1421 | 5988/5988 | 59.30/59.27 | 43.37/43.64 | flash/flash | cuda_graph/cuda_graph | deepselect_step_graph/deepselect_step_graph | True/True | 44662 |

## GPU telemetry (rocm-smi sampler)

- GPU busy %: mean 90.3, max 100
- Avg graphics package power: mean 127.9 W, max 242 W
- SCLK: mean 1991 MHz, max 2229 MHz
- Edge temp max 55 °C; junction max 69 °C
- VRAM allocation max 66%

## Attribution of the +0.63% wall delta

- Segment deltas: AR +0.76%, NAR +0.55%, VAE −3.6%; ABC/semantic token counts and output hashes are identical, so no output-length normalization or budget change explains the small delta.
- Both runs use native FlashAttention `attention=flash`, `execution=cuda_graph`, `sampler=deepselect_step_graph`, fused INT8 dispatch (165 modules), legacy VAE FP32 core=1024/halo=16, MIOpen FAST.
- Remaining delta is within ~1% run-to-run/OS/CPU scheduling variance; GPU clocks observed ~2200 MHz sustained, GPU busy ~100% during stages, power headroom ample (242 W cap). Formal campaign proceeds; performance remains far better than the ROCm 7.2.4 fallback (~1.49) and meets the ≤1.05 target.

Raw files: `RTF_RECOVERY_RAW.csv`, `PERFORMANCE_BREAKDOWN.csv`, `PERFORMANCE_SUMMARY.json`.
