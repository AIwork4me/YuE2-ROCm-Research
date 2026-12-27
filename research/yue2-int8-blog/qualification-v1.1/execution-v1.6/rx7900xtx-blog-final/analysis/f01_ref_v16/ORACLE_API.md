# F01 R_oracle API (v1.6)

Location: `F/analysis/f01_ref_v16/` (F = `.../qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`).
CPU only. No torch required for `r_oracle.py`; no HIP extension is loaded or called.

## One-call API for the 2310 captured activations

```python
import sys
sys.path.insert(0, '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f01_ref_v16')
from oracle_api import oracle_on_capture, compare_quant_candidate

r = oracle_on_capture()          # reads E/analysis/f04/captured_x_u16.npy + per_activation2.jsonl
# r['codes'] int8 flat 6,164,480 | r['scale'] f32 48,160 | r['amax'] | r['rot_u16'] flat
# r['rot_f32'] | r['quot_f32'] | r['offsets'] | r['Ks'] | r['rows']

m = compare_quant_candidate(q_candidate_flat_int8, scale_candidate_flat_f32, r)
# -> {'codes', 'code_mismatch', 'code_exact_agreement', 'code_max_abs_diff',
#     'scale_max_rel_diff', 'dequant_relative_l2_max', 'thresholds': {...PASS/FAIL...}}
```

## Block-level API (arbitrary tensors, e.g. synthetic matrix / B1/B2 outputs)

```python
import numpy as np
from r_oracle import oracle_quantize_blocks, oracle_quantize_calls

# x_u16 is the raw bf16 bit pattern as uint16 (same representation as captured_x_u16.npy)
out = oracle_quantize_blocks(x_u16.reshape(-1, 128))       # (nb,128) uint16 ->
#   out['codes']   int8  (nb,128)
#   out['scale']   f32   (nb,)       correctly rounded max(amax,1e-8)/127
#   out['amax']    f32   (nb,)
#   out['rot_u16'] u16   (nb,128)    true single-RNE rotated bf16
#   out['rot_f32'] f32   (nb,128)
#   out['quot_f32'] f32  (nb,128)    float32(rot/scale), before RNE-to-int/clamp
#   out['n'], out['p']   int64         exact dyadic rot = n * 2**-p (diagnostic)

# flat concatenated calls with per-call K:
out = oracle_quantize_calls(x_u16_flat, Ks)   # -> codes flat, scale, amax, rot_u16, offsets, Ks
```

Torch bf16 tensor -> u16 bits:
```python
x_u16 = x.detach().cpu().contiguous().view(torch.int16).numpy().view(np.uint16).reshape(-1)
```

## Inputs accepted

* `uint16` numpy array holding the bf16 bit pattern (little-endian). K must be a multiple of 128.
* The oracle also has an exact big-integer/Fraction fallback for blocks with a large bf16 exponent spread
  (int64 fast path is used when the block exponent spread <= 29, which covers 48,160/48,160 capture blocks).

## Not in this API

* GEMV metrics: `checks.py::gemv_blockwise_reference`, `gemv_metrics` implement the same-quantized-input
  reference/measurement (v1.5 convention). They need a kernel's GEMV output passed in.
* Forced replay metrics: measured by the lead's replay scripts; not provided here.

## Threshold helper

`checks.py` reads `execution-v1.4/rx7900xtx-wsl2-int8-only/environment/kernel_tolerance.json`
(sha256 c5624b49...) verbatim and exposes `load_thresholds`, `compare_quant_pair`,
`evaluate_thresholds`, `gemv_blockwise_reference`, `gemv_metrics`.

