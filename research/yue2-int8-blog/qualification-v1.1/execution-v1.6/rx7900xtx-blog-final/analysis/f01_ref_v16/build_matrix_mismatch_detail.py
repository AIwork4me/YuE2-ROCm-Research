#!/usr/bin/env python3
"""Per-element detail for the two synthetic matrix cases where R_oracle != R_exact."""
import json, sys
from pathlib import Path
import numpy as np
F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
sys.path.insert(0, str(F / 'analysis' / 'f01_ref_v16'))
from matrix_spec import build_cases
from r_oracle import oracle_quantize_blocks, bf16_u16_to_f32
from reference_impls import r_exact_impl_torch, r_exact_contract_numpy
OUT = F / 'analysis' / 'f01_ref_v16' / 'results'

cases = {c['name']: c for c in build_cases()}
rows = [json.loads(l) for l in open(OUT / 'matrix_cases.jsonl')]
bad = [r for r in rows if r['code_mismatch']]
out = []
for r in bad:
    c = cases[r['name']]; x = c['x_u16'].reshape(-1, 128)
    o = oracle_quantize_blocks(x); e = r_exact_impl_torch(x); c2 = r_exact_contract_numpy(x)
    diffs = np.argwhere(o['codes'] != e['codes'])
    det = []
    for b, j in diffs:
        b = int(b); j = int(j)
        det.append({'block': b, 'col': j, 'oracle_code': int(o['codes'][b, j]), 'exact_code': int(e['codes'][b, j]),
                    'oracle_rot_u16': int(o['rot_u16'][b, j]), 'exact_rot_u16': int(e['rot_u16'][b, j]),
                    'oracle_rot': float(bf16_u16_to_f32(np.uint16(o['rot_u16'][b, j]))),
                    'exact_rot': float(bf16_u16_to_f32(np.uint16(e['rot_u16'][b, j]))),
                    'oracle_scale': float(o['scale'][b]), 'exact_scale': float(e['scale'][b]),
                    'scale_equal': bool(o['scale'][b] == e['scale'][b]),
                    'quot_oracle': float(o['quot_f32'][b, j]), 'quot_exact': float(e['quot_f32'][b, j])})
    out.append({'name': r['name'], 'category': r['category'], 'K': c['K'], 'note': c['note'],
                'code_mismatch': int(len(det)), 'dequant_relative_l2_max': r['dequant_relative_l2_max'],
                'oracle_vs_contract_mismatch': int((o['codes'] != c2['codes']).sum()),
                'diff_elements': det})
json.dump(out, open(OUT / 'matrix_mismatch_details.json', 'w'), indent=2)
print(json.dumps(out, indent=1)[:8000])
