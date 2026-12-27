#!/usr/bin/env python3
"""F01: coverage table for the F01.3 numeric matrix (captured real + extension + synthetic)."""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
OUT = F / 'analysis' / 'f01_ref_v16' / 'results'

rows = [json.loads(l) for l in open(E / 'analysis' / 'f04' / 'per_activation2.jsonl')]
rows_e = [json.loads(l) for l in open(E / 'analysis' / 'f04' / 'per_activation2.jsonl')]

# ---- module coverage ----
keys = sorted(set(r['key'] for r in rows))
by_key = defaultdict(lambda: {'calls': 0, 'codes': 0, 'K': 0, 'phases': set()})
for r in rows:
    b = by_key[r['key']]; b['calls'] += 1; b['codes'] += r['K']; b['K'] = r['K']; b['phases'].add(r['phase'])
k2048 = sorted(k for k, v in by_key.items() if v['K'] == 2048)
k6144 = sorted(k for k, v in by_key.items() if v['K'] == 6144)
aliases = Counter(k.split('.')[1] for k in keys)
layers_present = sorted(set(int(k.split('.')[0]) for k in keys))
expected_aliases = {'q', 'k', 'o', 'gate', 'up'}
missing_down = sorted(set(f'{i}.down' for i in range(28)) - set(k6144))
unexpected = sorted(set(keys) - (set(k2048) | set(k6144)))

phase = {}
for p in ('abc', 'transition', 'semantic'):
    rr = [r for r in rows if r['phase'] == p]
    phase[p] = {'calls': len(rr), 'codes': int(sum(r['K'] for r in rr)), 'blocks': int(sum(r['K'] for r in rr) // 128)}
alias_cov = {a: {'calls': sum(1 for r in rows if r['alias'] == a), 'modules': len(set(r['key'] for r in rows if r['alias'] == a))} for a in sorted(set(r['alias'] for r in rows))}

# ---- prompt / language / length ----
targets = '/home/rocm/yue2-int8-blog-1.4/ops/eval_scout/wsb_eval_rocm_inspect/data/evaluation_targets.jsonl'
tr = [json.loads(l) for l in open(targets)]
t187 = [x for x in tr if int(x['prompt_index']) == 187][0]
lang_counts = Counter(x['lang'] for x in tr)
# token lengths from state-v14 c0 token arrays
import glob, os
lens = {}
for d in glob.glob('/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p*_c0'):
    p = os.path.basename(d)
    a = np.load(d + '/abc_tokens.npy'); s = np.load(d + '/semantic.npy')
    lens[p] = (len(a), len(s), len(a) + len(s))
tot = np.array([v[2] for v in lens.values()])
p187 = lens['B_p187_c0']
pct = float((tot < p187[2]).mean() * 100.0)
qs = np.quantile(tot, [1/3, 2/3])
def lclass(n):
    if n <= qs[0]: return 'short'
    if n <= qs[1]: return 'medium'
    return 'long'
p187_class = lclass(p187[2])
ext = {'B_p031_c0': 'zh_short', 'B_p022_c0': 'zh_long', 'B_p120_c0': 'en_short', 'B_p101_c0': 'en_long'}
ext_rows = []
for s, lab in ext.items():
    v = lens.get(s)
    ext_rows.append({'slot': s, 'label': lab, 'tokens': v[2] if v else None, 'percentile': round(float((tot < v[2]).mean()*100), 1) if v else None,
                     'tertile_class': lclass(v[2]) if v else None})

ext_partial = json.loads((E / 'analysis' / 'f04' / 'extended_verify_partial_from_log.json').read_text())

out = {
  'schema': 'yue2-v16-f01-matrix-coverage/1',
  'captured_2310': {
    'calls': len(rows), 'codes': int(sum(r['K'] for r in rows)), 'blocks': int(sum(r['K'] for r in rows)//128),
    'distinct_modules': len(keys), 'layers_present': len(layers_present), 'layer_min': min(layers_present), 'layer_max': max(layers_present),
    'K': {'2048': {'modules': len(k2048), 'calls': sum(1 for r in rows if r['K'] == 2048), 'codes': int(sum(r['K'] for r in rows if r['K'] == 2048))},
           '6144': {'modules': len(k6144), 'calls': sum(1 for r in rows if r['K'] == 6144), 'codes': int(sum(r['K'] for r in rows if r['K'] == 6144))}},
    'phase': phase, 'alias': alias_cov,
    'module_list_2048': k2048, 'module_list_6144': k6144,
    'missing_down_modules': missing_down,
    'aliases': dict(aliases),
    'module_coverage_note': '165 distinct Int8H128Linear modules found (140 K=2048 q/k/o/gate/up + 25 K=6144 down; 28 down not quantised = 17.down,9.down,16.down and all *.v per v1.4 KEEP_BF16).',
    'all_165_modules_covered': len(keys) == 165 and len(k2048) == 140 and len(k6144) == 25,
  },
  'prompt': {'prompt_index': 187, 'slot': 'B_p187_c0', 'lang': t187['lang'], 'eval_id': t187['eval_id'],
             'abc_tokens': p187[0], 'semantic_tokens': p187[1], 'total_tokens': p187[2],
             'percentile_of_192_c0': round(pct, 2), 'tertile_class': p187_class,
             'tertile_bounds_tokens': [float(qs[0]), float(qs[1])],
             'lang_counts_192': dict(lang_counts)},
  'extension_4_requests': {'labels': ext_rows, 'recorded_from_partial_log': ext_partial.get('trajectories'),
                           'captured_inputs_available': False,
                           'status': 'UNMEASURED for oracle: captured_x arrays were never written (v1.5 partial run crashed before save); only aggregate counts exist.'},
  'length_definition': 'tertile of total token count (abc+semantic) over 192 B c0 prompts; short<=q33, medium<=q66, long>q66; informational only (not a preregistered threshold).',
  'synthetic_matrix': {'cases': 126, 'codes': 403968, 'blocks': 3156,
                       'categories': ['structural','tiny_clamp','extremes','quant_boundary','rounding_tie','random_stress'],
                       'reference_outputs': 'results/matrix_reference_outputs.npz'},
  'matrix_cells': [
    {'dimension': 'original 2310 calls', 'status': 'MEASURED', 'n': '2310 calls / 6,164,480 codes / 48,160 blocks'},
    {'dimension': 'existing extension 4 requests', 'status': 'UNMEASURED (inputs not saved; v1.5 aggregate counts only)'},
    {'dimension': '165 modules K=2048/K=6144', 'status': 'MEASURED (captured): 140 K=2048 + 25 K=6144 = 165'}, 
    {'dimension': 'zh/en', 'status': 'en MEASURED (p187); zh UNMEASURED (no captured inputs; extension zh_short/zh_long logs only)'},
    {'dimension': 'ABC/Semantic', 'status': 'MEASURED: abc 1320 calls, transition 330, semantic 660 (captured p187)'},
    {'dimension': 'short/medium/long', 'status': 'long MEASURED (p187 9433 tok, p84); short+medium UNMEASURED for oracle (extension only logs)'},
    {'dimension': 'all-zero', 'status': 'MEASURED (synthetic: zeros_2048/6144)'},
    {'dimension': 'tiny/near-min', 'status': 'MEASURED (synthetic: subnormal_min, min_normal, nearzero, threshold_below/above, amax_clamp below/above)'},
    {'dimension': '+/-extremes', 'status': 'MEASURED (synthetic: +-100, +-1e4, +-1e30, alt, outlier, wide range incl. big-int fallback)'},
    {'dimension': 'quantization boundary', 'status': 'MEASURED (synthetic: linspace, near-integer boundary, +-127 amax boundary)'},
    {'dimension': 'halfway rounding/RNE stress', 'status': 'MEASURED (synthetic: 638 exact .5 ties, 0 RNE violations; 8 tie + 8 near-tie blocks)'},
    {'dimension': 'fixed-seed random stresses', 'status': 'MEASURED (synthetic: 50 cases, 196,608 codes)'},
  ],
}
json.dump(out, open(OUT / 'matrix_coverage.json', 'w'), indent=2)
print(json.dumps({k: v for k, v in out.items() if k not in ('captured_2310', 'matrix_cells')}, indent=1)[:3000])
print('modules', len(keys), 'K2048', len(k2048), 'K6144', len(k6144), 'missing_down', missing_down)
print('phase', phase)
print('p187', p187, 'pct', pct, 'class', p187_class, 'bounds', qs)
print('ext', ext_rows)
