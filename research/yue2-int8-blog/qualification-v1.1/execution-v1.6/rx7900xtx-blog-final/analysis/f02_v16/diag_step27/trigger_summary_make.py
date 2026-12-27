#!/usr/bin/env python3
"""F02 step-27 trigger: consolidated machine-readable summary."""
import json
from pathlib import Path
F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
D = F / 'analysis' / 'f02_v16' / 'diag_step27'
td = json.loads((D / 'trigger_detail.json').read_text())
cmp = json.loads((D / 'diag_compare.json').read_text())
meta = {a: json.loads((D / f'out_{a}' / 'meta.json').read_text()) for a in ('R','B0','B1')}
c0 = td['channels'][0]
block_u16 = c0['x_u16']; block_f32 = c0['x_f32']
out = {
  'schema': 'yue2-v16-f02-step27-trigger-summary/1',
  'diag_equivalence': {'diag_logits_vs_primary': cmp['diag_logits_vs_primary'],
                       'note': 'capture=False eager logits equal primary graph logits for all arms indices 0..30' },
  'first_difference_step': 27,
  'first_difference_quant_call': {'call_index': td['call_index'], 'ord': td['ord'], 'slot': td['slot'],
                                   'step': td['step'], 'K': td['K'], 'nblocks': td['nblocks']},
  'first_difference_location': {'block': 24, 'channel': 11, 'flat_index_in_call': 3083,
                                 'description': 'block 24 amax channel (index 3072+11) of layer-26 down_proj activation quantization'}, 
  'state_before_trigger': {'layers_0_to_25_all_captured_tensors_equal': True,
                            'layer_26_in_norm1_qkv_o_gate_up_down_in_equal': True,
                            'first_step_any_cap_diff_R_vs_B0': 27,
                            'first_step_layers_at_first': {k: v['first_step_layers'] for k, v in cmp['caps_R_vs_B0'].items()}},
  'bf16_amax_channel_11': {'x_block_u16': block_u16, 'x_block_f32': block_f32,
                           'exact_f64_sum': -2.2734374160063453,
                           'bf16_midpoint': -2.2734375,
                           'exact_minus_midpoint': 8.399365469813347e-08,
                           'R_exact_f32_after_f64_matmul': -2.2734375,
                           'R_exact_bf16_u16': 49170, 'R_exact_bf16_value': -2.28125,
                           'B0_fp32_butterfly_pre_bf16': -2.273437261581421,
                           'B0_bf16_u16': 49169, 'B0_bf16_value': -2.265625,
                           'B1_fp64_butterfly_pre_bf16': -2.2734375,
                           'B1_bf16_u16': 49170, 'B1_bf16_value': -2.28125,
                           'oracle_bf16_u16': 49169, 'oracle_bf16_value': -2.265625},
  'scale_effect': {'amax_ref': 2.28125, 'amax_b0_oracle': 2.265625,
                   'scale_ref': 0.01796259917318821, 'scale_b0_oracle': 0.017839567735791206,
                   'scale_rel_diff_b0_vs_ref': 0.006896548123762405,
                   'codes_differ_block24_of_128': 53, 'codes_differ_whole_call': 53,
                   'other_blocks_differ': 0, 'n_code_diff_calls_step27': 5},
  'oracle_validation_trigger_call': {'oracle_vs_R_code_mismatch': 53, 'oracle_vs_R_scale_mismatch': 1,
                                       'oracle_vs_B0_code_mismatch': 0, 'oracle_vs_B0_scale_mismatch': 0,
                                       'oracle_vs_B1_code_mismatch': 53,
                                       'conclusion': 'R_oracle agrees with B0 exactly; R_exact/B1 carry a double-rounding error'},
  'simulation_validation_trigger_call': td['sim_matches_captured'],
  'propagation_after_trigger': {'step27_layer27_counts': {'in': 295, 'norm1': 255, 'qproj': 1317, 'qrope': 1242, 'attn_out': 1012, 'oproj': 1367, 'xmid': 606, 'norm2': 552, 'gate': 4388, 'up': 4621, 'down_in': 5127, 'down': 1426},
                                 'step28_only_layer27_attn_diff_with_equal_qkv': True,
                                 'kv_cache_diff_layers_at_27_28_30': [27],
                                 'downstream_code_diff_calls': [2939,2940,2941,2942,3049,3050,3051,3158,3159,3160,3267,3268,3269],
                                 'downstream_calls_all_have_differing_input': True},
  'conclusion': 'single activation-quantization amax/scale event at step 27 layer26 down_proj block24 ch11; reference (R_exact) double rounding is the cause; B0 agrees with R_oracle; propagates via layer27 hidden+KV to logits at step 27 and onward'
}
(D / 'trigger_summary.json').write_text(json.dumps(out, indent=2) + '\n')
print('wrote trigger_summary.json')
