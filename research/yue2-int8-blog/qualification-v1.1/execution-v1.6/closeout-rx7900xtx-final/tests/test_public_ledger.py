"""Synthetic regression tests for the strict numeric-only closeout package."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_public_ledger as builder
import scan_strict


class RedactionTests(unittest.TestCase):
    def test_candidate_projection_drops_text_and_digests(self):
        row = {'arm': 'B', 'prompt_index': '1', 'candidate_index': '0', 'seed': '831019', 'slot_id': 'B_p001_c0',
               'audio_sha256': 'a' * 64, 'audio_seconds': '100.5', 'asr_best_repeat': '0', 'asr_edits': '10',
               'asr_ref_phonemes': '100', 'asr_hyp_phonemes': '105', 'per': '0.1', 'songbench': '6.5', 'mulan': '0.5',
               'allmusiccaps': '0.4', 'selected': 'True', 'selection_id': 's', 'evaluator_id': 'e', 'config_id': 'c',
               'status': 'partial', 'missing_reason': 'missing_metrics:Q3O', 'campaign_id': 'x', 'runtime_fingerprint': 'f',
               'evaluator_identity': 'g', 'q3o': '', 'text': 'PRIVATE LYRICS', 'lyrics': 'PRIVATE',
               'texts': ['PRIVATE'], 'prompt_sha256': 'b' * 64, 'token_ids': [1, 2, 3], 'llm_token_ids': [4, 5]}
        out = builder.project_candidate(row)
        self.assertNotIn('text', out); self.assertNotIn('lyrics', out); self.assertNotIn('texts', out)
        self.assertNotIn('prompt_sha256', out); self.assertNotIn('token_ids', out); self.assertNotIn('llm_token_ids', out)
        self.assertEqual(out['slot_id'], 'B_p001_c0'); self.assertEqual(out['asr_edits'], 10); self.assertTrue(out['selected'])
        self.assertEqual(out['q3o_present'], False)
        builder.assert_clean_object(out, 'candidate')

    def test_asr_projection_drops_record_digest(self):
        row = {'slot_id': 'B_p001_c0', 'prompt_index': '1', 'candidate_index': '0', 'seed': '1', 'repeat_index': '0',
               'asr_backend': 'native', 'audio_sha256': 'a', 'prepared_mp3_sha256': 'b', 'runtime_fingerprint': 'c',
               'edits': '10', 'reference_phonemes': '100', 'hyp_phonemes': '105', 'per': '0.1', 'empty': 'False',
               'truncated': 'False', 'finish_reason': 'stop', 'generated_tokens': '50', 'valid_tokens': '50',
               'status': 'complete', 'text': 'PRIVATE ASR TEXT', 'raw_text': 'PRIVATE', 'private_record_sha256': 'd' * 64}
        out = builder.project_asr(row)
        self.assertNotIn('text', out); self.assertNotIn('raw_text', out); self.assertNotIn('private_record_sha256', out)
        self.assertEqual(out['edits'], 10); self.assertEqual(out['per'], 0.1); builder.assert_clean_object(out, 'asr')

    def test_generation_and_metric_projection_keep_only_numeric_fields(self):
        gen = {'slot_id': 'B_p000_c0', 'prompt_index': '0', 'candidate_index': '0', 'seed': '1', 'arm': 'B', 'campaign_id': 'c',
               'status': 'success', 'attempts_used': '1', 'audio': {'frames': '48000', 'sample_rate': '48000', 'flac_sha256': 'a' * 64},
               'flac_pcm24_sha256': 'b' * 64, 'client_wall_s': '1.0', 'server_inference_s': '0.9',
               'yue2_timing': {'abc': {'seconds': '0.1'}, 'semantic': {'seconds': '0.8', 'transition_seconds': '0.0'}},
               'yue2_stage_seconds': {'yue2_audio_seconds': '1.0', 'yue2_nar_seconds': '0.1', 'yue2_vae_decode_seconds': '0.1', 'yue2_vae_write_seconds': '0.0', 'yue2_vae_seconds': '0.1'},
               'stop': {'abc': {'budget': 4096, 'content_tokens': 1, 'output_tokens': 1, 'eos': True, 'truncated': False, 'stop_reason': 'eos'},
                        'semantic': {'budget': 9000, 'content_tokens': 2, 'output_tokens': 2, 'eos': True, 'truncated': False, 'stop_reason': 'eos'}},
               'peak_memory_mb': 1.0, 'config_hash': 'h', 'runtime_identity': {'extension_name': 'e', 'quant_dispatch': {'extension_version': 'v', 'mode': 'fused', 'fused': True, 'quant_ref': 'exact', 'symbol': 'quantize_act_h128'}},
               'effective_request': {'cfg_scale': 1.0}, 'artifacts': {'audio.flac': 'PRIVATE PATH'}}
        out = builder.project_generation(gen)
        self.assertEqual(out['audio_frames'], 48000); self.assertEqual(out['client_wall_s'], 1.0); self.assertNotIn('artifacts', out); self.assertNotIn('effective_request', out)
        builder.assert_clean_object(out, 'generation')
        met = {'slot_id': 'B_p000_c0', 'prompt_index': '0', 'candidate_index': '0', 'metric': 'MuQ-MuLan', 'value': '0.5', 'numerator': None, 'denominator': None,
               'unit': 'cosine', 'status': 'complete', 'config_id': 'c', 'evaluator_id': 'e', 'sub_scores': {'mulan': 0.5}, 'text': 'PRIVATE'}
        out = builder.project_metric(met)
        self.assertEqual(json.loads(out['sub_scores_json']), {'mulan': 0.5}); self.assertNotIn('text', out); builder.assert_clean_object(out, 'metric')

    def test_clean_object_rejects_nested_leaks_and_long_strings(self):
        for bad in ({'nested': [{'texts': ['PRIVATE']}]}, {'prompt_sha256': 'a' * 64}, {'x': 'A' * 801}, {'lyrics_private_sha256': 'b' * 64}):
            with self.assertRaises(ValueError):
                builder.assert_clean_object(bad, 'synthetic')
        builder.assert_clean_object({'n': 1, 'value': 0.5, 'id': 'B_p000_c0'}, 'clean')


class DedupeAndSelectionTests(unittest.TestCase):
    def test_duplicate_records_collapse_and_conflicts_fail(self):
        rows = [{'slot_id': 'a', 'v': 1}, {'slot_id': 'b', 'v': 2}, {'slot_id': 'a', 'v': 1}]
        out, dropped = builder.dedupe(rows, ['slot_id'], 'synthetic')
        self.assertEqual([r['slot_id'] for r in out], ['a', 'b']); self.assertEqual(dropped, 1)
        with self.assertRaises(ValueError):
            builder.dedupe([{'slot_id': 'a', 'v': 1}, {'slot_id': 'a', 'v': 2}], ['slot_id'], 'synthetic')

    def test_frozen_best_repeat_and_winner_tie_rules(self):
        repeats = [
            {'per': 0.2, 'edits': 2, 'hyp_phonemes': 10, 'reference_phonemes': 10, 'repeat_index': 0},
            {'per': 0.2, 'edits': 2, 'hyp_phonemes': 10, 'reference_phonemes': 10, 'repeat_index': 1},
            {'per': 0.3, 'edits': 3, 'hyp_phonemes': 7, 'reference_phonemes': 10, 'repeat_index': 2},
        ]
        self.assertEqual(builder.select_best_repeat(repeats)['repeat_index'], 0)
        cands = [
            {'per': 0.2, 'asr_edits': 2, 'asr_hyp_phonemes': 9, 'asr_ref_phonemes': 10, 'candidate_index': 1},
            {'per': 0.2, 'asr_edits': 2, 'asr_hyp_phonemes': 8, 'asr_ref_phonemes': 10, 'candidate_index': 0},
            {'per': 0.2, 'asr_edits': 3, 'asr_hyp_phonemes': 7, 'asr_ref_phonemes': 10, 'candidate_index': 0},
        ]
        self.assertEqual(builder.select_winner(cands)['candidate_index'], 1)
        self.assertEqual(builder.select_winner(cands)['asr_hyp_phonemes'], 9)
        tied = [dict(cands[0], asr_hyp_phonemes=9), dict(cands[1], asr_hyp_phonemes=9)]
        self.assertEqual(builder.select_winner(tied)['candidate_index'], 0)

    def test_synthetic_bootstrap_is_deterministic(self):
        pairs = []
        for gi, g in enumerate(['fixed_1024', 'fixed_2048', 'fixed_4096', 'natural']):
            for i in range(2):
                pairs.append({'pair_id': f'{g}-{i}', 'group': g, 'prompt_index': i, 'seed': i, 'language': 'en', 'block': 0, 'T_R_s': 2.0 + i, 'T_B_s': 1.5 + i})
        a = builder.bootstrap_f07(pairs); b = builder.bootstrap_f07(pairs)
        self.assertEqual(a, b); self.assertEqual(a['overall']['n_pairs'], 8); self.assertEqual(len(a['overall']['ci95_ratio_of_sums']), 2)


class ScannerTests(unittest.TestCase):
    def test_scanner_flags_raw_texts_token_ids_and_sha_digests(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'leak.json').write_text(json.dumps({'texts': ['PRIVATE'], 'prompt_sha256': 'a' * 64, 'nested': {'token_ids': [1, 2]}}), encoding='utf-8')
            (root / 'leak.csv').write_text('slot_id,title,ref_top1\nB_p000_c0,PRIVATE TITLE,55\n', encoding='utf-8')
            result = scan_strict.scan(root)
            self.assertGreater(result['findings_total'], 0)
            self.assertIn('banned_key', result['by_rule']); self.assertIn('banned_column', result['by_rule'])
            self.assertNotIn('PRIVATE', json.dumps(result))

    def test_scanner_accepts_clean_numeric_package(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'clean.json').write_text(json.dumps({'slot_id': 'B_p000_c0', 'per': 0.1, 'audio_sha256': 'a' * 64}), encoding='utf-8')
            (root / 'clean.csv').write_text('slot_id,prompt_index,per,selected\nB_p000_c0,0,0.1,True\n', encoding='utf-8')
            result = scan_strict.scan(root)
            self.assertEqual(result['findings_total'], 0, result)


if __name__ == '__main__':
    unittest.main()
