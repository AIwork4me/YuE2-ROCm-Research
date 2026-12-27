#!/usr/bin/env python3
"""F05 v1.6 ASR probe: instrumented PERScorer replay on RX 7900 XTX (WSL2).

Reuses the frozen evaluator's own mot_infer.eval_worker.PERScorer on the exact
v1.4 per-candidate MP3s and the frozen configs/evaluation.json, exactly like
v1.5 analysis/f06/experiments/f06_asr_probe.py.

Adds (v1.6 F05):
  * full environment identity, versions, attention backend, thread/deterministic state
  * per generate call: batch membership, input shapes, padding lengths, attention mask,
    feature mask, prompt token hash, ASR feature hash, decoding order
  * continuation token ids (analysis-only npz), first-token comparisons happen offline
  * top1/top2 logit margin per generated step (stateless LogitsProcessor; scores unchanged)
  * audio hashes (FLAC/PCM24/MP3 from the frozen audit; decoded waveform and feature from this run)

PRIVACY: raw transcript text is NEVER written to the JSON. Only sha256(text) and
character length. Continuation token ids go to an analysis-only .npz file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EVAL_ROOT = Path('/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm')
SCORES = Path('/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/scores/B')
CANDROOT = Path('/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B')
AUDIT = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/ASR_CROSS_PLATFORM_AUDIT.csv')

ENV_KEYS = [
    'OMP_NUM_THREADS', 'OMP_WAIT_POLICY', 'GOMP_SPINCOUNT', 'KMP_BLOCKTIME',
    'FLASH_ATTENTION_TRITON_AMD_ENABLE', 'HF_HOME', 'XDG_CACHE_HOME', 'NUMBA_CACHE_DIR',
    'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'VLLM_CACHE_ROOT',
    'CUDA_CACHE_PATH', 'YUE2_EVAL_CACHE', 'MIOPEN_USER_DB_PATH', 'MIOPEN_CUSTOM_CACHE_DIR',
    'MIOPEN_FIND_MODE', 'SGLANG_USE_ROCM_CUDNN_BENCHMARK', 'TORCH_BLAS_PREFER_HIPBLASLT',
    'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY', 'VLLM_NO_USAGE_STATS',
    'DO_NOT_TRACK', 'TOKENIZERS_PARALLELISM', 'VLLM_WORKER_MULTIPROC_METHOD',
    'PYTHONDONTWRITEBYTECODE', 'PYTHONNOUSERSITE', 'PATH', 'PYTHONPATH', 'MOT_BUNDLE',
    'VLLM_HOST_IP', 'GLOO_SOCKET_IFNAME', 'NCCL_SOCKET_IFNAME', 'WSB_ROCM_TORCH_OVERRIDE',
    'WSB_ROCM_ASR_BATCH', 'WSB_EVAL_ROOT', 'YUE2_ROOT', 'YUE2_QUAL_STATE', 'YUE2_PYTHON',
    'HSA_OVERRIDE_GFX_VERSION', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES',
    'LD_LIBRARY_PATH', 'ROCM_HOME', 'VIRTUAL_ENV', 'PYTHONHOME', 'ROCM_PATH', 'HIP_PATH',
]


def utcnow():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_np(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def build_plan(groups, inner, repeats):
    """Consecutive-block chunk batching, exactly as qwen_asr._infer_asr_transformers does
    (one chunk per audio because MAX_ASR_INPUT_SECONDS=1200 > every song length)."""
    plan = []
    for gi, g in enumerate(groups):
        slots = g['slots']
        n = len(slots)
        for rep in range(repeats):
            for bi in range(0, n, inner):
                batch = slots[bi:bi + inner]
                plan.append({'group': g['name'], 'group_index': gi, 'repeat': rep,
                             'batch_index': bi // inner, 'slots': batch})
    return plan


class MarginCapture:
    """Stateless LogitsProcessor: records top1/top2 logit values per step, returns scores unchanged."""
    def __init__(self):
        self.vals = []   # list of GPU tensors [B,2]
        self.idxs = []   # list of GPU tensors [B,2]

    def __call__(self, input_ids, scores):
        import torch
        with torch.no_grad():
            top = torch.topk(scores, k=2, dim=-1)
            self.vals.append(top.values.detach())
            self.idxs.append(top.indices.detach())
        return scores

    def arrays(self):
        import torch
        if not self.vals:
            return None
        v = torch.stack(self.vals, dim=0).float().cpu().numpy()   # [S, B, 2]
        i = torch.stack(self.idxs, dim=0).cpu().numpy()             # [S, B, 2]
        return {'top1_val': v[:, :, 0], 'top2_val': v[:, :, 1],
                'margin': v[:, :, 0] - v[:, :, 1], 'top1_idx': i[:, :, 0], 'top2_idx': i[:, :, 1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text())
    condition = spec['condition']
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = out_path.with_suffix('.npz')

    os.environ.setdefault('WSB_ROCM_TORCH_OVERRIDE', '1')
    sys.path.insert(0, str(EVAL_ROOT / 'src'))
    sys.path.insert(0, str(EVAL_ROOT / 'vendor'))

    import torch
    import transformers
    from importlib.metadata import version as pkg_version

    def pkg(n):
        try:
            return pkg_version(n)
        except Exception:
            return None

    from mot_infer.eval_worker import configure, PERScorer
    configure(EVAL_ROOT)

    stamp = {
        'schema': 'yue2-v16-f05-probe-stamp/1',
        'condition': condition,
        'phase': spec.get('phase', ''),
        'stage': spec.get('stage', ''),
        'started_utc': utcnow(),
        'python': sys.version.split()[0],
        'python_executable': sys.executable,
        'platform': platform.platform(),
        'torch': torch.__version__,
        'transformers': transformers.__version__,
        'tokenizers': pkg('tokenizers'),
        'qwen_asr': pkg('qwen-asr'),
        'numpy': np.__version__,
        'accelerate': pkg('accelerate'),
        'librosa': pkg('librosa'),
        'soundfile': pkg('soundfile'),
        'torchaudio': pkg('torchaudio'),
        'triton': pkg('triton'),
        'flash_attn': pkg('flash-attn'),
        'gpu': torch.cuda.get_device_name(0),
        'gcn_arch': torch.cuda.get_device_properties(0).gcnArchName,
        'hip': getattr(torch.version, 'hip', None),
        'gpu_total_memory': int(torch.cuda.get_device_properties(0).total_memory),
        'env': {k: os.environ.get(k) for k in ENV_KEYS},
        'env_sha256': sha256_bytes(json.dumps(sorted(os.environ.items())).encode('utf-8')),
        'cwd': os.getcwd(),
        'deterministic_requested': bool(spec.get('deterministic', False)),
        'capture_margins': bool(spec.get('capture_margins', True)),
        'evaluator_root': str(EVAL_ROOT),
        'config_per': None,
    }

    full_env = dict(os.environ)
    (out_path.with_suffix('.env.json')).write_text(json.dumps(full_env, indent=1, ensure_ascii=False) + '\n')

    # Optional torch determinism (test condition).
    if spec.get('deterministic', False):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    stamp['torch_deterministic_enabled'] = bool(torch.are_deterministic_algorithms_enabled())
    stamp['torch_num_threads'] = int(torch.get_num_threads())
    stamp['torch_num_interop_threads'] = int(torch.get_num_interop_threads())

    config = json.loads((EVAL_ROOT / 'configs/evaluation.json').read_text())
    stamp['config_per'] = config['per']
    stamp['evaluation_config_sha256'] = sha256_file(EVAL_ROOT / 'configs/evaluation.json')

    # ---- rows / audit hashes ----
    per_rows = [json.loads(l) for l in open(SCORES / 'per_song.jsonl')]
    by_slot = {}
    for r in per_rows:
        by_slot['B_p%03d_c%d' % (r['prompt_index'], r['candidate_index'])] = r
    import csv
    audit = {r['slot_id']: r for r in csv.DictReader(open(AUDIT))}

    spec_slots = []
    for g in spec['groups']:
        for s in g['slots']:
            if s not in spec_slots:
                spec_slots.append(s)
    missing = [s for s in spec_slots if s not in by_slot]
    if missing:
        raise SystemExit('missing slots: %r' % missing)

    inner = int(os.environ.get('WSB_ROCM_ASR_BATCH', '1'))
    expected_inner = spec.get('expected_wsb_rocm_asr_batch')
    stamp['wsb_rocm_asr_batch_env'] = os.environ.get('WSB_ROCM_ASR_BATCH')
    stamp['inner_batch'] = inner
    stamp['expected_inner'] = expected_inner
    if expected_inner is not None and int(expected_inner) != inner:
        raise SystemExit('WSB_ROCM_ASR_BATCH=%r != spec expected %r' % (inner, expected_inner))
    repeats = int(config['per']['asr_repeats'])
    plan = build_plan(spec['groups'], inner, repeats)

    out = {'schema': 'yue2-v16-f05-probe/1', 'condition': condition, 'spec': spec,
           'stamp': stamp, 'groups': [], 'calls': [], 'hashes': {}, 'errors': [],
           'status': 'RUNNING'}

    def save_out():
        tmp = out_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
        tmp.replace(out_path)

    save_out()

    # ---- load model via the evaluator's own PERScorer ----
    torch.manual_seed(config['seed'])
    t_load = time.time()
    scorer = PERScorer(EVAL_ROOT, config)
    stamp['load_seconds'] = round(time.time() - t_load, 2)
    stamp['rocm_asr_internal_batch'] = getattr(scorer, 'rocm_asr_internal_batch', None)
    if stamp['rocm_asr_internal_batch'] != inner:
        raise SystemExit('PERScorer internal batch %r != env inner %r' % (stamp['rocm_asr_internal_batch'], inner))

    if spec.get('empty_cache', False):
        _orig_transcribe = scorer.model.transcribe
        def _transcribe_wrap(*ta, **tk):
            import gc
            torch.cuda.empty_cache()
            gc.collect()
            _out = _orig_transcribe(*ta, **tk)
            torch.cuda.empty_cache()
            gc.collect()
            return _out
        scorer.model.transcribe = _transcribe_wrap
        stamp['empty_cache_after_transcribe'] = True

    mdl = scorer.model.model
    # attention backend / config introspection
    attn_impl = getattr(mdl.config, '_attn_implementation', None)
    stamp['attn_implementation'] = str(attn_impl)
    sub_attn = {}
    for nm, mod in mdl.named_modules():
        cfg = getattr(mod, 'config', None)
        if cfg is not None and hasattr(cfg, '_attn_implementation'):
            sub_attn[nm or '<root>'] = str(cfg._attn_implementation)
    stamp['attn_implementation_by_module'] = sub_attn
    stamp['model_dtype'] = str(getattr(mdl, 'dtype', None))
    stamp['flash_attn_modules_loaded'] = sorted(k for k in sys.modules if 'flash_attn' in k)[:20]
    stamp['model_class'] = type(mdl).__name__

    gen_cfg = getattr(mdl, 'generation_config', None)
    eos = getattr(gen_cfg, 'eos_token_id', None)
    if eos is None:
        eos = getattr(mdl.config, 'eos_token_id', None)
    if isinstance(eos, (list, tuple)):
        eos_ids = [int(x) for x in eos]
    elif eos is None:
        eos_ids = []
    else:
        eos_ids = [int(eos)]
    tok = getattr(scorer.model.processor, 'tokenizer', None)
    if tok is not None and getattr(tok, 'eos_token_id', None) is not None:
        e = tok.eos_token_id
        if isinstance(e, (list, tuple)):
            eos_ids = sorted(set(eos_ids) | {int(x) for x in e})
        else:
            eos_ids = sorted(set(eos_ids) | {int(e)})
    stamp['eos_token_ids'] = eos_ids
    stamp['generation_config'] = {
        'do_sample': getattr(gen_cfg, 'do_sample', None),
        'temperature': getattr(gen_cfg, 'temperature', None),
        'max_new_tokens': getattr(gen_cfg, 'max_new_tokens', None),
        'num_beams': getattr(gen_cfg, 'num_beams', None),
        'repetition_penalty': getattr(gen_cfg, 'repetition_penalty', None),
        'pad_token_id': getattr(gen_cfg, 'pad_token_id', None),
    }
    eos_set = set(eos_ids)

    # ---- instrumentation state ----
    state = {'cursor': 0, 'calls': [], 'tokens': {}, 'margins': {}, 'top1': {},
             'masks': {}, 'npz': {}}

    prev_generate = mdl.generate
    from transformers import LogitsProcessorList

    def wrapped_generate(*a, **kw):
        ci = state['cursor']
        state['cursor'] += 1
        pl = plan[ci] if ci < len(plan) else None
        input_ids = kw.get('input_ids')
        if input_ids is None and a:
            input_ids = a[0]
        attention_mask = kw.get('attention_mask')
        input_features = kw.get('input_features')
        feature_attention_mask = kw.get('feature_attention_mask')

        rec = {'call_index': ci, 'group': pl['group'] if pl else None,
               'repeat': pl['repeat'] if pl else None,
               'batch_index': pl['batch_index'] if pl else None,
               'slots': list(pl['slots']) if pl else None,
               'batch_size': int(input_ids.shape[0]),
               'input_ids_shape': [int(x) for x in input_ids.shape],
               'attention_mask_dtype': str(attention_mask.dtype) if attention_mask is not None else None,
               'input_features_dtype': str(input_features.dtype) if input_features is not None else None}

        ids_cpu = input_ids.detach().to('cpu').numpy()
        if attention_mask is not None:
            am_cpu = attention_mask.detach().to('cpu').to(torch.int64).numpy()
        else:
            am_cpu = np.ones_like(ids_cpu, dtype=np.int64)
        B, L = ids_cpu.shape
        sums = am_cpu.sum(axis=1)
        rec['attention_mask_sums'] = [int(x) for x in sums]
        rec['padding_lengths'] = [int(L - x) for x in sums]
        rec['attention_mask_sha256'] = sha256_bytes(am_cpu.tobytes())
        rec['padding_side'] = ('left' if int(am_cpu[0, 0]) == 0 and int(sums[0]) == int(am_cpu[0, -1])
                               else ('right' if int(am_cpu[0, -1]) == 0 and int(am_cpu[0, 0]) == 1 else 'mixed/none'))
        rec['prompt_token_counts'] = [int(x) for x in sums]
        rec['prompt_token_sha256'] = [sha256_bytes(ids_cpu[b][am_cpu[b].astype(bool)].astype(np.int64).tobytes())
                                      for b in range(B)]

        if input_features is not None:
            fcpu = input_features.detach().to('cpu')
            rec['input_features_shape'] = [int(x) for x in fcpu.shape]
            if feature_attention_mask is not None:
                fm_cpu = feature_attention_mask.detach().to('cpu').to(torch.int64).numpy()
                rec['feature_attention_mask_sums'] = [int(x) for x in fm_cpu.sum(axis=1)]
                rec['feature_attention_mask_sha256'] = sha256_bytes(fm_cpu.tobytes())
                rec['feature_max_frames'] = int(fm_cpu.shape[1])
            else:
                fm_cpu = np.ones((B, fcpu.shape[-1]), dtype=np.int64)
                rec['feature_attention_mask_sums'] = [int(fcpu.shape[-1])] * B
            # sane orientation: [B, 128, T]
            if fcpu.shape[1] == 128:
                fvals = fcpu
                rec['feature_orientation'] = 'B,mel,T'
            elif fcpu.shape[2] == 128:
                fvals = fcpu.permute(0, 2, 1)
                rec['feature_orientation'] = 'B,T,mel'
            else:
                fvals = fcpu
                rec['feature_orientation'] = 'unknown'
            arr = fvals.contiguous().view(torch.int16).numpy()   # bfloat16 bits
            fh = []
            for b in range(B):
                m = fm_cpu[b].astype(bool)
                fh.append(sha256_bytes(arr[b][:, m].tobytes()))
            rec['asr_feature_sha256'] = fh
            rec['input_features_padded_sha256'] = sha256_bytes(arr.tobytes())

        # keep actual masks for the first repeat's calls only (analysis-only npz)
        if ci < repeats * max(1, sum(1 for p in plan if p['repeat'] == 0)):
            if pl is not None and pl['repeat'] == 0:
                state['npz']['attn_mask::%d' % ci] = am_cpu.astype(np.int32)
                state['npz']['input_ids::%d' % ci] = ids_cpu.astype(np.int32)
                if input_features is not None and feature_attention_mask is not None:
                    state['npz']['feature_mask::%d' % ci] = feature_attention_mask.detach().to('cpu').to(torch.int64).numpy().astype(np.int32)

        # margins: attach stateless LogitsProcessor; scores unchanged
        cap = None
        if spec.get('capture_margins', True):
            cap = MarginCapture()
            kw['logits_processor'] = LogitsProcessorList([cap])

        t0 = time.time()
        outputs = prev_generate(*a, **kw)
        rec['generate_seconds'] = round(time.time() - t0, 1)

        seqs = outputs.sequences if hasattr(outputs, 'sequences') else outputs[0]
        seqs_np = seqs.detach().cpu().numpy()
        prompt_len = int(input_ids.shape[1])
        cont = seqs_np[:, prompt_len:]
        W = int(cont.shape[1])
        rec['continuation_shape'] = [int(cont.shape[0]), W]

        rec['per_row'] = []
        for b in range(B):
            toks = cont[b].astype(np.int64)
            eos_idx = None
            for j in range(toks.shape[0]):
                if int(toks[j]) in eos_set:
                    eos_idx = j
                    break
            valid_len = (eos_idx + 1) if eos_idx is not None else W
            valid = toks[:valid_len].astype(np.int32)
            slot = pl['slots'][b] if pl else None
            key = '%s|%d' % (slot, pl['repeat'] if pl else -1)
            state['tokens'][key] = valid
            rec['per_row'].append({
                'slot': slot,
                'valid_token_count': int(valid_len),
                'tensor_token_count': W,
                'eos_seen': bool(eos_idx is not None),
                'eos_index': (int(eos_idx) if eos_idx is not None else None),
                'padding_tokens_after_eos': int(W - valid_len),
                'continuation_token_sha256': sha256_bytes(valid.astype(np.int32).tobytes()),
                'first_token_id': int(valid[0]) if len(valid) else None,
                'last_token_id': int(valid[-1]) if len(valid) else None,
            })

        if cap is not None:
            arr = cap.arrays()
            if arr is not None:
                rec['margin_steps'] = int(arr['margin'].shape[0])
                for b in range(B):
                    slot = pl['slots'][b] if pl else None
                    key = '%s|%d' % (slot, pl['repeat'] if pl else -1)
                    vlen = rec['per_row'][b]['valid_token_count']
                    m = arr['margin'][:vlen, b].astype(np.float32)
                    i1 = arr['top1_idx'][:vlen, b].astype(np.int32)
                    state['margins'][key] = m
                    state['top1'][key] = i1
                    # sanity: top1 argmax should match generated token
                    matches = int((i1 == cont[b][:vlen]).sum()) if vlen else 0
                    rec['per_row'][b]['margin_first'] = float(m[0]) if vlen else None
                    rec['per_row'][b]['margin_min'] = float(m.min()) if vlen else None
                    rec['per_row'][b]['margin_mean'] = float(m.mean()) if vlen else None
                    rec['per_row'][b]['margin_argmin_step'] = int(m.argmin()) if vlen else None
                    rec['per_row'][b]['top1_eq_generated'] = matches
                    rec['per_row'][b]['top1_eq_generated_frac'] = (float(matches) / vlen) if vlen else None

        state['calls'].append(rec)
        log = {'call': ci, 'repeat': rec['repeat'], 'batch_index': rec['batch_index'],
               'batch_size': rec['batch_size'], 'slots': rec['slots'],
               'generate_seconds': rec.get('generate_seconds'),
               'gen_tokens': [x['valid_token_count'] for x in rec['per_row']]}
        print(json.dumps(log), flush=True)
        return outputs

    mdl.generate = wrapped_generate

    # ---- run groups sequentially (same calling protocol as eval_worker.run) ----
    def describe_result(slot, res, pl_call):
        rr = []
        for rep in res.get('asr_repeats', []):
            raw = rep.get('raw_chunks') or []
            text = rep.get('text') or ''
            rr.append({
                'repeat': rep.get('repeat'),
                'per': rep.get('per'),
                'edits': rep.get('edits'),
                'hyp_phonemes': len(rep.get('phonemes') or []),
                'language': rep.get('language'),
                'text_sha256': sha256_text(text),
                'text_chars': len(text),
                'scorer_generated_tokens': int(sum(int(c.get('generated_tokens', 0)) for c in raw)),
                'finish_reasons': sorted({str(c.get('finish_reason')) for c in raw}),
                'truncated_scorer': bool(rep.get('truncated')),
                'raw_chunks': [{'text_sha256': sha256_text(c.get('text') or ''),
                                'text_chars': len(c.get('text') or ''),
                                'generated_tokens': int(c.get('generated_tokens', 0)),
                                'finish_reason': c.get('finish_reason')} for c in raw],
            })
        return {'slot_id': slot, 'id': by_slot[slot].get('id'),
                'per': res.get('per'), 'edits': res.get('edits'),
                'reference_phonemes': res.get('reference_phonemes'),
                'first_pass_edits': res.get('first_pass_edits'),
                'first_pass_per': res.get('first_pass_per'),
                'selected_asr_repeat': res.get('selected_asr_repeat'),
                'truncated_repeats': res.get('truncated_repeats'),
                'truncated': res.get('truncated'),
                'repeats': rr}

    overall_t0 = time.time()
    abort = False
    for gi, g in enumerate(spec['groups']):
        slots = g['slots']
        rows = [by_slot[s] for s in slots]
        t0 = time.time()
        try:
            results = scorer.score_batch(rows)
        except Exception as exc:
            tb = traceback.format_exc()
            err = {'group': g['name'], 'group_index': gi, 'error': '%s: %s' % (type(exc).__name__, exc),
                   'traceback': tb[-4000:],
                   'cuda_max_memory_allocated': int(torch.cuda.max_memory_allocated()) if torch.cuda.is_initialized() else None,
                   'cuda_memory_allocated': int(torch.cuda.memory_allocated()) if torch.cuda.is_initialized() else None}
            out['errors'].append(err)
            print('ERROR', json.dumps(err)[:2000], flush=True)
            abort = True
            break
        secs = time.time() - t0
        gl = {'name': g['name'], 'slots': slots, 'seconds': round(secs, 1), 'results': []}
        for s, res in zip(slots, results):
            gl['results'].append(describe_result(s, res, None))
        out['groups'].append(gl)
        out['calls'] = state['calls']
        out['status'] = 'RUNNING'
        save_out()
        print(json.dumps({'group': g['name'], 'seconds': round(secs, 1),
                          'summary': [(x['slot_id'], round(100 * x['per'], 2), x['edits'],
                                       x['repeats'][0]['scorer_generated_tokens']) for x in gl['results']]}), flush=True)

    # ---- audio hashes (decoded waveform; mp3 file; flac file) ----
    from qwen_asr.inference.utils import normalize_audios
    for s in spec_slots:
        a = audit.get(s, {})
        row = by_slot[s]
        mp3 = row['audio_path']
        h = {'mp3_path': mp3,
             'prepared_mp3_sha256_audit_D': a.get('prepared_mp3_sha256_D'),
             'flac_sha256_audit_D': a.get('flac_sha256_D'),
             'pcm24_samples_sha256_audit_D': a.get('pcm24_samples_sha256_D'),
             'audio_sha256_ledger_D': row.get('audio_sha256')}
        try:
            h['mp3_file_sha256'] = sha256_file(mp3)
            h['mp3_file_matches_audit'] = (h['mp3_file_sha256'] == a.get('prepared_mp3_sha256_D'))
        except Exception as e:
            h['mp3_error'] = str(e)
        try:
            fp = CANDROOT / s / 'audio.flac'
            h['flac_file_sha256'] = sha256_file(fp)
            h['flac_file_matches_audit'] = (h['flac_file_sha256'] == a.get('flac_sha256_D'))
        except Exception as e:
            h['flac_error'] = str(e)
        try:
            wav = normalize_audios([mp3])[0]
            wav = np.ascontiguousarray(wav, dtype=np.float32)
            h['decoded_waveform_sha256'] = sha256_bytes(wav.tobytes())
            h['decoded_waveform_samples'] = int(wav.shape[0])
            h['decoded_waveform_duration_s'] = round(float(wav.shape[0]) / 16000.0, 3)
            h['decoded_waveform_dtype'] = 'float32'
        except Exception as e:
            h['waveform_error'] = str(e)
        out['hashes'][s] = h

    # ---- npz (tokens + margins + first-repeat masks) ----
    npz = {}
    for k, v in state['tokens'].items():
        npz['tokens::' + k] = v
    for k, v in state['margins'].items():
        npz['margin::' + k] = v
    for k, v in state['top1'].items():
        npz['top1::' + k] = v
    for k, v in state['npz'].items():
        npz['first_repeat__' + k] = v
    np.savez_compressed(npz_path, **npz)

    out['calls'] = state['calls']
    out['status'] = 'ERROR' if abort else 'COMPLETE'
    out['stamp']['finished_utc'] = utcnow()
    out['stamp']['total_seconds'] = round(time.time() - overall_t0, 1)
    out['stamp']['cuda_max_memory_allocated'] = int(torch.cuda.max_memory_allocated())
    out['stamp']['cuda_memory_allocated'] = int(torch.cuda.memory_allocated())
    out['npz_path'] = str(npz_path)
    out['plan'] = plan
    out['stamp']['n_plan'] = len(plan)
    out['stamp']['n_calls_observed'] = state['cursor']
    if state['cursor'] != len(plan):
        out['errors'].append({'error': 'plan/call mismatch', 'plan': len(plan), 'observed': state['cursor']})
        out['status'] = 'ERROR'
    save_out()
    print('DONE', condition, out['status'], out_path, flush=True)
    return 0 if out['status'] == 'COMPLETE' else 2


if __name__ == '__main__':
    raise SystemExit(main())
