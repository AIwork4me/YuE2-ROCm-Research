#!/usr/bin/env python3
"""Write F/V16_F06_NATIVE_REPORT.md from the F06 v1.6 JSON deliverables."""
import json, os, hashlib, csv
from datetime import datetime, timezone

F = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final'
O = F + '/analysis/f06_v16'

def L(n):
    return json.load(open(O + '/' + n)) if os.path.exists(O + '/' + n) else None

def f4(x):
    return '—' if x is None else ('%.4f' % x)

def main():
    a = L('FROZEN_INPUT_AUDIT.json'); rep = L('REPRODUCTION_FROZEN.json')
    cap = L('SENSITIVITY_CAP8192.json'); ctx = L('SENSITIVITY_CAP_CONTEXTFILL.json')
    seg = L('SENSITIVITY_SEGMENTATION.json'); stp = L('SENSITIVITY_REPETITION_STOP.json')
    stp3 = L('SENSITIVITY_REPETITION_STOP_MIN3.json'); emp = L('SENSITIVITY_EMPTY_FORCE_LANGUAGE.json')
    mat = list(csv.DictReader(open(O + '/ROOT_CAUSE_MATRIX.csv', encoding='utf-8')))
    anom = [d['slot_id'] for d in a['anomaly_details']]
    ad = {d['slot_id']: d for d in a['anomaly_details']}
    E = seg['experiments'] if seg else {}
    s2a = E.get('S2_SEG30', {}); s2b = E.get('S2B_SEG60', {}); s3 = E.get('S3_LONG_CONTEXT30', {})
    s4 = (stp or {}).get('rows', {}); s4b = (stp3 or {}).get('rows', {}); s5 = (emp or {}).get('rows', {})
    en = a['enumeration']
    lines = []
    A = lines.append
    A('# V16 F06 — Native ROCm vLLM truncation / empty-output anomaly audit and sensitivity validation')
    A('')
    A('**Status: COMPLETE.** Campaign `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL` · workstream **F06** · owner `f06-native` (shared task `task-4`).')
    A('')
    A('**Machine verdict:** `F06_V16_COMPLETE_NO_EVALUATOR_DEFECT` · `evaluator_engineering_defect_found=false` · `formal_results_rerun_required=false` · 12 anomaly slots (8 truncated, 4 empty), selected cohort 2 truncated + 1 empty.')
    A('')
    A('**One-line answer:** the 8 all-4-truncated native-vLLM candidates are deterministic greedy decoder repetition loops, and the 4 empty candidates are the model\'s own 4-token `language None<asr_text>` ("empty audio") response. Frozen-input integrity passes 384/384 and the frozen-protocol replay reproduces all 48 anomaly-repeat rows token-for-token (48/48). Larger decode caps do not fix the loops (8/8 still `length` at 8192 and at the 16384 context limit; micro 2.573→4.944→7.068). Sensitivity (12 anomaly slots, exploratory): 30 s chunking gives micro 2.1785→0.3040 (10/12 better), 60 s 0.3260, context-conditioned 30 s 0.4684; vLLM repetition-stop trunc8 2.573→0.657 (mixed, 3 slots worse); forced language recovers 4/4 empties (1.0→0.1753). All of these are *new evaluator designs*, not fixes of an evaluator defect. **No evaluator engineering defect was found; the frozen v1.5 native PER record stands and no 384x4 rerun is required.**')
    A('')
    A('Evidence root: `F = .../qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`  ')
    A('Preregistration: `F/analysis/f06_v16/PREREGISTRATION_V16_F06.json`  ')
    A('Owner report: `F/V16_F06_NATIVE_REPORT.md`  ')
    A('Generated: ' + datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
    A('')
    A('---')
    A('')
    A('## 1. Scope, inputs, frozen protocol')
    A('')
    A('- Frozen native ledger: `F/asr_repeats_native_B.jsonl` sha256 `51c00f91c285b3704e799590d06231b11a0408bc7058797de8c7afd1199c8733` (1536 rows).')
    A('- Frozen candidate table: `F/candidate_scores_B.csv` sha256 `58b7a00cb9413dc5584d7304a1e4810274475bb4bfc88354e4ff7f458d72f551`; `F/asr_native_per_candidates.csv` sha256 `0beee8182a6d34f999e3af313dc46ca083faaf2a8f35721e8bb8a1bcf5c9e5e1`.')
    A('- Frozen audio manifest: `F/analysis/f05/native_wavs_manifest.json` sha256 `15c1844fdbf85a8fd1a42676dd3b912b3e87f5a20598da322799d9b6eede7863`; runtime fingerprint `38f00c7a…f5fa08294`.')
    A('- Frozen v1.5 native protocol: vLLM 0.36.0+rocm101 (V1 offline `LLM.generate`), Qwen3-ASR-1.7B snapshot `7278e1e7…d6e5`, bfloat16, `max_model_len=16384`, `max_num_seqs=1`, `seed=0`, `enable_prefix_caching=False`, `kv_cache_memory_bytes=2500000000`, `enforce_eager=False`; SamplingParams `temperature=0.0, max_tokens=4096`; prompt variant `sdk` sha256 `0f4c636e27aa9873c9cfdec51e4bebde56f2b7ee7f466b209f9225fcdfe3b52d`; audio = 16 kHz mono float32 from `qwen_asr.inference.utils.normalize_audios`, one chunk at the SDK 1200 s boundary; scoring = `parse_asr_output(raw_text, None)` → frozen `historical_per.PerScorer.tokens()` and `edit_distance`; `truncated = (finish_reason=="length")`; `empty = (hyp_phonemes==0)`.')
    A('- Work only added: `F/analysis/f06_v16/`, `F/scripts/v16_native*`, `F/V16_F06_NATIVE_REPORT.md`. No E/D file, no frozen ledger, no threshold and no selection was changed. All GPU work went through `state-v16/bin/v16q`.')
    A('')
    A('## 2. Independent anomaly enumeration (from the frozen 1536-row ledger)')
    A('')
    A('| class | repeats | slots (4/4 repeats) |')
    A('|---|---:|---|')
    A('| truncated (`finish_reason=length`, `eos=false`) | ' + str(en['truncated_repeats']) + ' | ' + ', '.join('`%s`' % s for s in en['truncated_slots_4of4']) + ' |')
    A('| empty (`hyp_phonemes=0`, `finish_reason=stop`, `eos=true`) | ' + str(en['empty_repeats']) + ' | ' + ', '.join('`%s`' % s for s in en['empty_slots']) + ' |')
    A('')
    A('- 384 slots × 4 repeats = 1536 rows; `all4_identical` text/token-ids/per = 384/384 (deterministic greedy); no partial truncation (no slot has 1–3 truncated repeats).')
    A('- Cross-check `asr_native_per_candidates.csv`: `truncated=true` 8 slots and `empty=true` 4 slots exactly equal the ledger enumeration; `all4_identical=true` 384/384. `candidate_scores_B.csv selected=true` = `selected_192_B.csv` slot set (192).')
    A('- **Selected cohort (192):** truncated = `B_p103_c0`, `B_p139_c1`; empty = `B_p120_c0` → exactly **2 truncated + 1 empty**. The 8 truncation slots are: `B_p012_c0`, `B_p053_c0`, `B_p090_c0`, `B_p101_c0`, `B_p103_c0`, `B_p105_c1`, `B_p135_c0`, `B_p139_c1`. The 4 empty slots are: `B_p120_c0`, `B_p120_c1`, `B_p125_c1`, `B_p188_c1`.')
    A('')
    A('### 2.1 Frozen baseline of the 12 anomaly slots')
    A('')
    A('| slot | class | sel | PER | edits/ref | hyp | gen tok | finish | eos | audio s | prompt tok | prompt+gen | language |')
    A('|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|')
    for s in anom:
        d = ad[s]
        A('| `%s` | %s | %s | %s | %d/%d | %d | %d | %s | %s | %.1f | %d | %d | %s |' % (
            s, 'trunc4' if d['kind'] == 'truncated_4of4' else 'empty', 'Y' if d['selected'] else '',
            f4(d['per']), d['edits'], d['reference_phonemes'], d['hyp_phonemes'], d['generated_tokens'],
            d['finish_reason'], str(d['eos']).lower(), d['audio_seconds'], d['prompt_tokens'], d['context_used'],
            repr(d['language']) if d['language'] == '' else d['language']))
    A('')
    A('## 3. Frozen-input audit (all 384 slots; all 12 anomalies detailed)')
    A('')
    A('### 3.1 Input audio integrity — PASS 384/384')
    A('')
    A('- FLAC SHA-256 recomputed from `state-v14/wsb/eval_views/B/<slot>/audio.flac` equals ledger `audio_sha256` for **384/384** (0 bad, 0 missing).')
    A('- Frozen preprocessed npy (`runtime-vllm101/f05_wavs/<slot>.npy`) SHA-256 equals `native_wavs_manifest.json: npy_sha256` for **384/384**; wav SHA equals `wav_sha256` **384/384**; `audio_sha256` equals manifest **384/384**; peaks/n_samples consistent; all finite.')
    A('- Totals: 1,387,656,576 samples = **86,728.7 s**; duration min 68.679 s, max 359.999 s, mean 225.9 s; **chunks=1 for 384/384** under `qwen_asr` `MAX_ASR_INPUT_SECONDS=1200`; none over 1200 s.')
    A('- `normalize_audios(flac)` recomputed for the 12 anomaly slots: **12/12 bit-equal** to the frozen npy (max abs diff 0.0, float32), each yields **1 chunk** at 1200 s. Audio RMS of the 12 anomalies is normal (about −18.0 to −14.7 dBFS; global p5 −18.04, p95 −14.80) → not silent audio.')
    A('- Anomaly audio durations (s): ' + ', '.join('%s %.1f' % (s, ad[s]['audio_seconds']) for s in anom) + ' (total 3072.9 s).')
    A('')
    A('### 3.2 Effective length / context / max tokens')
    A('')
    A('- `max_model_len=16384`, `max_tokens=4096`; all 1536 frozen rows: max prompt_tokens **4695**, max prompt+generated **8791** (53.7% of 16384), 0 rows over the context limit, 0 errors, status complete 1536/1536.')
    A('- Non-truncated rows: generated_tokens max **794**, p99 734 (1504 rows); reference lyric token counts over all 384: 164…815. So 4096 is ~5× the largest legitimate output — there is no evidence the cap is too small in normal cases.')
    A('- The 12 anomaly rows: prompt_tokens 1948…4695; prompt+generated 3453…8791; no prompt or context-limit failure.')
    A('')
    A('### 3.3 Language / lyrics correspondence')
    A('')
    A('- Language is auto (language=None, context=""). The 8 truncated slots output their dataset language (Chinese for zh prompts, English for en prompts) — 8/8 match.')
    A('- The 4 empty slots return language `''` because the model answers `language None<asr_text>` (official qwen_asr empty-audio heuristic), not because of a language-classification mismatch.')
    A('- Global language-vs-dataset mismatch: 5 slots (`B_p030_c0`, `B_p002_c1`, `B_p054_c0`, `B_p041_c0`, `B_p007_c0`) — **none** is one of the 12 anomalies. Reported as an observation only.')
    A('- `reference_phonemes == len(reference_tokens) == len(PerScorer.tokens(reference_lyrics))` recomputed **384/384**; 12/12 anomaly receipts verified; no reference token comparison failed.')
    A('')
    A('### 3.4 Prompt construction, ASR context')
    A('')
    A('- Prompt is the frozen SDK chat-template text (sha256 `0f4c636e…b52d`; empty system turn + user audio placeholder + assistant prefix); identical prompt was sent for every task. Prompt sha recorded per worker record (`prompt_sha256`).')
    A('- `prompt_tokens` = len(prompt_token_ids) from vLLM; context check as above. No extra context string was passed (context=""); no forced language in the frozen protocol.')
    A('')
    A('### 3.5 Repetitive-loop analysis (8 truncated slots)')
    A('')
    A('Token-level suffix cycle detection on `llm_token_ids` (shortest suffix that is an exact repetition of a block, >=10 repeats). `prefix PER` is the frozen scorer applied to the token prefix before loop onset (same reference tokens).')
    A('')
    A('| slot | onset tok | onset % | period tok | reps | prefix phonemes | prefix coverage % | prefix PER | frozen PER | block in reference |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for s in en['truncated_slots_4of4']:
        d = ad[s]; lp = d['loop']
        A('| `%s` | %d | %.1f | %d | %d | %d | %.1f | %s | %s | %s |' % (
            s, lp['onset_token'], 100.0 * lp['onset_token'] / 4096, lp['period_tokens'], lp['repeat_count'],
            d['prefix_phonemes'], 100.0 * d['prefix_phonemes'] / d['reference_phonemes'],
            f4(d['prefix_per']), f4(d['per']), 'yes' if d.get('loop_block_in_reference') else 'no'))
    A('')
    A('- `parse_asr_output` calls `detect_and_fix_repetitions(threshold=20)` before scoring (frozen qwen_asr SDK semantics). It collapses 6 of the 8 loops (raw→text chars: p012 4146→231, p053 4156→295, p101 11388→1045, p103 10526→1225, p105 10938→32, p139 12963→1993) so frozen PER == prefix PER for those. It does **not** collapse p090 (period 72 chars) or p135 (period 21 chars): raw→text 17133→17107 and 12528→12502; those two carry the worst PER (10.69, 13.40).')
    A('- Loop block verbatim in the reference lyrics for 5/8 (p012 `啊`, p053 `叮`, p103 `meow`, p105 `jiggle`, p139 `Yeah!`); p101 "oh yeah" matches only modulo punctuation; p090/p135 phrases are not in the reference (model-generated echo).')
    A('- A loop-onset truncation bound (diagnostic only, NOT an evaluator): sum(prefix edits)=3634 / 7291 = 0.498 micro PER for the 8 slots vs frozen sum(edits)=18760 / 7291 = **2.573**.')
    A('')
    A('### 3.6 EOS / empty handling / normalization / phoneme conversion')
    A('')
    A('- EOS: 1504 repeats `finish_reason=stop`, `eos=true`; 32 repeats `finish_reason=length`, `eos=false` (all in the 8 slots). No other finish reasons, 0 errors.')
    A('- Empty: all 4 slots have raw_text exactly `language None<asr_text>`, llm_token_ids exactly `[11528, 2240, 151704, 151645]`, generated_tokens=4, finish_reason=stop, eos=true. `parse_asr_output` returns (`''`, `''`) exactly as documented by qwen_asr ("language None<asr_text>: treat as empty audio"); hyp_phonemes=0, edits=reference_phonemes → PER=1.0. No evaluator exception or unparsed output.')
    A('- Normalization: `parse_asr_output(raw_text, None) → (language, text)` re-computed for 12/12 equals the ledger text and language; zero U+FFFD, zero control chars; NFC holds; (NFKC differs only by full-width punctuation for the two Chinese slots — expected, and PerScorer normalizes internally).')
    A('- Phoneme conversion: `PerScorer.tokens(text)` re-computed equals ledger `hyp_phonemes` 12/12, `edit_distance` equals ledger `edits` 12/12, `per` equals 12/12 (e.g. p012 412 tokens, 179 edits; p090 10651 tokens, 9954 edits).')
    A('- Structural preconditions: `all4_identical`=384/384; no missing/duplicate (slot, repeat); 0 error rows; `status=complete` for 1536/1536.')
    A('')
    A('**Section verdict:** the frozen inputs, normalization, phoneme conversion and scoring arithmetic are intact; nothing in the evaluator data path is broken. Anomalies are decoder outcomes (loops / empty answer), not data corruption.')
    A('')
    A('## 4. E0 — exact frozen-protocol replay on the 12 anomaly slots')
    A('')
    if rep:
        A('- Fresh vLLM worker, frozen settings, 12 slots × 4 repeats = 48 `llm.generate` calls; `f06_v16_repro_frozen`, wall 879.4 s (start 04:12:02Z → 04:26:41Z UTC), exit 0, verdict `%s`.' % ('E0_REPRO_PASS' if rep['exact_reproduction_pass'] else 'E0_REPRO_FAIL'))
        A('- **48/48** rows equal the frozen ledger on token ids (whole sequence), text, finish_reason, generated_tokens and PER (`n_token_finish_equal=%d`, `n_all_fields_equal=%d`).' % (rep['n_token_finish_equal'], rep['n_all_fields_equal']))
        A('- This proves the anomalies are deterministic properties of the frozen protocol (greedy, seed 0), not stochastic flukes. It also re-confirms the ledger identity of all 12 anomaly slots.')
    else:
        A('_E0 result missing_')
    A('')
    A('## 5. Sensitivity experiments (clearly labelled; frozen records untouched)')
    A('')
    A('All sensitivity outputs live in `F/analysis/f06_v16/SENSITIVITY_*.json` and are NOT written to `asr_repeats_native_B.jsonl` / `candidate_scores_B.csv`. Every variant reuses the frozen wav npy, sdk prompt, greedy temperature 0.0, model, max_model_len=16384, max_num_seqs=1, kv cap 2.5e9; only the stated axis changes.')
    A('')
    _f = L('F06_V16_FINDINGS.json') or {}
    _sm = _f.get('sensitivity_micro_per', {})
    if _sm:
        A('### 5.0 Sensitivity summary (micro PER, reference-token weighted over the 12 anomaly slots)')
        A('')
        A('| arm | all12 | trunc8 | empty4 |')
        A('|---|---:|---:|---:|')
        A('| frozen | %s | %s | %s |' % (f4(_sm.get('frozen_all12')), f4(_sm.get('frozen_trunc8')), f4(_sm.get('frozen_empty4'))))
        for _k, _lab in [('S2_SEG30', 'S2 seg30'), ('S2B_SEG60', 'S2B seg60'), ('S3_LONG_CONTEXT30', 'S3 ctx30')]:
            _v = _sm.get(_k, {})
            A('| %s | %s | %s | %s |' % (_lab, f4(_v.get('all12')), f4(_v.get('trunc8')), f4(_v.get('empty4'))))
        A('| S4 repetition stop | — | %s | — |' % f4(_sm.get('S4_REPETITION_STOP', {}).get('trunc8')))
        A('| S5 forced language | — | — | %s |' % f4(_sm.get('S5_FORCE_LANGUAGE_EMPTY', {}).get('empty4')))
        A('| S1 cap8192 | — | %s | — |' % f4(_sm.get('S1_CAP8192', {}).get('trunc8')))
        A('| S1B contextfill | — | %s | — |' % f4(_sm.get('S1B_CONTEXTFILL', {}).get('trunc8')))
        A('')
        A('Reference: frozen micro all12 2.1785 (edits 21201 / ref 9732), trunc8 2.5730 (18760/7291), empty4 1.0. Lower is better; all sensitivity arms are exploratory.')
        A('')
        A('**Sensitivity verdict:** only new evaluator designs change the outcome materially: 30 s boundary chunking (10/12 slots better, 7/110 chunks still length), forcing language for the 4 empty slots (4/4 recovered), and aggressive repetition-stop (mixed, worse on 3 slots). 60 s chunking and context-conditioned chunking are similar/mixed. None is a correction of a frozen-protocol implementation error; none was substituted.')
        A('')
    A('### 5.1 S1 — larger decode token cap (8 truncated slots) — **does not fix**')
    A('')
    if cap:
        A('| slot | 8192 finish | 8192 gen | 8192 PER | frozen PER | ctxfill finish | ctxfill max_tokens | ctxfill PER | prefix equal |')
        A('|---|---|---:|---:|---:|---|---:|---:|---|')
        for s in en['truncated_slots_4of4']:
            v = cap['rows'][s]; w = (ctx or {}).get('rows', {}).get(s, {})
            A('| `%s` | %s | %d | %s | %s | %s | %s | %s | %s |' % (
                s, v['finish_reason'], v['generated_tokens'], f4(v['per']), f4(v['frozen_per']),
                w.get('finish_reason', '—'), w.get('max_tokens_used', '—'), f4(w.get('per')),
                '8192-equal' if w.get('prefix8192_equal') else ('4096-equal' if v.get('prefix4096_equal') else 'no')))
        A('')
        A('- **8192 tokens:** 8/8 still `finish_reason=length`, 0 stop; first 4096 tokens bit-identical to frozen (8/8).')
        A('- **S1B context fill** (`max_tokens = 16384 − prompt_tokens − 1` = 11,688…14,435): 8/8 still `length`, 0 EOS, prompt+generated=16,383. No natural EOS exists before the model context limit.')
        A('- PER does not improve: 6 slots unchanged, p090 10.69→22.34→32.28 and p135 13.40→27.39→40.94 (the uncollapsed loops grow); micro over the 8 slots 2.573→4.944→7.068. → **4096 cap is not the cause and a larger cap would only make things worse.**')
    A('')
    A('### 5.2 S4 — adapted stopping criterion: vLLM built-in repetition detection (8 truncated slots)')
    A('')
    if stp:
        A('`SamplingParams(repetition_detection=RepetitionDetectionParams(min_pattern_size=1, max_pattern_size=24, min_count=4))`, max_tokens=4096, 1 repeat per slot.')
        A('')
        A('| slot | finish_reason | generated_tokens | PER | frozen PER | prefix equal until |')
        A('|---|---|---:|---:|---:|---:|')
        for s in en['truncated_slots_4of4']:
            v = s4.get(s, {})
            A('| `%s` | %s | %s | %s | %s | %s |' % (s, v.get('finish_reason'), v.get('generated_tokens'), f4(v.get('per')), f4(v.get('frozen_per')), v.get('prefix_equal_until')))
        A('')
        if s4b:
            A('Secondary `min_count=3` for any `length` leftovers: '+', '.join('%s(%s, %s tok, PER %s)' % (s, v.get('finish_reason'), v.get('generated_tokens'), f4(v.get('per'))) for s, v in s4b.items()))
            A('')
        else:
            A('All 8 slots ended with `finish_reason=repetition` in the primary setting; no slot fell back to `length`, so the secondary `min_count=3` setting (S4B) was not run.')
            A('')
    else:
        A('_S4 result pending_')
    A('')
    A('### 5.3 S2 — audio segmentation: low-energy-boundary 30 s / 60 s chunks (12 anomaly slots)')
    A('')
    if seg:
        A('`qwen_asr.inference.utils.split_audio_into_chunks(wav, 16000, max_chunk_sec=30.0 / 60.0)` (same low-energy boundary method as SDK); per chunk: same sdk prompt, greedy, max_tokens 768 (30 s) / 1536 (60 s); chunk text via `parse_asr_output`, joined with a space; PER against the same reference_tokens.')
        A('')
        A('| slot | frozen PER | seg30 chunks (stops) | seg30 PER | Δ | seg60 chunks (stops) | seg60 PER | Δ |')
        A('|---|---:|---|---:|---:|---|---:|---:|')
        for s in anom:
            v = s2a.get(s, {}); w = s2b.get(s, {})
            A('| `%s` | %s | %s (%s) | %s | %s | %s (%s) | %s | %s |' % (
                s, f4(ad[s]['per']), v.get('n_chunks'), v.get('chunks_with_stop'), f4(v.get('per')),
                f4(None if v.get('per') is None else v['per'] - ad[s]['per']),
                w.get('n_chunks'), w.get('chunks_with_stop'), f4(w.get('per')),
                f4(None if w.get('per') is None else w['per'] - ad[s]['per'])))
        A('')
        A('- seg30: %d/12 slots lower PER than frozen by >0.01; %d/12 by >0.05; chunk finish stops %d/%d.' % (
            sum(1 for s in anom if s2a.get(s) and s2a[s]['per'] < ad[s]['per'] - 0.01),
            sum(1 for s in anom if s2a.get(s) and s2a[s]['per'] < ad[s]['per'] - 0.05),
            sum(v['chunks_with_stop'] for v in s2a.values()), sum(v['n_chunks'] for v in s2a.values())))
    A('')
    A('### 5.4 S3 — long-audio handling: 30 s chunks with previous-chunk text as system context (12 anomaly slots)')
    A('')
    if s3:
        A('Chunk k>0 prompt = sdk prompt with system content = previous chunk parsed text; chunk 0 = frozen sdk prompt; 30 s chunks, greedy, max_tokens 768.')
        A('')
        A('| slot | seg30 PER | ctx30 PER | Δ vs seg30 | frozen PER |')
        A('|---|---:|---:|---:|---:|')
        for s in anom:
            v = s3.get(s, {})
            A('| `%s` | %s | %s | %s | %s |' % (s, f4(s2a.get(s, {}).get('per')), f4(v.get('per')),
                f4(None if v.get('per') is None or s2a.get(s, {}).get('per') is None else v['per'] - s2a[s]['per']), f4(ad[s]['per'])))
    A('')
    A('### 5.5 S5 — empty handling: force language on the 4 empty slots')
    A('')
    if emp:
        A('Prompt = frozen sdk prompt + `language English<asr_text>` (the qwen_asr official force-language prompt suffix; all 4 prompts are `en`); greedy, max_tokens 4096; text parsed with `parse_asr_output(raw, user_language="English")`.')
        A('')
        A('| slot | generated_tokens | finish_reason | hyp_phonemes | PER | frozen PER |')
        A('|---|---:|---|---:|---:|---:|')
        for s in en['empty_slots']:
            v = s5.get(s, {})
            A('| `%s` | %s | %s | %s | %s | %s |' % (s, v.get('generated_tokens'), v.get('finish_reason'), v.get('hyp_phonemes'), f4(v.get('per')), f4(v.get('frozen_per'))))
    A('')
    A('## 6. Root-cause classification per anomaly slot')
    A('')
    A('| slot | class | primary root cause | content contributor | evaluator defect | formal rerun required |')
    A('|---|---|---|---|---|---|')
    for r in mat:
        A('| `%s` | %s | %s | %s | %s | %s |' % (r['slot_id'], r['kind'], r['primary_root_cause'], r['content_contributors'],
            'no' if r['evaluator_engineering_defect'] == 'False' else r['evaluator_engineering_defect'], 'no'))
    A('')
    A('**Primary root causes (all 12):** 8 × `MODEL_RECOGNITION_LOOP` (deterministic greedy token-repetition cycle, hits max_tokens 4096 even at 8192 and at the 16384 context limit) and 4 × `MODEL_EMPTY_LANGUAGE_NONE` (4-token `language None<asr_text>` EOS; the model\'s no-speech answer). **Evaluator engineering defect: none found (0/12).** Song content is a contributor, not a separate cause: loop phrases match the reference lyrics for 5/8 (p101 matches "oh yeah" modulo punctuation); p090_c0 was itself generation-truncated (abc+semantic) at 360 s; the 4 empty audios are non-silent and have normal RMS; dataset languages are en/zh and reference lyrics are non-empty. See ROOT_CAUSE_MATRIX.csv and F06_V16_FINDINGS.json for per-slot evidence fields.')
    A('')
    A('## 7. Formal-results decision')
    A('')
    A('- **No formal 384×4 native PER rerun is required.** E0 reproduces the frozen record exactly (48/48), inputs and scorer arithmetic check out 384/384, and every sensitivity that would change the outcome is a *new evaluator design* (shorter than the official qwen_asr 1200 s chunk limit, forcing language, repetition stopping) rather than a fix of a broken frozen protocol. S1 cap: 0/8 fixed (8192 and context-limit both length). S2 seg30: micro 2.1785→0.3040 (10/12 better; 7/110 chunks still length). S4 repetition stop: trunc8 2.573→0.657 but mixed (3 worse). S5 forced language: 4/4 empties recovered (1.0→0.1753). Per the frozen evaluator contract, the v1.5 native PER record (micro 17.755%, `native-vllm-rocm101-0.36.0__wsb_metrics-2026.09.09.2-rocm101-patched-v14`) stands unchanged; no record was edited, no pair added, no cherry-pick replacement.')
    A('- Residual required disclosure: the frozen native PER includes 32 truncated repeats (8 slots) and 16 empty repeats (4 slots), retained without filtering; among the selected 192: 2 truncated + 1 empty. The aggregate is not a quality estimate and the anomalies remain a limitation.')
    A('- If the lead chooses to adopt a mitigation as a **new evaluator identity**, it must be a full 384×4 (1536 slot-repeat) rerun with no partial replacement. Measured cost basis: frozen native run 1536 calls / 640,396 generated tokens / 4568.9 s generation + 18.1 s load = 4748 s wall (74m48s), 0.00713 s/token. Extrapolated full 384×4 costs: `native-vllm-rocm101-0.36.0__seg30-v16` ~8,490 s = 2.36 h (~3,105 chunks/pass, 12,418 calls); `native-vllm-rocm101-0.36.0__seg60-v16` ~5,770 s = 1.60 h (6,435 calls); `native-vllm-rocm101-0.36.0__force-language-v16` ~3,133 s = 0.87 h (1536 calls at 2.025 s/call, measured on 4 empties only); `native-vllm-rocm101-0.36.0__repetition-stop-v16` ~3,795 s = 1.05 h; `native-vllm-rocm101-0.36.0__cap8192-v16` ~5,428 s = 1.51 h (not recommended: PER worsens). None was launched; the frozen identity is unchanged. Adopting any new identity also requires recomputing selection and downstream aggregates.')
    A('')
    A('## 8. Residual limits')
    A('')
    A('- Sensitivity used 1 repeat per variant (E0 used 4) — enough because greedy output is deterministic (E0 exact; frozen 384/384 all-4-identical) but not a repeatability study.')
    A('- Sensitivity covers only the 12 anomaly slots (not all 384); no global re-scoring and no new selection was performed.')
    A('- S2/S3 chunk concatenation is a simple space join of per-chunk parsed text and is labelled exploratory; the edge at chunk boundaries can add punctuation/text edits.')
    A('- We did not listen to or regenerate the audio; audio-content attribution is descriptive (reference lyrics, generator-truncation flag, RMS). No claim that the song is "bad".')
    A('- 5 global language-detection mismatches outside the anomaly set are recorded but not investigated.')
    A('- No full 384×4 native PER rerun; no Q3O; no BF16 full-model generation/scoring; no threshold or selection change; no transcript text in this report (hashes/counts/labels only).')
    A('')
    A('## 9. Files, commands, hashes')
    A('')
    A('| file | use |')
    A('|---|---|')
    for name, use in [
        ('PREREGISTRATION_V16_F06.json', 'pre-registered design (frozen before any v1.6 GPU outcome)'),
        ('anomaly_enumeration.json', 'independent enumeration + cross-checks'),
        ('anomaly_enumeration.csv', '12 anomaly slots, baseline fields'),
        ('FROZEN_INPUT_AUDIT.json', 'full 384-slot input/audio/context/language/loop audit + 12 anomaly detail'),
        ('FROZEN_PREPROCESS_RECHECK.json', 'normalize_audios → frozen npy recheck for 12 slots'),
        ('REPRODUCTION_FROZEN.json/.csv', 'E0 48-task exact replay result'),
        ('SENSITIVITY_CAP8192.json', 'S1 8192 cap'),
        ('SENSITIVITY_CAP_CONTEXTFILL.json', 'S1B context fill (max_model_len bound)'),
        ('SENSITIVITY_SEGMENTATION.json/.csv', 'S2 30 s/60 s segmentation + S3 context chunking'),
        ('SENSITIVITY_REPETITION_STOP.json', 'S4 vLLM repetition_detection stop'),
        ('SENSITIVITY_REPETITION_STOP_MIN3.json', 'S4B secondary min_count=3 if needed'),
        ('SENSITIVITY_EMPTY_FORCE_LANGUAGE.json', 'S5 forced-language prompt on 4 empties'),
        ('ROOT_CAUSE_MATRIX.csv', 'per-slot root-cause classification + sensitivity columns'),
        ('F06_V16_SENSITIVITY_SUMMARY.csv', 'long-form per-slot PER by experiment'),
        ('F06_V16_FINDINGS.json', 'machine-readable findings/verdict'),
        ('F06_V16_VERDICT.json', 'machine-readable final verdict + sensitivity micro + rerun cost'),
        ('F06_V16_JOB_PLAN.json', 'remaining-job task counts and runtime estimates'),
        ('SEGMENTATION_CHUNKS_MANIFEST.json', 'chunk manifest for S2/S3 (110 x 30 s + 57 x 60 s)'),
        ('FROZEN_PREPROCESS_RECHECK.json', 'normalize_audios to frozen npy recheck for 12 anomaly slots'),
        ('F06_V16_DELIVERABLES_SHA256.json', 'sha256 of all F06 v1.6 deliverables'),
    ]:
        A('| `analysis/f06_v16/%s` | %s |' % (name, use))
    A('| `scripts/v16_native_audit.py` | frozen-input audit |')
    A('| `scripts/v16_native_experiments.py` | sensitivity driver (builds tasks, runs worker, rescores) |')
    A('| `scripts/v16_native_worker.py` | vLLM worker (runtime-vllm101 py3.14) |')
    A('| `scripts/v16_native_job_*.sh` | queue job scripts (v16q submission) |')
    A('')
    A('Queue jobs (all via `state-v16/bin/v16q`): `f06_v16_repro_frozen` (E0), `f06_v16_cap` (S1+S1B), `f06_v16_stop` (S4), `f06_v16_seg` (S2+S3), `f06_v16_emptylang` (S5).  ')
    A('Note (deviation log): after E0 the remaining F06 jobs were queued at the assigned priority 650 behind 23 higher-priority jobs (queue `pick_next` sorts numeric priority descending); the lead authorised cap to run at 950 and reverted the other three to 650. No running job was interrupted; no priority change was made after that point.')
    A('')
    A('Reproduce:')
    A('```bash')
    A('# CPU audit (frozen inputs only)')
    A('/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python F/scripts/v16_native_audit.py')
    A('# after the queue jobs:')
    A('/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python F/scripts/v16_native_findings.py')
    A('/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python F/scripts/v16_native_report.py')
    A('```')
    A('')
    txt = '\n'.join(lines) + '\n'
    open(F + '/V16_F06_NATIVE_REPORT.md', 'w', encoding='utf-8').write(txt)
    print('WROTE report chars', len(txt), 'lines', len(lines))

if __name__ == '__main__':
    main()
