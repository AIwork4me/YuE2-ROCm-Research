#!/usr/bin/env python3
"""F05 compare native-vLLM probe transcripts to frozen v1.4 fallback transcripts."""
import json, sys, hashlib
from pathlib import Path

E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
EV = '/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm'
sys.path.insert(0, EV + '/vendor')
sys.path.insert(0, EV + '/src')
import nltk
nltk.data.path[:] = ['/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/evaluation_models/nltk_data']
from historical_per import PerScorer, edit_distance
from qwen_asr.inference.utils import parse_asr_output

def main():
    man = json.loads((E/'analysis/f05/probe_manifest.json').read_text())
    slots = {s['slot_id']: s for s in man['slots']}
    rawfile = Path(sys.argv[1]) if len(sys.argv) > 1 else E/'analysis/f05/probe_raw.jsonl'
    outfile = Path(sys.argv[2]) if len(sys.argv) > 2 else E/'analysis/f05/probe_compare.json'
    raw = [json.loads(l) for l in rawfile.read_text().splitlines() if l.strip()]
    ok = [r for r in raw if 'error' not in r]
    print('raw rows', len(raw), 'ok', len(ok), 'errors', len(raw)-len(ok))
    sc = PerScorer()
    by = {}
    for r in ok: by.setdefault(r['variant'], {})[r['slot_id']] = r
    out = {'schema':'yue2-v15-f05-probe-compare/1', 'raw_file': str(rawfile), 'variants': {}}
    for v, rows in by.items():
        det = []; matches = {'text_exact':0,'text_strip':0,'phoneme_exact':0,'per_exact':0,'edits_exact':0,'tokens_exact':0,'finish_exact':0,'text_any_fallback':0}
        for sid, r in rows.items():
            s = slots[sid]
            lang, text = parse_asr_output(r['text'], None)
            toks = sc.tokens(text)
            ref = s.get('reference_tokens') or None
            ft = s['fallback_texts']; fp = s['fallback_pers']; fe = s['fallback_edits']; fg = s['fallback_generated_tokens']; ff = s['fallback_finish']
            if ref is None:
                # reconstruct reference tokens via receipt: use fallback phonemes is not ref; use stored receipt path
                import json as _j
                rp = Path('/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/scores/B/receipts') / s['receipt_id'] / 'per.json'
                rr = _j.loads(rp.read_text())['result']
                ref = rr['reference_tokens']; s['reference_tokens'] = ref
            ed = edit_distance(toks, ref); per = ed / len(ref)
            m = {'text_exact': text == ft[0], 'text_strip': text.strip() == ft[0].strip(),
                 'phoneme_exact': toks == (json.loads(Path('/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/scores/B/receipts', s['receipt_id'], 'per.json').read_text())['result']['asr_repeats'][0]['phonemes']),
                 'per_exact': abs(per - fp[0]) < 1e-12, 'edits_exact': ed == fe[0],
                 'tokens_exact': r['generated_tokens'] == fg[0], 'finish_exact': r['finish_reason'] == ff[0],
                 'text_any_fallback': text in ft}
            for k,val in m.items(): matches[k] += int(val)
            det.append({'slot_id': sid, 'lang': s['lang'], 'parsed_language': lang, 'text': text, 'fallback_text': ft[0],
                        'matched': m, 'hyp_phonemes': len(toks), 'reference_phonemes': len(ref), 'edits': ed, 'per': per, 'fallback_per': fp[0],
                        'generated_tokens': r['generated_tokens'], 'fallback_generated_tokens': fg[0], 'finish_reason': r['finish_reason'], 'fallback_finish': ff[0], 'elapsed_s': r.get('elapsed_s')})
            print(v, sid, 'text', m['text_strip'], 'phon', m['phoneme_exact'], 'per', round(per,5), round(fp[0],5), 'tok', r['generated_tokens'], fg[0], r['finish_reason'], ff[0])
        n = len(rows)
        out['variants'][v] = {'n': n, 'matches': matches, 'rates': {k: round(x/n,4) for k,x in matches.items()}, 'details': det}
        print('==', v, 'n', n, 'rates', out['variants'][v]['rates'])
    outfile.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print('WROTE', outfile)

if __name__ == '__main__': main()