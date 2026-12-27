#!/usr/bin/env python3
"""F05: normalize probe audios exactly as the frozen qwen_asr evaluator (metrics venv python 3.12)."""
import json, hashlib, time
from pathlib import Path
import numpy as np
from qwen_asr.inference.utils import normalize_audios, split_audio_into_chunks, SAMPLE_RATE, MAX_ASR_INPUT_SECONDS

E = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
man = json.loads((E/'analysis/f05/probe_manifest.json').read_text())
outdir = E/'analysis/f05/probe_wavs'
outdir.mkdir(parents=True, exist_ok=True)
meta = []
t0=time.time()
for slot in man['slots']:
    sid = slot['slot_id']
    wav = normalize_audios([slot['audio_path']])[0]
    chunks = split_audio_into_chunks(wav, SAMPLE_RATE, MAX_ASR_INPUT_SECONDS)
    f = outdir / (sid + '.npy')
    np.save(f, wav)
    rec = {'slot_id': sid, 'n_samples': int(wav.size), 'seconds': round(float(wav.size)/SAMPLE_RATE, 3), 'chunks': len(chunks), 'npy': str(f), 'npy_sha256': hashlib.sha256(f.read_bytes()).hexdigest(), 'wav_sha256': hashlib.sha256(wav.astype('<f4').tobytes()).hexdigest(), 'dtype': str(wav.dtype), 'peak': float(np.max(np.abs(wav)))}
    meta.append(rec)
    print(sid, rec['seconds'], rec['chunks'], round(rec['peak'],3), rec['wav_sha256'][:16])
json.dump({'schema':'yue2-v15-f05-probe-wavs/1','sample_rate':SAMPLE_RATE,'max_asr_input_seconds':MAX_ASR_INPUT_SECONDS,'slots':meta}, open(E/'analysis/f05/probe_wavs_manifest.json','w'), indent=1)
print('elapsed', round(time.time()-t0,1))