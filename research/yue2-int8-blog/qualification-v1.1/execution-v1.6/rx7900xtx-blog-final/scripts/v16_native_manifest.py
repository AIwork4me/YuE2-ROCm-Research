#!/usr/bin/env python3
import hashlib, json, os
from datetime import datetime, timezone
F = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final'
O = F + '/analysis/f06_v16'

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        while True:
            b = fh.read(1 << 20)
            if not b: break
            h.update(b)
    return h.hexdigest()

files = {}
for n in sorted(os.listdir(O)):
    p = O + '/' + n
    if os.path.isfile(p) and n != 'F06_V16_DELIVERABLES_SHA256.json':
        files['analysis/f06_v16/' + n] = {'sha256': sha(p), 'bytes': os.path.getsize(p)}
for n in sorted(os.listdir(O + '/runs')):
    p = O + '/runs/' + n
    if os.path.isfile(p):
        files['analysis/f06_v16/runs/' + n] = {'sha256': sha(p), 'bytes': os.path.getsize(p)}
for n in sorted(os.listdir(F + '/scripts')):
    if n.startswith('v16_native'):
        p = F + '/scripts/' + n
        files['scripts/' + n] = {'sha256': sha(p), 'bytes': os.path.getsize(p)}
files['V16_F06_NATIVE_REPORT.md'] = {'sha256': sha(F + '/V16_F06_NATIVE_REPORT.md'), 'bytes': os.path.getsize(F + '/V16_F06_NATIVE_REPORT.md')}
ch = O + '/runs/chunks'
nch = sum(1 for x in os.listdir(ch)) if os.path.isdir(ch) else 0
man = {'schema': 'yue2-v16-f06-deliverables-sha256/1',
       'utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
       'n_files': len(files), 'total_bytes': sum(v['bytes'] for v in files.values()),
       'files': files,
       'chunk_npy': {'dir': 'analysis/f06_v16/runs/chunks', 'n_files': nch,
                     'note': 'regenerable from qwen_asr split_audio_into_chunks; per-chunk metadata + npy sha256 are in SEGMENTATION_CHUNKS_MANIFEST.json and not re-hashed here'},
       'verdict': 'F06_V16_COMPLETE_NO_EVALUATOR_DEFECT'}
json.dump(man, open(O + '/F06_V16_DELIVERABLES_SHA256.json', 'w'), ensure_ascii=False, indent=1)
print('manifest files', len(files), 'bytes', man['total_bytes'], 'chunk npy', nch)
