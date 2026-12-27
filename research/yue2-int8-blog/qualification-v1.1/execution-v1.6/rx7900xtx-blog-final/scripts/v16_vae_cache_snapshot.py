#!/usr/bin/env python3
"""F04 v1.6: snapshot the actual MIOpen cache/solver state (files, hashes, user_db text records)."""
import argparse, hashlib, json, os, time
from pathlib import Path

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()

def dir_state(d):
    out = []
    if d and Path(d).is_dir():
        for p in sorted(Path(d).rglob('*')):
            if p.is_file(): out.append({'rel': str(p.relative_to(d)), 'bytes': p.stat().st_size, 'sha256': sha(p)})
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); ap.add_argument('--label', default=''); a = ap.parse_args()
    udb = os.environ.get('MIOPEN_USER_DB_PATH'); ccd = os.environ.get('MIOPEN_CUSTOM_CACHE_DIR')
    rec = {'label': a.label, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'pid': os.getpid(),
           'MIOPEN_FIND_MODE': os.environ.get('MIOPEN_FIND_MODE', None), 'MIOPEN_FIND_MODE_is_unset': ('MIOPEN_FIND_MODE' not in os.environ),
           'MIOPEN_FIND_ENFORCE': os.environ.get('MIOPEN_FIND_ENFORCE'), 'MIOPEN_USER_DB_PATH': udb, 'MIOPEN_CUSTOM_CACHE_DIR': ccd,
           'SGLANG_USE_ROCM_CUDNN_BENCHMARK': os.environ.get('SGLANG_USE_ROCM_CUDNN_BENCHMARK'),
           'user_db_files': dir_state(udb), 'custom_cache_files': dir_state(ccd)}
    nrec = 0; nsol = 0; solver_names = {}; sample = []
    if udb and Path(udb).is_dir():
        for f in Path(udb).glob('*.txt'):
            try: lines = f.read_text(errors='ignore').splitlines()
            except Exception: continue
            for ln in lines:
                if '=' not in ln: continue
                nrec += 1
                rhs = ln.split('=', 1)[1]
                for part in rhs.split(';'):
                    nm = part.split(':')[0].strip()
                    if nm:
                        nsol += 1; solver_names[nm] = solver_names.get(nm, 0) + 1
                if len(sample) < 2: sample.append(ln[:250])
    rec['user_db_records'] = nrec; rec['user_db_solver_entries'] = nsol
    rec['user_db_solver_names'] = dict(sorted(solver_names.items(), key=lambda kv: -kv[1])[:30]); rec['user_db_sample'] = sample
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(rec, indent=1) + '\n')
    print('cache snapshot', a.label, 'records', nrec, 'solvers', nsol, 'udb_files', len(rec['user_db_files']), 'custom', len(rec['custom_cache_files']), flush=True)

if __name__ == '__main__': raise SystemExit(main())