#!/usr/bin/env python3
"""F02: streamed SHA-256 of logits.npy arrays + file-level sha."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np


def array_sha(path):
    mm = np.load(path, mmap_mode='r')
    h = hashlib.sha256()
    n = mm.shape[0]
    for i in range(0, n, 256):
        h.update(np.asarray(mm[i:i + 256]).tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--glob', default='**/logits.npy')
    args = ap.parse_args()
    files = sorted(args.root.glob(args.glob))
    rec = {}
    for f in files:
        mm = np.load(f, mmap_mode='r')
        rec[str(f)] = {'array_sha256': array_sha(f), 'shape': list(mm.shape), 'dtype': str(mm.dtype)}
        print(str(f), rec[str(f)]['array_sha256'][:16], mm.shape, flush=True)
    args.out.write_text(json.dumps(rec, indent=2) + '\n')


if __name__ == '__main__':
    main()
