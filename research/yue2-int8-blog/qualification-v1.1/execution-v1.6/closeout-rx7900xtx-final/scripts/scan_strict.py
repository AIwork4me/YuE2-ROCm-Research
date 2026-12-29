#!/usr/bin/env python3
"""Strict residual-exposure scanner for the RX 7900 XTX closeout.

Scans structured evidence, CSV tables, gzip JSONL and NPZ member names for
raw text fields, prompt/lyrics hashes, token-ID sequences and private paths.
Only field/column/member names, paths and counts are printed; values are never printed.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

BANNED_KEYS = {
    'text', 'texts', 'raw_text', 'raw_texts', 'raw_chunks', 'lyrics', 'reference_lyrics',
    'reference_text', 'transcript', 'transcripts', 'asr_text', 'prompt', 'prompts',
    'prompt_text', 'generation_prompt', 'control_prompt', 'style', 'style_target',
    'tags_full', 'genre_raw', 'title', 'heading', 'caption', 'raw_lyrics', 'text_raw',
    'asr_transcript', 'raw_transcript', 'reference_tokens', 'llm_token_ids', 'token_ids',
    'tokens_fed', 'abc_ids', 'prefix', 'top_rows', 'top5_ids', 'top1_sequence',
    'prompt_sha256', 'text_sha256', 'text_private_sha256', 'token_ids_private_sha256',
    'private_record_sha256', 'continuation_token_sha256', 'prompt_token_sha256',
    'abc_tokens_sha256', 'semantic_tokens_sha256', 'lyrics_private_sha256',
    'style_private_sha256', 'style_target_private_sha256', 'control_prompt_private_sha256',
    'audio_path_private_sha256', 'abc_ids_private_sha256', 'prefix_private_sha256',
    'raw_chunks_private_sha256', 'fallback_text_private_sha256', 'first_text_private_sha256',
    'loop_block_text_private_sha256', 'loop_block_tokens_private_sha256',
    'tokens_fed_private_sha256', 'fallback_texts_private_sha256', 'fallback_raw0_private_sha256',
    'first_text', 'fallback_text', 'fallback_texts', 'fallback_raw0', 'top1', 'ref_top1', 'cand_top1',
}
BANNED_CSV_COLUMNS = {
    'text', 'texts', 'raw_text', 'lyrics', 'prompt', 'prompt_text', 'style', 'title',
    'heading', 'transcript', 'ref_top1', 'cand_top1', 'toprows_ref_top1',
    'toprows_cand_top1', 'top1_a_at_div', 'top1_b_at_div', 'top1', 'top5_ids',
    'token_ids', 'llm_token_ids', 'abc_ids', 'tokens_fed',
}
PRIVATE_PATH_RE = re.compile(r'(/home/|[A-Za-z]:\\Users\\|/mnt/c/Users/|\\\\wsl)', re.IGNORECASE)
MAX_STR = 800


def _walk(obj, cb, path=''):
    if isinstance(obj, dict):
        for key, value in obj.items():
            norm = str(key).casefold()
            if norm in BANNED_KEYS or norm.endswith('_private_sha256'):
                cb('banned_key', norm, path + '.' + str(key))
            if isinstance(value, str):
                if len(value) > MAX_STR: cb('overlong_string', 'string>%d' % MAX_STR, path + '.' + str(key))
                if PRIVATE_PATH_RE.search(value): cb('private_path_string', 'private_path', path + '.' + str(key))
            elif isinstance(value, list) and value and all(isinstance(x, str) for x in value):
                if max(len(x) for x in value) > 200: cb('long_string_list', str(key), path + '.' + str(key))
                if any(PRIVATE_PATH_RE.search(x) for x in value): cb('private_path_string', 'private_path_list', path + '.' + str(key))
            if isinstance(value, (dict, list)): _walk(value, cb, path + '.' + str(key))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            if isinstance(value, (dict, list)): _walk(value, cb, path + '[%d]' % i)


def scan_file(path: Path, cb):
    name = path.name.casefold()
    suffix = path.suffix.casefold()
    if suffix == '.json':
        _walk(json.loads(path.read_text(encoding='utf-8')), lambda kind, key, where: cb(kind, key, where), path.name)
    elif suffix == '.jsonl' or name.endswith('.jsonl.gz'):
        opener = gzip.open if suffix == '.gz' else open
        with opener(path, 'rt', encoding='utf-8') as stream:
            for n, line in enumerate(stream, 1):
                if line.strip():
                    _walk(json.loads(line), lambda kind, key, where: cb(kind, key, where), '%s:line%d' % (path.name, n))
    elif suffix == '.csv':
        with path.open(newline='', encoding='utf-8', errors='ignore') as stream:
            reader = csv.reader(stream); header = next(reader, [])
            for col in header:
                norm = str(col).casefold()
                if norm in BANNED_CSV_COLUMNS or norm.endswith('_private_sha256'):
                    cb('banned_column', norm, path.name + ':header')
            for n, row in enumerate(reader, 2):
                for col, value in zip(header, row):
                    if len(value) > MAX_STR: cb('overlong_cell', col, '%s:line%d' % (path.name, n))
                    if PRIVATE_PATH_RE.search(value): cb('private_path_string', col, '%s:line%d' % (path.name, n))
    elif suffix == '.npz':
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                low = member.casefold()
                if low.startswith(('tokens::', 'top1::', 'first_repeat__input_ids')) or low in ('sr.npy', 'sb.npy') or 'token_ids' in low or 'top1' in low:
                    cb('npz_token_member', member, path.name)


def scan(root: Path):
    root = root.resolve()
    findings = []
    files = sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts)
    for p in files:
        rel = str(p.relative_to(root))
        if p.suffix.casefold() not in ('.json', '.jsonl', '.csv', '.npz') and not p.name.casefold().endswith('.jsonl.gz'):
            continue
        try:
            scan_file(p, lambda kind, key, where, rel=rel: findings.append({'rule': kind, 'key': key, 'file': rel, 'where': where}))
        except Exception as exc:
            findings.append({'rule': 'unreadable_structured_file', 'key': type(exc).__name__, 'file': rel, 'where': rel})
    return {'root': str(root), 'files_scanned': len(files), 'findings_total': len(findings),
            'by_rule': dict(Counter(f['rule'] for f in findings)), 'by_key': dict(Counter(f['key'] for f in findings).most_common(60)),
            'sample': findings[:200]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    ap.add_argument('--json-out')
    args = ap.parse_args()
    result = scan(Path(args.root))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('root', 'files_scanned', 'findings_total', 'by_rule', 'by_key')}, indent=1))
    return 1 if result['findings_total'] else 0


if __name__ == '__main__':
    sys.exit(main())
