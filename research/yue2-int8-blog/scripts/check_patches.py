"""Reconstruct B0 in temporary trees from pinned Git objects. No GPU or checkout writes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / 'qualification-v1.1'
B = Q / 'execution-v1.4/rx7900xtx-wsl2-int8-only/patches'
F = Q / 'execution-v1.6/rx7900xtx-blog-final'
KERNEL = 'python/sglang/srt/models/yue2/csrc/block_int8_gemv.cu'
SG = '5a105f03787dd0e6cea184fcff3353afa9857534'
FF = 'ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0'


def read(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args])


def reconstruct(repo, rev, tmp, patches, readonly=()):
    if read(repo, 'rev-parse', rev + '^{commit}').decode().strip() != rev:
        raise ValueError('missing pinned source')
    tmp.mkdir()
    # Read only files named in these local diffs. The caller's worktree is irrelevant.
    for patch in [*patches, *readonly]:
        for line in patch.read_text().splitlines():
            if line.startswith('--- a/'):
                name = line[6:].split('\t')[0]
                path = (tmp / name).resolve()
                path.relative_to(tmp)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(read(repo, 'show', rev + ':' + name))
        if patch in patches:
            apply(tmp, patch)
    return {str(p.relative_to(tmp)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(tmp.rglob('*')) if p.is_file()}


def apply(tmp, patch, strip=1):
    command = ['git', 'apply', f'-p{strip}', '--whitespace=error', str(patch)]
    subprocess.run(command, cwd=tmp, check=True)


def check(sglang, flash):
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work).resolve()
        src = tmp/'sglang'
        result = {'sglang': SG, 'flash_float': FF}
        result['b0_files'] = reconstruct(sglang, SG, src, [next(B.glob(n + '-*.patch')) for n in ('0001','0003')], [F/'patches/graph_audit_v15.patch'])
        result['flash_files'] = reconstruct(flash, FF, tmp/'flash', [next(B.glob('0002-*.patch'))])
        subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                        'test/registered/unit/models/test_yue2_capacity_24gb.py'], cwd=src, check=True)
        for patch, strip in [('graph_audit_v15.patch', 1), ('reference_quant_exact_v15.patch', 3)]:
            apply(src, F/'patches'/patch, strip)
        for p in src.rglob('*.py'):
            compile(p.read_bytes(), str(p), 'exec')
        for arm, folder in [(1,'f01_v16'),(2,'f03_v16')]:
            patch = F/'patches'/f'block_int8_gemv_b{arm-1}_to_b{arm}.diff'
            apply(src, patch)
            expected = F/'analysis'/folder/'csrc'/f'block_int8_gemv_b{arm}.cu'
            if (src/KERNEL).read_bytes() != expected.read_bytes():
                raise ValueError(f'B{arm} kernel mismatch')
        result['diagnostics'] = ['graph_audit','reference_quant_exact','B1_bytes','B2_bytes']
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sglang', type=Path)
    parser.add_argument('flash_float', type=Path)
    args = parser.parse_args()
    measured = check(args.sglang, args.flash_float)
    if measured != json.loads((ROOT/'provenance/patch_reconstruction.json').read_text()):
        raise ValueError('reconstructed source hashes changed')
    print('PASS. Reconstructed production sources and diagnostic patches')
