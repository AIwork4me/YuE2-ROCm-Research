#!/usr/bin/env python3
"""F03 B2: build the true-single-RNE bf16 quant kernel candidate (clean + audit)."""
from __future__ import annotations
import hashlib, json, shutil, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

ROOT = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f03_v16')
SRC = ROOT / 'csrc'
BUILDS = ROOT / 'build'


def sha(p: Path):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build(kind: str, source: Path):
    ssha = sha(source)
    name = f'yue2_int8_block_gemv_b2_{kind}_{ssha[:8]}'
    bd = BUILDS / name
    bd.mkdir(parents=True, exist_ok=True)
    flags = ['-O3', '-D__HIP_PLATFORM_AMD__=1', '--offload-arch=gfx1100']
    t0 = time.time()
    mod = load(name=name, sources=[str(source)], extra_cflags=['-O2'],
               extra_cuda_cflags=flags, build_directory=str(bd), verbose=True)
    so = Path(mod.__file__).resolve()
    assert so.is_file()
    objs = {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(bd.glob('*.o'))}
    return {'kind': kind, 'name': name, 'source': str(source), 'source_sha256': ssha,
            'build_directory': str(bd), 'shared_library': str(so),
            'shared_library_sha256': sha(so), 'shared_library_bytes': so.stat().st_size,
            'objects': objs, 'cuda_flags': flags, 'cflags': ['-O2'],
            'build_seconds': round(time.time() - t0, 1)}


def main():
    out = []
    for kind in ('clean', 'audit'):
        src = SRC / ('block_int8_gemv_b2.cu' if kind == 'clean' else 'block_int8_gemv_b2_audit.cu')
        r = build(kind, src)
        out.append(r)
        print('BUILT', kind, r['name'], r['shared_library_sha256'], flush=True)
    hipcc = shutil.which('hipcc') or str(Path(torch.__file__).parents[1] / '_rocm_sdk_devel/bin/hipcc')
    cv = subprocess.run([hipcc, '--version'], capture_output=True, text=True).stdout
    man = {'schema': 'yue2-v16-f03-b2-build-manifest/1',
           'built_utc': datetime.now(timezone.utc).isoformat(),
           'torch': torch.__version__, 'hip': torch.version.hip,
           'device': torch.cuda.get_device_name(0),
           'arch': torch.cuda.get_device_properties(0).gcnArchName,
           'hipcc': hipcc, 'compiler_version_text': cv,
           'preregistration': str(ROOT / 'PREREGISTRATION_V16_F03_B2.json'),
           'preregistration_sha256': sha(ROOT / 'PREREGISTRATION_V16_F03_B2.json'),
           'csrc_sha256': {p.name: sha(p) for p in sorted(SRC.glob('*'))},
           'b1_reference_manifest': '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f01_v16/B1_BUILD_MANIFEST.json',
           'builds': out}
    (ROOT / 'B2_BUILD_MANIFEST.json').write_text(json.dumps(man, indent=2) + '\n')
    print(json.dumps(man, indent=2)[:3000])


if __name__ == '__main__':
    main()
