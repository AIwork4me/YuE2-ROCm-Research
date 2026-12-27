#!/usr/bin/env python3
"""F05 runtime verification: ROCm platform, GPU identity, versions, isolation (no model load).

Run with runtime-vllm101/venv/bin/python (CPython 3.14).
"""
import importlib.metadata as md
import json
import os
import platform
import sys
import time
from pathlib import Path

out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/tmp/f05_runtime_verify.json')
out = {'schema': 'yue2-v15-f05-vllm-runtime-verification/1',
       'recorded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
out['python'] = {'version': sys.version, 'version_info': list(sys.version_info),
                 'executable': sys.executable, 'prefix': sys.prefix}
out['platform'] = {'system': platform.system(), 'release': platform.release(),
                   'machine': platform.machine(), 'libc': list(platform.libc_ver())}
out['env'] = {k: os.environ.get(k) for k in (
    'HSA_OVERRIDE_GFX_VERSION', 'ROCM_PATH', 'HIP_PATH', 'LD_LIBRARY_PATH',
    'VLLM_ROCM_USE_AITER', 'VLLM_WORKER_MULTIPROC_METHOD', 'HF_HUB_OFFLINE',
    'TRANSFORMERS_OFFLINE', 'VLLM_NO_USAGE_STATS', 'TOKENIZERS_PARALLELISM')}
out['dev'] = {'dxg': os.path.exists('/dev/dxg'), 'kfd': os.path.exists('/dev/kfd')}

import torch
t = {'version': torch.__version__, 'file': torch.__file__,
     'hip': getattr(torch.version, 'hip', None), 'cuda_version': getattr(torch.version, 'cuda', None)}
try:
    t['cuda_is_available'] = torch.cuda.is_available()
    t['device_count'] = torch.cuda.device_count()
    if t['cuda_is_available']:
        p = torch.cuda.get_device_properties(0)
        t['device_name'] = torch.cuda.get_device_name(0)
        t['properties'] = {k: getattr(p, k) for k in ('name', 'major', 'minor', 'total_memory', 'multi_processor_count', 'gcnArchName') if hasattr(p, k)}
        t['properties']['gcnArchName'] = getattr(p, 'gcnArchName', None)
        t['arch_list'] = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, 'get_arch_list') else None
        x = torch.zeros(1, device='cuda')
        torch.cuda.synchronize()
        t['tensor_sum'] = float(x.sum().item())
        free, total = torch.cuda.mem_get_info()
        t['mem_get_info'] = {'free': int(free), 'total': int(total)}
except Exception as e:
    t['error'] = repr(e)
out['torch'] = t

import vllm
out['vllm'] = {'version': vllm.__version__, 'file': vllm.__file__,
               'version_file': getattr(vllm, '__version__', None)}
try:
    from vllm.platforms import current_platform
    out['vllm']['platform_class'] = type(current_platform).__name__
    out['vllm']['platform_repr'] = repr(current_platform)
    for attr in ('is_rocm', 'is_cuda', 'is_cpu', 'is_hip'):
        fn = getattr(current_platform, attr, None)
        if callable(fn):
            try: out['vllm'][attr] = bool(fn())
            except Exception: pass
    out['vllm']['device_name'] = str(current_platform.device_name) if hasattr(current_platform, 'device_name') else None
    out['vllm']['device_type'] = str(current_platform.device_type) if hasattr(current_platform, 'device_type') else None
except Exception as e:
    out['vllm']['platform_error'] = repr(e)

pkgs = {}
for d in md.distributions():
    n = (d.metadata['Name'] or '').lower()
    if any(x in n for x in ('vllm', 'torch', 'triton', 'rocm', 'amd', 'flash', 'aiter', 'transformers', 'tokenizers', 'numpy', 'safetensors', 'soundfile', 'soxr', 'scipy', 'av')):
        pkgs[d.metadata['Name']] = d.version
out['packages'] = dict(sorted(pkgs.items(), key=lambda x: x[0].lower()))
try:
    out['vllm']['dist_info'] = str(Path(vllm.__file__).resolve().parent.parent / ('vllm-' + vllm.__version__ + '.dist-info'))
except Exception: pass
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str)[:4000])