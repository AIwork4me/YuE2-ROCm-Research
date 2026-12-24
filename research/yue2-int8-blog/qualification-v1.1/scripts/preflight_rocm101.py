#!/usr/bin/env python3
"""Fail-closed environment preflight for execution-v1.3 ROCm 10.1 runs."""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, sys

EXPECTED_VAE = "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044"
EXPECTED_BASE = "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9"
EXPECTED_DELTA = "20a95c25c4d0ebdeea164661adcfb8a6677b2a0a208e58634aabedd40fd5086d"

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def check(require_idle=False):
    failures=[]; info={}
    def need(cond, msg):
        if not cond: failures.append(msg)
    try:
        import torch, triton, importlib.metadata as im
    except Exception as e:
        return {"ok": False, "failures": [f"import failed: {e}"], "info": {}}
    info['python']=sys.executable; info['prefix']=sys.prefix
    info['torch']=torch.__version__; info['hip']=torch.version.hip
    info['triton']=im.version('triton')
    root=os.environ.get('YUE2_ROCM101_ROOT') or str(pathlib.Path.home()/'yue2-rocm101')
    need(torch.__version__=='2.14.0+rocm10.1.0', f"torch={torch.__version__}")
    need(bool(torch.version.hip) and torch.version.hip.startswith('7.16'), f"hip={torch.version.hip}")
    need(torch.version.cuda is None, f"cuda={torch.version.cuda}")
    need(torch.cuda.is_available(), "cuda unavailable")
    if torch.cuda.is_available():
        p=torch.cuda.get_device_properties(0); info['gpu']=p.name; info['gcn']=p.gcnArchName
        need(p.gcnArchName.startswith('gfx1100'), f"gcn={p.gcnArchName}")
    need(str(pathlib.Path(sys.executable)).startswith(root+'/'), f"python outside ROCm10.1 env: {sys.executable}")
    need(str(pathlib.Path(sys.prefix).resolve()).startswith(root+'/'), f"prefix outside env: {sys.prefix}")
    need(not any(x.startswith('/opt/venv') or x=='/usr/local/lib/python3.12/dist-packages' for x in sys.path), "old sys.path entry")
    ldp=os.environ.get('LD_LIBRARY_PATH','')
    need(not ldp or not any(x in ldp for x in ('/opt/rocm','/opt/venv')), f"LD_LIBRARY_PATH contaminated: {ldp}")
    need(os.environ.get('SGLANG_YUE2_ROCM_ATEN_FLASH') in (None,'','1'), "flash fallback env set")
    for k,v in [('YUE2_ARMS','B'),('SGLANG_YUE2_INT8','1'),('SGLANG_YUE2_INT8_SCOPE','all'),
                ('SGLANG_YUE2_INT8_LM_HEAD','0'),('SGLANG_YUE2_INT8_FUSED_QUANT','1'),
                ('SGLANG_YUE2_JIT_GEMV','1'),('SGLANG_YUE2_FAST_SAMPLER','1'),
                ('SGLANG_YUE2_STEP_GRAPH','1'),('SGLANG_YUE2_FAST_NAR','1'),('SGLANG_YUE2_SESSION','1'),
                ('SGLANG_YUE2_NAR_QUERY_CHUNK','auto'),('MIOPEN_FIND_MODE','FAST'),
                ('SGLANG_USE_ROCM_CUDNN_BENCHMARK','0'),('OMP_WAIT_POLICY','passive'),
                ('GOMP_SPINCOUNT','0'),('KMP_BLOCKTIME','0')]:
        need(os.environ.get(k)==v, f"env {k}={os.environ.get(k)!r} != {v!r}")
    need(os.environ.get('SGLANG_YUE2_EAGER_DECODE') in ('auto','0'), f"EAGER_DECODE={os.environ.get('SGLANG_YUE2_EAGER_DECODE')}")
    need(os.environ.get('SGLANG_YUE2_INT8_KEEP_BF16')=='*.v,17.down,9.down,16.down',
         f"keep={os.environ.get('SGLANG_YUE2_INT8_KEEP_BF16')}")
    mode_file=pathlib.Path(os.environ.get('YUE2_CAMPAIGN_MODE_FILE') or os.path.join(os.environ.get('YUE2_QUAL_STATE', str(pathlib.Path.home()/'qualification-state'/'qualification-v1.3')),'campaign_mode.json'))
    try:
        mode=json.loads(mode_file.read_text())
        need(mode.get('allowed_arms')==['B'], "mode allowed_arms")
        need(mode.get('campaign')==os.environ.get('YUE2_CAMPAIGN_REL','execution-v1.3/rocm101-int8-only'), f"mode campaign={mode.get('campaign')}")
        need(mode.get('require_runtime_fingerprint') is True, "mode runtime fingerprint not required")
    except Exception as e:
        failures.append(f"mode file unreadable {mode_file}: {e}")
    vae=pathlib.Path(os.environ.get('SGLANG_YUE2_VAE_DIR', str(pathlib.Path(os.environ.get('MODEL_ROOT', str(pathlib.Path.home()/'models')))/'YuE2-Vae-legacy')))
    try:
        c=json.loads((vae/'config.json').read_text())
        need(c.get('release_variant')=='legacy', f"vae variant={c.get('release_variant')}")
        need(sha(vae/'model.safetensors')==EXPECTED_VAE, "legacy VAE sha mismatch")
    except Exception as e: failures.append(f"vae check failed: {e}")
    base=pathlib.Path(os.environ.get('MODEL_ROOT', str(pathlib.Path.home()/'models')))/'YuE2-3B'/'model.safetensors'
    delta=pathlib.Path(os.environ.get('MODEL_ROOT', str(pathlib.Path.home()/'models')))/'YuE2-3B-int8-h128'/'ar_int8.safetensors'
    try:
        need(sha(base)==EXPECTED_BASE, "base model sha mismatch")
        need(sha(delta)==EXPECTED_DELTA, "int8 delta sha mismatch")
    except Exception as e: failures.append(f"model check failed: {e}")
    maps=open('/proc/self/maps').read().splitlines()
    old=[ln.split()[-1] for ln in maps if '.so' in ln and ('/opt/rocm' in ln or '/opt/venv' in ln)]
    need(not old, f"ROCm 7.2.4 libs loaded: {old[:5]}")
    need(any('_rocm_sdk_core' in ln for ln in maps), "new ROCm core libs not loaded")
    try:
        import sglang.srt.models.yue2.cuda_graph as cg
        src=pathlib.Path(cg.__file__).read_text()
        need('flash_sliced' not in src, "flash_sliced fallback present in runtime source")
        need('seqused_k=used_lengths' in src, "native flash seqused_k path missing")
    except Exception as e: failures.append(f"sglang check failed: {e}")
    return {"schema":"yue2-preflight-rocm101/1","ok":not failures,"failures":failures,
            "info":info,"campaign_rel":os.environ.get('YUE2_CAMPAIGN_REL'),
            "campaign_id":os.environ.get('YUE2_CAMPAIGN_ID'),
            "checked_utc":__import__('time').strftime('%Y-%m-%dT%H:%M:%SZ',__import__('time').gmtime())}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=pathlib.Path,default=None)
    a=ap.parse_args(); r=check()
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print(json.dumps({"ok":r['ok'],"failures":r['failures'],"info":r.get('info')},indent=2))
    raise SystemExit(0 if r['ok'] else 2)
