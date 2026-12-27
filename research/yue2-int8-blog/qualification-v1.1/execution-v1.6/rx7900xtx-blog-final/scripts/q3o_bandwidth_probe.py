#!/usr/bin/env python3
"""Q3O 24 GB host bandwidth / pinned-memory probe (single GPU job with lock)."""
import gc, json, os, random, time
import torch
from safetensors import safe_open

def now(): return time.perf_counter()
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), flush=True)
print('device', torch.cuda.get_device_name(0), flush=True)
free, total = torch.cuda.mem_get_info()
print('mem_get_info free_GiB', round(free/2**30,3), 'total_GiB', round(total/2**30,3), flush=True)
print('--- limits ---'); print(open('/proc/self/limits').read(), flush=True)

out = {'torch': torch.__version__, 'device': torch.cuda.get_device_name(0), 'free': int(free), 'total': int(total), 'pin_checks': {}, 'h2d': {}, 'disk': {}}
# pinned allocation tests (after optional prlimit raise)
for mb in [16, 32, 48, 64, 96, 128, 256, 512, 1024, 2048]:
    try:
        t = torch.empty(mb*1024*1024//2, dtype=torch.bfloat16, pin_memory=True)
        out['pin_checks'][str(mb)] = 'OK'
        del t; gc.collect()
    except Exception as e:
        out['pin_checks'][str(mb)] = 'FAIL: ' + repr(e)[:200]
        print('pin', mb, 'FAIL', repr(e)[:200], flush=True); break
print('pin_checks', out['pin_checks'], flush=True)

n = 4718592  # one expert: 3*2048*768 bf16 elements = 9,437,184 bytes
cpu = torch.empty(n, dtype=torch.bfloat16); cpu.fill_(1.0)
gpu = torch.empty(n, dtype=torch.bfloat16, device='cuda')
torch.cuda.synchronize()

def bench_copy(label, src, reps=60, do_sync=True):
    torch.cuda.synchronize()
    nbytes = src.numel() * src.element_size()
    for _ in range(3): gpu.copy_(src)
    torch.cuda.synchronize()
    t0 = now()
    for _ in range(reps):
        gpu.copy_(src)
        if do_sync: torch.cuda.synchronize()
    torch.cuda.synchronize(); dt = now() - t0
    gbs = nbytes * reps / dt / 1e9
    out['h2d'][label] = {'bytes': nbytes, 'reps': reps, 'seconds': round(dt,3), 'GBps': round(gbs,2), 'ms_per_copy': round(dt/reps*1000,3)}
    print(label, out['h2d'][label], flush=True)

bench_copy('pageable_9.44MB_sync_each', cpu, 60, True)
bench_copy('pageable_9.44MB_async_queue60', cpu, 60, False)
# big pageable copy
big = torch.empty(128*1024*1024//2, dtype=torch.bfloat16); big.fill_(1.0)
bg = torch.empty_like(big, device='cuda'); torch.cuda.synchronize()
t0=now(); bg.copy_(big); torch.cuda.synchronize(); dt=now()-t0
out['h2d']['pageable_128MB_single'] = {'bytes': big.numel()*2, 'seconds': round(dt,4), 'GBps': round(big.numel()*2/dt/1e9,2)}
print('pageable_128MB_single', out['h2d']['pageable_128MB_single'], flush=True)
del big, bg; gc.collect(); torch.cuda.empty_cache()

# pinned allocations within whatever limit we have: pick 48MB (within 64MiB default if unchanged)
try:
    pin = torch.empty(48*1024*1024//2, dtype=torch.bfloat16, pin_memory=True); pin.fill_(1.0)
    bench_copy('pinned_9.44MB_sync_each', pin[:n].view(-1), 60, True)
    bench_copy('pinned_9.44MB_async_queue60', pin[:n].view(-1), 60, False)
    # double buffer ring: 2 x 9.44MB within 48MB pinned; async copy timing
    del pin; gc.collect()
except Exception as e:
    print('pinned bench failed', repr(e)[:200], flush=True)

del cpu, gpu; gc.collect(); torch.cuda.empty_cache()

# --- disk read: safetensors.get_tensor of random experts ---
model='/home/rocm/yue2-int8-blog-1.4/models/Qwen3-Omni-30B-A3B-Instruct'
idx=json.load(open(model+'/model.safetensors.index.json'))['weight_map']
experts=[k for k in idx if '.experts.' in k and k.endswith('.gate_proj.weight')]
random.seed(1234); picks=random.sample(experts, 24)
t0=now(); tot=0
handles={}
for k in picks:
    s=idx[k]
    if s not in handles: handles[s]=safe_open(model+'/'+s, framework='pt', device='cpu')
    t=handles[s].get_tensor(k); tot+=t.numel()*t.element_size()
dt=now()-t0
out['disk']['safetensors_get_tensor_24_random']={'bytes':tot,'seconds':round(dt,3),'GBps':round(tot/dt/1e9,2),'ms_each':round(dt/24*1000,1)}
print('disk', out['disk'], flush=True)
# repeat same set (page cache warm)
t0=now(); tot=0
for k in picks:
    t=handles[idx[k]].get_tensor(k); tot+=t.numel()*t.element_size()
dt=now()-t0
out['disk']['safetensors_get_tensor_24_repeat']={'bytes':tot,'seconds':round(dt,3),'GBps':round(tot/dt/1e9,2),'ms_each':round(dt/24*1000,1)}
print('disk repeat', out['disk']['safetensors_get_tensor_24_repeat'], flush=True)
out['ru_maxrss_kB'] = int(open('/proc/self/status').read().split('VmHWM:')[1].split('kB')[0])
print(json.dumps(out))
open('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/analysis/q3o/q3o_bandwidth_probe.json','w').write(json.dumps(out, indent=1))
