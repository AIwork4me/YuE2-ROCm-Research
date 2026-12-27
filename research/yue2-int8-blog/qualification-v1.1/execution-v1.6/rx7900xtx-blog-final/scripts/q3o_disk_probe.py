#!/usr/bin/env python3
import json, mmap, os, struct, time, resource
import torch
from safetensors import safe_open
M='/home/rocm/yue2-int8-blog-1.4/models/Qwen3-Omni-30B-A3B-Instruct'
idx=json.load(open(M+'/model.safetensors.index.json'))['weight_map']
def names(layer,e):
    return [f'thinker.model.layers.{layer}.mlp.experts.{e}.{n}.weight' for n in ('gate_proj','up_proj','down_proj')]
ns=names(14,0)
print('shard', idx[ns[0]])
shard=M+'/'+idx[ns[0]]
# parse header
with open(shard,'rb') as f:
    n=struct.unpack('<Q', f.read(8))[0]; hdr=json.loads(f.read(n))
base=8+n
print('header', n, 'base', base)
for name in ns: print(name, hdr[name]['dtype'], hdr[name]['shape'], hdr[name]['data_offsets'])
def fadv_drop(path):
    fd=os.open(path, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)

# cold safe_open test
fadv_drop(shard)
t0=time.perf_counter(); h=safe_open(shard, framework='pt', device='cpu'); ts=[h.get_tensor(x) for x in ns]; dt=time.perf_counter()-t0
nb=sum(t.numel()*t.element_size() for t in ts)
print('cold safe_open 1 expert: %.3fs %.1f MB/s bytes=%d' % (dt, nb/dt/1e6, nb))
t0=time.perf_counter(); ts2=[h.get_tensor(x) for x in ns]; dt=time.perf_counter()-t0
print('warm safe_open 1 expert: %.4fs %.1f MB/s' % (dt, nb/dt/1e6))
# warm copy from safe tensors into prealloc'd bf16 buffer
buf=torch.empty(nb//2, dtype=torch.bfloat16); off=0
for t in ts: buf[off:off+t.numel()].copy_(t.view(-1)); off+=t.numel()
t0=time.perf_counter()
for _ in range(10):
  off=0
  for t in ts: buf[off:off+t.numel()].copy_(t.view(-1)); off+=t.numel()
dt=time.perf_counter()-t0; print('warm safe_open+copy 10x: %.4fs each' % (dt/10))

# mmap test
fadv_drop(shard)
fd=os.open(shard, os.O_RDONLY); mm=mmap.mmap(fd, 0, prot=mmap.PROT_READ, flags=mmap.MAP_SHARED)
# madvise random via ctypes
import ctypes
libc=ctypes.CDLL('libc.so.6', use_errno=True)
libc.madvise(ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(mm))), ctypes.c_size_t(len(mm)), 1)
t0=time.perf_counter(); views=[torch.frombuffer(mm, dtype=torch.bfloat16, count=(hdr[x]['data_offsets'][1]-hdr[x]['data_offsets'][0])//2, offset=base+hdr[x]['data_offsets'][0]) for x in ns]; dt=time.perf_counter()-t0
print('mmap frombuffer create: %.5fs' % dt)
t0=time.perf_counter();
off=0
for v in views: buf[off:off+v.numel()].copy_(v); off+=v.numel()
dt=time.perf_counter()-t0; print('cold mmap->buf copy 1 expert: %.3fs %.1f MB/s' % (dt, nb/dt/1e6))
t0=time.perf_counter();
for _ in range(10):
  off=0
  for v in views: buf[off:off+v.numel()].copy_(v); off+=v.numel()
dt=time.perf_counter()-t0; print('warm mmap->buf copy 10x: %.4fs each' % (dt/10))

# cold: read 128 experts sequentially for layer 14 via mmap (time & maxrss)
fadv_drop(shard)
t0=time.perf_counter(); tot=0
for e in range(128):
  for x in names(14,e):
    a,b=hdr[x]['data_offsets']; v=torch.frombuffer(mm, dtype=torch.bfloat16, count=(b-a)//2, offset=base+a)
    buf[:v.numel()].copy_(v); tot+=b-a
dt=time.perf_counter()-t0; print('cold layer-14 128 experts mmap: %.2fs %.1f MB/s bytes=%d' % (dt, tot/dt/1e6, tot))
print('maxrss KB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
