import json, mmap, os, struct, time
import numpy as np, torch
M='/home/rocm/yue2-int8-blog-1.4/models/Qwen3-Omni-30B-A3B-Instruct'
idx=json.load(open(M+'/model.safetensors.index.json'))['weight_map']
def names(layer,e):
    return [f'thinker.model.layers.{layer}.mlp.experts.{e}.{n}.weight' for n in ('gate_proj','up_proj','down_proj')]
shard=M+'/'+idx[names(14,0)[0]]
with open(shard,'rb') as f:
    n=struct.unpack('<Q', f.read(8))[0]; hdr=json.loads(f.read(n))
base=8+n
def fadv_drop(p):
    fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
fd=os.open(shard, os.O_RDONLY)
mm=mmap.mmap(fd,0,prot=mmap.PROT_READ,flags=mmap.MAP_SHARED)
buf=torch.empty(9437184//2, dtype=torch.bfloat16)
bn=buf.view(torch.uint16).numpy()
def scan(label):
    t0=time.perf_counter()
    for e in range(128):
        offs=[hdr[x]['data_offsets'] for x in names(14,e)]
        lo=min(o[0] for o in offs); hi=max(o[1] for o in offs)
        v=torch.frombuffer(mm, dtype=torch.bfloat16, count=(hi-lo)//2, offset=base+lo)
        buf.copy_(v)
    dt=time.perf_counter()-t0
    print('%s: %.2fs %.1f MB/s'%(label, dt, 128*9437184/dt/1e6), flush=True)
fadv_drop(shard); scan('cold_no_madvise_torchcopy')
fadv_drop(shard)
t0=time.perf_counter()
for e in range(128):
    offs=[hdr[x]['data_offsets'] for x in names(14,e)]
    lo=min(o[0] for o in offs); hi=max(o[1] for o in offs)
    v=np.frombuffer(mm, dtype=np.uint16, count=(hi-lo)//2, offset=base+lo)
    bn.__setitem__(slice(None), v)
dt=time.perf_counter()-t0; print('cold_no_madvise_npcopy: %.2fs %.1f MB/s'%(dt,128*9437184/dt/1e6), flush=True)
scan('warm_torchcopy')
t0=time.perf_counter()
for e in range(128):
    offs=[hdr[x]['data_offsets'] for x in names(14,e)]
    lo=min(o[0] for o in offs); hi=max(o[1] for o in offs)
    v=np.frombuffer(mm, dtype=np.uint16, count=(hi-lo)//2, offset=base+lo)
    bn.view(np.uint16).__setitem__(slice(None), v)
dt=time.perf_counter()-t0; print('warm_npcopy: %.2fs %.1f MB/s'%(dt,128*9437184/dt/1e6), flush=True)