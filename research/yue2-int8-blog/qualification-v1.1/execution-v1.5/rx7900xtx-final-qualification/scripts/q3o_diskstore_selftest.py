#!/usr/bin/env python3
import sys, torch, json
E='/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification'
sys.path.insert(0, E+'/scripts')
import q3o_rocm_engine_v15 as eng
from safetensors import safe_open
M='/home/rocm/yue2-int8-blog-1.4/models/Qwen3-Omni-30B-A3B-Instruct'
store=eng.DiskExpertStore(M, list(range(13,48)), 128)
print('built store; layers', len(store.experts), 'shards mmap', store.stats)
# check every expert's three pieces total 3*hidden*inter elements
bad=0; total=0
for i, ents in store.experts.items():
    for e,pieces in enumerate(ents):
        s=sum(n for _,_,n in pieces); total+=1
        if s != 3*2048*768: bad+=1
print('experts', total, 'bad size count', bad)
# verify values for a few (layer, expert) against safe_open tensors
idx=json.load(open(M+'/model.safetensors.index.json'))['weight_map']
import random; random.seed(7)
for li,e in [(14,0),(14,127),(47,63),(20,5)]:
    dst=torch.empty(3*2048*768, dtype=torch.bfloat16)
    store.load_into(li,e,dst)
    got=[dst[:2048*768].view(768,2048), dst[2048*768:2*2048*768].view(768,2048), dst[2*2048*768:].view(2048,768)]
    names=[f'thinker.model.layers.{li}.mlp.experts.{e}.{n}.weight' for n in ('gate_proj','up_proj','down_proj')]
    for nm,g in zip(names,got):
        sh=safe_open(M+'/'+idx[nm], framework='pt', device='cpu'); ref=sh.get_tensor(nm)
        assert torch.equal(g, ref), (li,e,nm)
print('value equality for 4 sampled experts across 12 tensors: OK')
print('store stats after', store.stats)
