#!/usr/bin/env python3
"""Analyse the read-only routing trace captured during the v1.5 Q3O single probe.

Answers: does an expert-level GPU LRU / static hot-expert cache beat whole resident layers?
"""
import json, sys
from collections import Counter, OrderedDict

def main(path):
    tr=json.load(open(path))
    dec=tr['decode']; ph=tr['prefill_hist']
    steps=len(dec)//48
    print('decode steps',steps,'decode entries',len(dec),'prefill layers',len(ph))
    # sequence for LRU: step-major, layer-order, 8 experts each
    seq=[(step, e) for step in range(steps) for l,e in dec[step*48:(step+1)*48]]
    print('requests per step: min/max', min(len(dec[s*48:(s+1)*48]) for s in range(steps)), max(len(dec[s*48:(s+1)*48]) for s in range(steps)))
    freq=Counter(); [freq.update(seq)] if False else None
    for x in seq: freq[x]+=1
    print('distinct (layer,expert) requested in decode:', len(freq), 'of', 48*128)
    print('top10 freq', freq.most_common(10))
    print('top64 share', sum(c for _,c in freq.most_common(64))/len(seq), 'top256', sum(c for _,c in freq.most_common(256))/len(seq), 'top1024', sum(c for _,c in freq.most_common(1024))/len(seq))
    print('static hot-expert allocation (capacity C):')
    for C in (256,512,1024,1536,1900,2048,2560,3072,4096):
        if C>=len(freq): continue
        hit=sum(c for _,c in freq.most_common(C))/len(seq)
        print('  C=%5d hit=%.3f streamed_GB/token=%.2f' % (C, hit, (1-hit)*48*8*9437184/1e9))
    # baseline: 13 whole resident layers = 13*128=1664 experts
    base=sum(v for (l,e),v in freq.items() if l<13)/len(seq)
    print('baseline resident-13 layer hit %.4f' % base)
    print('LRU simulation:')
    for C in (512,1024,1536,1664,1900,2048,2560,3072,4096):
        cache=OrderedDict(); hit=0
        for x in seq:
            if x in cache:
                hit+=1; cache.move_to_end(x)
            else:
                cache[x]=1
                if len(cache)>C: cache.popitem(last=False)
        print('  C=%5d hit=%.3f streamed_GB/token=%.2f' % (C, hit/len(seq), (1-hit/len(seq))*48*8*9437184/1e9))
    # prefill stats: total expert hits per layer if full prefill
    if ph:
        hits=[sum(h) for l,h in ph]
        print('prefill expert_hit per layer: min/med/max', min(hits), sorted(hits)[len(hits)//2], max(hits), 'of 128')
        tot=sum(hits)
        print('prefill total expert loads', tot, '= %.2f GB' % (tot*9437184/1e9))
    print('forward_shapes sample', tr.get('forward_shapes', [])[:10])
    print(json.dumps({'steps':steps,'distinct':len(freq),'top64':sum(c for _,c in freq.most_common(64))/len(seq)}))

if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/analysis/q3o/q3o_routing_trace_B_p020_c1.json')
