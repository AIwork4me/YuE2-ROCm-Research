import torch, time, json, gc
torch.cuda.init()
free0, total = torch.cuda.mem_get_info()
print("free", round(free0/2**30,2), "total", round(total/2**30,2), flush=True)
res = {"single_alloc_gib": {}, "chunked": {}}
for gib in (2, 4, 8, 16, 32, 48, 60):
    torch.cuda.empty_cache()
    try:
        t = torch.empty(gib * 2**30 // 2, dtype=torch.float16, device="cuda"); torch.cuda.synchronize()
        res["single_alloc_gib"][str(gib)] = "OK"; del t
    except Exception as e:
        res["single_alloc_gib"][str(gib)] = f"FAIL {type(e).__name__}: {str(e)[:80]}"
    print("single", gib, res["single_alloc_gib"][str(gib)], flush=True)
torch.cuda.empty_cache(); gc.collect(); torch.cuda.synchronize()
free1, _ = torch.cuda.mem_get_info(); print("free after singles", round(free1/2**30,2), flush=True)
# chunked reserve via caching allocator
chunks = []; got = 0
try:
    for i in range(80):
        c = torch.empty(2**30, dtype=torch.uint8, device="cuda"); chunks.append(c); got += 1
        if got % 8 == 0:
            torch.cuda.synchronize(); f, _ = torch.cuda.mem_get_info(); print("chunks", got, "reserved", round(torch.cuda.memory_reserved()/2**30,1), "free", round(f/2**30,1), flush=True)
            if f < 10 * 2**30: break
except Exception as e:
    print("chunk fail at", got, type(e).__name__, str(e)[:120], flush=True)
res["chunked"]["max_1gib_chunks"] = got; res["chunked"]["reserved_gib"] = round(torch.cuda.memory_reserved()/2**30,2)
del chunks; gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
free2, _ = torch.cuda.mem_get_info(); print("free after release", round(free2/2**30,2), flush=True)
res["free_after_release_gib"] = round(free2/2**30,2)
# host mem during this
for l in open("/proc/self/status"):
    if l.startswith(("VmRSS","VmHWM")): print(l.strip(), flush=True)
json.dump(res, open("/root/yue2-q3o-16q/F/verify/mem_probe.json","w"), indent=1)
