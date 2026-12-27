import torch, time, sys, types
import torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/root/yue2-q3o-16q/F_scripts")
import q3o_rocm_engine_v15 as frozen
dev="cuda"; H,I,E,K=2048,768,128,8
class Expert(nn.Module):
    def __init__(s):
        super().__init__(); s.gate_proj=nn.Linear(H,I,bias=False,dtype=torch.bfloat16,device=dev); s.up_proj=nn.Linear(H,I,bias=False,dtype=torch.bfloat16,device=dev); s.down_proj=nn.Linear(I,H,bias=False,dtype=torch.bfloat16,device=dev)
    def forward(s,x): return s.down_proj(F.silu(s.gate_proj(x))*s.up_proj(x))
block=types.SimpleNamespace(gate=nn.Linear(H,E,bias=False,dtype=torch.bfloat16,device=dev).eval(), top_k=K, num_experts=E, norm_topk_prob=True, experts=nn.ModuleList([Expert().eval() for _ in range(E)]))
expert_fn=lambda idx,x: block.experts[idx](x)
frozen_fwd=frozen.make_moe_forward(block, expert_fn)
# sync-reduced variant: identical ops/order, but one host sync per forward instead of one per expert
def make_syncfree(block, expert_fn):
    def forward(self, hidden_states):
        b,s,h=hidden_states.shape; flat=hidden_states.view(-1,h)
        router_logits=block.gate(flat); routing_weights=F.softmax(router_logits,dim=1,dtype=torch.float)
        routing_weights,selected_experts=frozen.deterministic_topk(routing_weights,block.top_k)
        if block.norm_topk_prob: routing_weights=routing_weights/routing_weights.sum(dim=-1,keepdim=True)
        routing_weights=routing_weights.to(flat.dtype)
        final=torch.zeros((b*s,h),dtype=flat.dtype,device=flat.device)
        expert_mask=F.one_hot(selected_experts,num_classes=block.num_experts).permute(2,1,0)
        expert_hit=torch.greater(expert_mask.sum(dim=(-1,-2)),0).nonzero()
        hit_list=expert_hit.flatten().tolist()   # single host sync
        for expert_idx in hit_list:
            idx,top_x=torch.where(expert_mask[expert_idx].squeeze(0))
            cur=flat[top_x].reshape(-1,h)
            out=expert_fn(expert_idx,cur)*routing_weights[top_x,idx,None]
            final.index_add_(0,top_x,out.to(flat.dtype))
        return final.view(b,s,h),router_logits
    return forward
sf_fwd=make_syncfree(block, expert_fn)
def bench(fn, x, iters=5, warm=2):
    for _ in range(warm): fn(block, x)
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(iters): fn(block, x)
    torch.cuda.synchronize(); return (time.perf_counter()-t)/iters
torch.manual_seed(0)
xd=torch.randn(1,1,H,device=dev,dtype=torch.bfloat16); xp=torch.randn(1,2078,H,device=dev,dtype=torch.bfloat16)
o1=frozen_fwd(block,xd)[0]; o2=sf_fwd(block,xd)[0]; print("decode bit-identical frozen vs sync-free:", torch.equal(o1,o2), flush=True)
o1=frozen_fwd(block,xp)[0]; o2=sf_fwd(block,xp)[0]; print("prefill bit-identical:", torch.equal(o1,o2), flush=True)
for name,fn in (("frozen",frozen_fwd),("sync-free",sf_fwd)):
    td=bench(fn,xd,20); tp=bench(fn,xp,3)
    print(f"{name:10s} decode(1 tok) {td*1e3:7.2f} ms/layer -> x48 = {td*48:.2f} s/token | prefill(2078 tok) {tp*1e3:7.1f} ms/layer", flush=True)
# also raw expert GEMV cost for reference
with torch.inference_mode():
    t=time.perf_counter()
    for _ in range(20): block.experts[0](xd.view(-1,H))
    torch.cuda.synchronize(); print(f"single expert on 1 token: {(time.perf_counter()-t)/20*1e6:.0f} us", flush=True)
    t=time.perf_counter()
    for _ in range(100): torch.empty(1,device=dev).sum().item()
    torch.cuda.synchronize(); print(f"trivial sync (.item()) overhead: {(time.perf_counter()-t)/100*1e6:.0f} us", flush=True)
    t=time.perf_counter()
    for _ in range(100): torch.arange(8,device=dev)
    torch.cuda.synchronize(); print(f"tiny kernel launch (arange, no sync): {(time.perf_counter()-t)/100*1e6:.0f} us", flush=True)
