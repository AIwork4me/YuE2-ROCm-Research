#!/usr/bin/env python3
"""F05 debug: reproduce Qwen3-ASR audio-encoder conv2d hipErrorInvalidValue on ROCm/gfx1100."""
import time, torch, torch.nn.functional as F
print('torch', torch.__version__, 'hip', torch.version.hip, 'cuda_avail', torch.cuda.is_available(), flush=True)
print('dev', torch.cuda.get_device_name(0), flush=True)

def trial(name, x, w):
    try:
        t=time.time(); y=F.conv2d(x, w, padding=1, stride=2); torch.cuda.synchronize()
        print('OK', name, tuple(x.shape), 'contig', x.is_contiguous(), '->', tuple(y.shape), round(time.time()-t,2), 's', flush=True)
        del y; torch.cuda.empty_cache()
    except Exception as e:
        print('FAIL', name, tuple(x.shape), 'contig', x.is_contiguous(), '->', type(e).__name__, str(e)[:300], flush=True)

w = (torch.randn(480, 1, 3, 3, device='cuda', dtype=torch.bfloat16) * 0.01).contiguous()
# contiguous full shape
x = torch.randn(224, 1, 128, 100, device='cuda', dtype=torch.bfloat16)
trial('contig_bf16_full224', x, w)
del x; torch.cuda.empty_cache()
# non-contiguous (exactly like qwen3_omni_moe_thinker: transpose(1,2) then unsqueeze(1))
base = torch.randn(224, 128, 100, device='cuda', dtype=torch.bfloat16)
x = base.transpose(1, 2).unsqueeze(1)
trial('noncontig_bf16_full224', x, w)
x = x.contiguous(); trial('contig_after_transpose_bf16_full224', x, w)
del x, base; torch.cuda.empty_cache()
# smaller batches
for n in (8, 32, 112):
    x = torch.randn(n, 1, 128, 100, device='cuda', dtype=torch.bfloat16)
    trial('contig_bf16_n%d' % n, x, w)
    del x; torch.cuda.empty_cache()
# fp32
x = torch.randn(224, 1, 128, 100, device='cuda', dtype=torch.float32); wf = w.float()
trial('contig_fp32_full224', x, wf)
del x; torch.cuda.empty_cache()
print('mem', [round(v/2**30,2) for v in torch.cuda.mem_get_info()], flush=True)