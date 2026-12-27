import torch, os, sys, time
import torch.nn.functional as F
mode = os.environ.get("MIOPEN_FIND_MODE", "(default)")
cudnn = os.environ.get("CUDNN_ENABLED", "1") == "1"
torch.backends.cudnn.enabled = cudnn
dev = "cuda"
# Whisper-style audio tower convs at full-song scale: 121 s -> 12000 mel frames; 360 s -> 36000
L = int(os.environ.get("L", "12000"))
x = torch.randn(1, 128, L, 128, device=dev, dtype=torch.bfloat16)  # (B, mel=128, T, 1) ish; use conv2d over (T,128)
# realistic: Qwen3-Omni audio tower: conv2d(128->128, 3, stride=(1,1)? ) Actually: conv1 = Conv2d(128, 128, 3, padding=1), conv2 = Conv2d(128, 128, 3, stride=2, padding=1) x2 on (B,128,T,128)
w1 = torch.randn(128, 128, 3, 3, device=dev, dtype=torch.bfloat16) * 0.05
out = {}
for name, stride in (("conv1", 1), ("conv2a", 2), ("conv2b", 2)):
    y = F.conv2d(x if name == "conv1" else out["prev"], w1, stride=stride, padding=1)
    out["prev"] = y
    torch.cuda.synchronize()
# reference on CPU fp32 for a small slice to validate numerics
xs = x[:, :, :256, :].float().cpu(); ref = F.conv2d(xs, w1.float().cpu(), stride=1, padding=1)
gpu = F.conv2d(x[:, :, :256, :], w1, stride=1, padding=1).float().cpu()
print(f"MIOPEN_FIND_MODE={mode} cudnn_enabled={cudnn} L={L}: conv OK; final shape {tuple(y.shape)}; max|diff| vs cpu fp32 (slice) = {(ref-gpu).abs().max().item():.4f}")
