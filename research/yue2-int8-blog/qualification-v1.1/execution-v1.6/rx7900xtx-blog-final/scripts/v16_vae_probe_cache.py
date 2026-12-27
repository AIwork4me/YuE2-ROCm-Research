#!/usr/bin/env python3
"""F04 probe: timing of V0 decode with inherited v1.5 find-db (boundary_1024, boundary_1023, boundary_1025)."""
import argparse, json, time, torch, numpy as np
from pathlib import Path
from sglang.srt.models.yue2.modeling_vae import YuE2VAE, YuE2VAEConfig
from safetensors.torch import load_file

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    vae_dir = Path('/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy')
    t0=time.perf_counter(); cfg=YuE2VAEConfig.from_pretrained(str(vae_dir), local_files_only=True); vae=YuE2VAE(cfg); vae.load_state_dict(load_file(str(vae_dir/'model.safetensors')), strict=True); vae.to('cuda', dtype=torch.float32).eval(); torch.cuda.synchronize(); load_s=time.perf_counter()-t0
    latdir=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/analysis/f03/latents')
    def dec(lat, core=1024, halo=16):
        frames=lat.shape[-1]; ratio=vae.config.downsampling_ratio; total=vae.natural_output_length(frames)
        out=torch.empty((lat.shape[0], vae.config.audio_channels, total), dtype=torch.float32, device='cuda')
        with torch.inference_mode():
            for start in range(0, frames, core):
                end=min(frames, start+core); left=max(0,start-halo); right=min(frames,end+halo)
                tile=vae.decode(lat[..., left:right]); os_, oe = start*ratio, min(end*ratio,total); cs=(start-left)*ratio
                out[..., os_:oe].copy_(tile[..., cs:cs+oe-os_]); del tile
        return out
    res={'load_s':round(load_s,3),'runs':[]}
    for name in ['boundary_1024','boundary_1023','boundary_1025','boundary_1024']:
        arr=np.load(latdir/(name+'.npy')); arr=arr.T if arr.shape[0]==64 and arr.shape[1]!=64 else arr
        lat=torch.from_numpy(np.ascontiguousarray(arr.T, dtype=np.float32)).unsqueeze(0).to('cuda')
        torch.cuda.synchronize(); t=time.perf_counter(); o=dec(lat); torch.cuda.synchronize(); dt=time.perf_counter()-t
        res['runs'].append({'name':name,'seconds':round(dt,3),'shape':list(o.shape)})
        print(json.dumps(res['runs'][-1]), flush=True); del o; torch.cuda.empty_cache()
    (a.out/'probe_result.json').write_text(json.dumps(res, indent=2))
    return 0
if __name__=='__main__': raise SystemExit(main())