#!/usr/bin/env python3
import hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f01_v16')
ROOTTOP=ROOT.parents[1]
bdir=Path('/home/rocm/yue2-int8-blog-1.4/runtime-rocm101/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/llvm/bin')
man=json.loads((ROOT/'B1_BUILD_MANIFEST.json').read_text()); out={'schema':'yue2-v16-f01-b1-isa-verification/1','builds':{}}
for b in man['builds']:
 bd=Path(b['build_directory']); obj=bd/next(iter(b['objects'])); so=Path(b['shared_library']); fat=bd/'hip_fatbin.bin'; dev=bd/'device_gfx1100.o'
 subprocess.run([str(bdir/'llvm-objcopy'),'--dump-section',f'.hip_fatbin={fat}',str(obj)],check=True)
 subprocess.run([str(bdir/'clang-offload-bundler'),'--unbundle','--type=o','--targets=hip-amdgcn-amd-amdhsa--gfx1100',f'--input={fat}',f'--output={dev}'],check=True)
 p=subprocess.run([str(bdir/'llvm-objdump'),'-d',str(dev)],capture_output=True,text=True,check=True); dis=p.stdout; lines=dis.splitlines()
 ins={}
 for ln in lines:
  m=re.search(r'\b(v_dot[0-9a-z_]*|v_mfma[0-9a-z_]*|v_fma[a-z0-9_]*)\b',ln)
  if m: ins[m.group(1)]=ins.get(m.group(1),0)+1
 dot4={k:v for k,v in ins.items() if k.startswith('v_dot4')}
 out['builds'][b['kind']]={'source_sha256':b['source_sha256'],'object':str(obj),'object_sha256':hashlib.sha256(obj.read_bytes()).hexdigest(),'shared_library_sha256':hashlib.sha256(so.read_bytes()).hexdigest(),'device_code_object':str(dev),'device_code_sha256':hashlib.sha256(dev.read_bytes()).hexdigest(),'disassembly_lines':len(lines),'instruction_counts':ins,'dot4_int8_instruction_count':sum(dot4.values()),'dot4_instructions':dot4,'gemv_kernel_present':'gemv_int8_block_kernel' in dis,'quantize_kernel_present':'quantize_act_h128_kernel' in dis,'gfx1100_code_object':True,'disassembly_excerpt':'\n'.join([l for l in lines if 'v_dot' in l.lower()][:20])}
 out['verdict']='PASS' if all(v['gemv_kernel_present'] and v['quantize_kernel_present'] and v['dot4_int8_instruction_count']>0 for v in out['builds'].values()) else 'FAIL'
(ROOT/'B1_ISA_VERIFICATION.json').write_text(json.dumps(out,indent=1)+'\n')
print(json.dumps({k:{kk:v[kk] for kk in ('source_sha256','shared_library_sha256','device_code_sha256','dot4_int8_instruction_count','gemv_kernel_present','quantize_kernel_present')} for k,v in out['builds'].items()},indent=2)); print(out['verdict'])
