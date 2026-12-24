#!/usr/bin/env python3
"""Disassemble the freshly compiled INT8 block GEMV object and verify gfx1100 DOT4 ISA."""
import argparse, hashlib, json, os, pathlib, re, subprocess, sys
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ext-dir',type=pathlib.Path,default=pathlib.Path(os.environ.get('YUE2_ROCM101_ROOT', str(pathlib.Path.home()/'yue2-rocm101')))/'torch_extensions'/'yue2_int8_block_gemv_12c4e7fc6b19df56')
    ap.add_argument('--out',type=pathlib.Path,required=True); a=ap.parse_args()
    obj=a.ext_dir/'block_int8_gemv.cuda.o'
    so=list(a.ext_dir.glob('*.so'))[0]
    root=pathlib.Path(os.environ.get('YUE2_ROCM101_ROOT', str(pathlib.Path.home()/'yue2-rocm101')))/'venv/lib/python3.12/site-packages/_rocm_sdk_devel'
    bdir=root/'lib'/'llvm'/'bin'
    objcopy=str(bdir/'llvm-objcopy'); bundler=str(bdir/'clang-offload-bundler'); objdump=str(bdir/'llvm-objdump')
    fat=a.ext_dir/'hip_fatbin.bin'; dev=a.ext_dir/'device_gfx1100.o'
    subprocess.run([objcopy,'--dump-section',f'.hip_fatbin={fat}',str(obj)],check=True)
    subprocess.run([bundler,'--unbundle','--type=o','--targets=hip-amdgcn-amd-amdhsa--gfx1100',f'--input={fat}',f'--output={dev}'],check=True)
    p=subprocess.run([objdump,'-d',str(dev)],capture_output=True,text=True,check=True)
    disasm=p.stdout
    lines=disasm.splitlines()
    ins={}
    for ln in lines:
        m=re.search(r'\b(v_dot[0-9a-z_]*|v_mfma[0-9a-z_]*|v_fma[a-z0-9_]*)\b',ln)
        if m: ins[m.group(1)]=ins.get(m.group(1),0)+1
    dot4={k:v for k,v in ins.items() if k.startswith('v_dot4')}
    res={'schema':'yue2-int8-isa-verification/1','object':str(obj),'object_sha256':hashlib.sha256(obj.read_bytes()).hexdigest(),
         'shared_library':str(so),'shared_library_sha256':hashlib.sha256(so.read_bytes()).hexdigest(),
         'device_code_object':str(dev),'device_code_sha256':hashlib.sha256(dev.read_bytes()).hexdigest(),
         'disassembler':[objdump,'-d',str(dev)],'disassembly_lines':len(lines),'instruction_counts':ins,
         'dot4_int8_instruction_count':sum(dot4.values()),'dot4_instructions':dot4,
         'gemv_kernel_present':'gemv_int8_block_kernel' in disasm,'quantize_kernel_present':'quantize_act_h128_kernel' in disasm,
         'gfx1100_code_object':True,'verdict':'PASS' if dot4 and 'gemv_int8_block_kernel' in disasm and 'quantize_act_h128_kernel' in disasm else 'FAIL',
         'disassembly_excerpt':'\n'.join([l for l in lines if 'v_dot' in l.lower()][:20])}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:res[k] for k in ('verdict','dot4_int8_instruction_count','dot4_instructions','gemv_kernel_present','quantize_kernel_present')},indent=2))
if __name__=='__main__': main()
