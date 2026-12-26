#!/usr/bin/env python3
"""Static exact-symbol INT8 instruction checker for extracted AMDGPU ELF.

This script deliberately accepts only an extracted little-endian AMDGPU ELF,
never a host shared library. It reports static instruction counts only and
always marks dynamic execution UNVERIFIED. Manual review of the full
disassembly, call targets, aliases and reachable control flow is still needed.
"""
import re, json, hashlib, subprocess, sys
from pathlib import Path
from collections import Counter


def classify(disassembly: str, exact_symbol: str) -> dict:
    """Use unmangled symbol text exactly as printed by objdump without -C."""
    labels = re.compile(r"^\s*([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
    found = 0
    active = False
    ins = []
    for line in disassembly.splitlines():
        label = labels.match(line)
        if label:
            name = label.group(2)
            if name.startswith(exact_symbol + "+0x") and active:
                continue
            active = (name == exact_symbol)
            found += int(active)
            continue
        if not active:
            continue
        asm = line.split("//", 1)[0].split(";", 1)[0].strip()
        asm = re.sub(r"^[0-9a-fA-F]+:\s*", "", asm)
        if not asm or asm[0] == ".":
            continue
        if "<unknown>" in asm or "(bad)" in asm:
            raise ValueError("incomplete disassembly")
        op = asm.split()[0].lower()
        if re.fullmatch(r"[vs]_\w+|global_\w+|flat_\w+|ds_\w+|buffer_\w+", op):
            ins.append((op, line.strip()))
    if found != 1 or len(ins) == 0:
        raise ValueError("need one exact kernel body with decoded instructions")
    dot = [(o, l) for o, l in ins
           if re.fullmatch(r"v_dot4_(?:i32_i(?:u)?8|u32_u8)(?:_e(?:32|64))?", o)]
    wmma = [(o, l) for o, l in ins
            if re.fullmatch(r"v_wmma_i32_16x16x16_(?:iu8|i8|u8)(?:_e(?:32|64))?", o)]
    return dict(symbol=exact_symbol, static_dot4=len(dot),
                static_wmma_int8=len(wmma),
                histogram=dict(Counter(o for o, l in dot + wmma)),
                examples=[l for o, l in dot[:2] + wmma[:2]],
                scope="STATIC_ONLY", dynamic_execution="UNVERIFIED")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: inspect_int8_isa.py LLVM_OBJDUMP AMDGPU_ELF EXACT_MANGLED_SYMBOL")
    tool, obj, symbol = sys.argv[1:]
    raw = Path(obj).read_bytes()
    if raw[:4] != b"\x7fELF" or raw[5] != 1 or int.from_bytes(raw[18:20], "little") != 224:
        raise SystemExit("need extracted little-endian AMDGPU ELF, not host .so")
    dis = subprocess.check_output(
        [tool, "-d", "--no-show-raw-insn", "--mcpu=gfx1100", obj], text=True)
    rec = classify(dis, symbol)
    rec["code_object_sha256"] = hashlib.sha256(raw).hexdigest()
    rec["disassembly_sha256"] = hashlib.sha256(dis.encode()).hexdigest()
    rec["decoder"] = subprocess.check_output(
        [tool, "--version"], text=True).splitlines()[0]
    print(json.dumps(rec, indent=2))
