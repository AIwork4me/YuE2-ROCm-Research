#!/usr/bin/env python3
"""F02 step-27 trigger detail: exact vs fp32-butterfly vs fp64-butterfly on the first mismatching block."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

F = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final")
D = F / "analysis" / "f02_v16" / "diag_step27"
sys.path.insert(0, str(F / "analysis" / "f01_ref_v16"))

HCOEFF = np.float64(181.0 / 2048.0)


def bf16_u16_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    u2 = u + 0x7FFF + lsb
    return (u2 >> 16).astype(np.uint16)


def sylvester(n=128):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


H = sylvester(128) * HCOEFF


def butterfly(x, dtype):
    buf = np.asarray(x, dtype=dtype).copy()
    idx = np.arange(128)
    for stride in (1, 2, 4, 8, 16, 32, 64):
        partner = buf[:, idx ^ stride]
        sign = (idx & stride) == 0
        out = np.empty_like(buf)
        out[:, sign] = buf[:, sign] + partner[:, sign]
        out[:, ~sign] = partner[:, ~sign] - buf[:, ~sign]
        buf = out
    return buf


def sim_blocks(x_u16):
    """Simulate R_exact (torch fp64->f32->bf16), B0 fp32 butterfly, B1 fp64 butterfly."""
    x_u16 = np.asarray(x_u16, dtype=np.uint16).reshape(-1, 128)
    xf32 = bf16_u16_to_f32(x_u16).astype(np.float32)
    xf64 = xf32.astype(np.float64)
    nb = x_u16.shape[0]
    # R_exact: fp64 matmul -> f32 (torch cast) -> bf16 (double rounding)
    rot64 = (xf64 @ H.T).astype(np.float64)
    r_f32 = rot64.astype(np.float32)
    r_u16 = f32_to_bf16_u16(r_f32)
    r_bf16 = bf16_u16_to_f32(r_u16).reshape(nb, 128)
    amax_r = np.abs(r_bf16).max(axis=1).astype(np.float32)
    scale_r = (amax_r.astype(np.float64) / 127.0).astype(np.float32)
    quot_r = (r_bf16 / scale_r[:, None]).astype(np.float32)
    q_r = np.clip(np.rint(quot_r), -127, 127).astype(np.int8)
    # B0: fp32 butterfly -> float32 product -> bf16
    b0 = butterfly(xf32, np.float32)
    b0_pre = (b0 * np.float32(HCOEFF)).astype(np.float32)
    b0_u16 = f32_to_bf16_u16(b0_pre)
    b0_bf16 = bf16_u16_to_f32(b0_u16).reshape(nb, 128)
    amax_b0 = np.abs(b0_bf16).max(axis=1).astype(np.float32)
    scale_b0 = (np.maximum(amax_b0, np.float32(1e-8)) / np.float32(127.0)).astype(np.float32)
    quot_b0 = (b0_bf16 / scale_b0[:, None]).astype(np.float32)
    q_b0 = np.clip(np.rint(quot_b0), -127, 127).astype(np.int8)
    # B1: fp64 butterfly -> double*hcoeff -> float -> bf16
    b1 = butterfly(xf64, np.float64)
    b1_pre = (b1 * HCOEFF).astype(np.float32)
    b1_u16 = f32_to_bf16_u16(b1_pre)
    b1_bf16 = bf16_u16_to_f32(b1_u16).reshape(nb, 128)
    amax_b1 = np.abs(b1_bf16).max(axis=1).astype(np.float32)
    scale_b1 = (amax_b1.astype(np.float64) / 127.0).astype(np.float32)
    quot_b1 = (b1_bf16 / scale_b1[:, None]).astype(np.float32)
    q_b1 = np.clip(np.rint(quot_b1), -127, 127).astype(np.int8)
    return {"rot64": rot64, "r_f32": r_f32, "r_u16": r_u16, "r_bf16": r_bf16,
            "amax_r": amax_r, "scale_r": scale_r, "q_r": q_r,
            "b0_pre": b0_pre, "b0_u16": b0_u16, "b0_bf16": b0_bf16,
            "amax_b0": amax_b0, "scale_b0": scale_b0, "q_b0": q_b0,
            "b1_pre": b1_pre, "b1_u16": b1_u16, "b1_bf16": b1_bf16,
            "amax_b1": amax_b1, "scale_b1": scale_b1, "q_b1": q_b1}


def main():
    cmp = json.loads((D / "diag_compare.json").read_text())
    qd = {a: np.load(D / f"out_{a}" / "quant.npz") for a in ("R", "B0", "B1")}
    fcd = cmp["quant_R_vs_B0"]["first_call_detail"]
    step = int(fcd["step"]); ci = int(fcd["call_index"]); od = int(fcd["ord"])
    print("trigger call", step, ci, od, fcd["slot"], fcd["positions"], fcd["blocks"])
    co = qd["R"]["call_offsets"]; K = int(qd["R"]["qlen"][ci])
    x_u16 = qd["R"]["qx"][co[ci]:co[ci + 1]].reshape(-1, 128)
    nb = x_u16.shape[0]
    sim = sim_blocks(x_u16)
    qr = qd["R"]["qq"][co[ci]:co[ci + 1]].reshape(-1, 128).astype(np.int8); sr = qd["R"]["qs"][qd["R"]["scale_offsets"][ci]:qd["R"]["scale_offsets"][ci+1]]
    qb = qd["B0"]["qq"][co[ci]:co[ci + 1]].reshape(-1, 128).astype(np.int8); sb = qd["B0"]["qs"][qd["B0"]["scale_offsets"][ci]:qd["B0"]["scale_offsets"][ci+1]]
    q1 = qd["B1"]["qq"][co[ci]:co[ci + 1]].reshape(-1, 128).astype(np.int8); s1 = qd["B1"]["qs"][qd["B1"]["scale_offsets"][ci]:qd["B1"]["scale_offsets"][ci+1]]
    print("sim vs captured: R", int((sim["q_r"] != qr).sum()), int((sim["scale_r"] != sr).sum()),
          "B0", int((sim["q_b0"] != qb).sum()), int((sim["scale_b0"] != sb).sum()),
          "B1", int((sim["q_b1"] != q1).sum()), int((sim["scale_b1"] != s1).sum()))

    # oracle on this call's blocks
    from r_oracle import oracle_quantize_blocks
    orc = oracle_quantize_blocks(x_u16)
    print("oracle vs captured: R", int((orc["codes"] != qr).sum()), "B0", int((orc["codes"] != qb).sum()),
          "B1", int((orc["codes"] != q1).sum()), "scale vs R", int((orc["scale"] != sr).sum()))

    # per-block comparison summary in this call
    diffmask = (qr != qb)
    blocks_diff = sorted(set(int(b) for b in np.nonzero(diffmask)[0] // 128))
    print("differing blocks in first call:", blocks_diff[:20], "n=", len(blocks_diff))
    detail = {"step": step, "call_index": ci, "ord": od, "slot": fcd["slot"],
              "K": K, "nblocks": nb, "blocks_diff": blocks_diff,
              "sim_matches_captured": {
                  "R_code_mismatch": int((sim["q_r"] != qr).sum()), "R_scale_mismatch": int((sim["scale_r"] != sr).sum()),
                  "B0_code_mismatch": int((sim["q_b0"] != qb).sum()), "B0_scale_mismatch": int((sim["scale_b0"] != sb).sum()),
                  "B1_code_mismatch": int((sim["q_b1"] != q1).sum()), "B1_scale_mismatch": int((sim["scale_b1"] != s1).sum())},
              "oracle_vs_captured": {"R_code_mismatch": int((orc["codes"] != qr).sum()),
                                      "B0_code_mismatch": int((orc["codes"] != qb).sum()),
                                      "B1_code_mismatch": int((orc["codes"] != q1).sum()),
                                      "scale_mismatch_R": int((orc["scale"] != sr).sum())},
              "captured_scale_diff_blocks": [int(b) for b in np.nonzero(sr != sb)[0]],
              "channels": []}

    for i in np.nonzero(diffmask.reshape(-1))[0][:64]:
        b = int(i) // 128; ch = int(i) % 128
        exact = float(sim["rot64"][b, ch])
        orv = float(orc["rot_f32"][b, ch])
        rv = float(sim["r_bf16"][b, ch]); b0v = float(sim["b0_bf16"][b, ch]); b1v = float(sim["b1_bf16"][b, ch])
        # bf16 neighbour grid around exact: take oracle u16 +/-1 if in same exponent else simply report
        ou = int(orc["rot_u16"][b, ch])
        grid = []
        for du in (-2, -1, 0, 1, 2):
            uu = ou + du
            if 0 <= uu <= 65535:
                grid.append({"u16": uu, "val": float(bf16_u16_to_f32(np.uint16(uu)))})
        cs = {"block": b, "channel": ch, "flat_index": int(i),
              "x_u16": [int(v) for v in x_u16[b]],
              "x_f32": [float(v) for v in bf16_u16_to_f32(x_u16[b])],
              "exact_f64": exact, "oracle_rot_f32": orv,
              "ref_rot_f32": rv, "b0_rot_f32": b0v, "b1_rot_f32": b1v,
              "oracle_u16": ou, "ref_u16": int(sim["r_u16"][b, ch]),
              "b0_u16": int(sim["b0_u16"][b, ch]), "b1_u16": int(sim["b1_u16"][b, ch]),
              "b0_pre_bf16_f32": float(sim["b0_pre"][b, ch]), "b1_pre_bf16_f32": float(sim["b1_pre"][b, ch]),
              "ref_code": int(qr[b, ch]), "b0_code": int(qb[b, ch]), "b1_code": int(q1[b, ch]),
              "oracle_code": int(orc["codes"][b, ch]),
              "ref_scale": float(sr[b]), "b0_scale": float(sb[b]), "b1_scale": float(s1[b]),
              "oracle_scale": float(orc["scale"][b]),
              "exact_quot_ref_scale": float(np.float32(np.float32(exact) / sr[b])) if sr[b] != 0 else None,
              "grid": grid}
        detail["channels"].append(cs)
        print("CH", b, ch, "exact", exact, "oracle", orv, "ref", rv, "b0", b0v,
              "codes r/b0/b1/or", cs["ref_code"], cs["b0_code"], cs["b1_code"], cs["oracle_code"],
              "scales", sr[b], sb[b], s1[b])

    (D / "trigger_detail.json").write_text(json.dumps(detail, indent=2) + "\n")
    print("wrote trigger_detail.json")


if __name__ == "__main__":
    main()
