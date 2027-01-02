#!/usr/bin/env python3
"""Generate ISA v0.1 GEMM/ATTN test vectors and the NumPy golden result.

Output layout (one directory per case under --out):

    mem.hex     MEM_WORDS lines, one 32-bit little-endian word each
    desc.hex    DESC_DEPTH lines, one 128-bit descriptor each (MSB first)
    pkt.hex     PKT_DEPTH lines, one 64 B packet each (MSB first)
    expect.hex  expected 32-bit output words, concatenated in `region=` order
    meta.txt    key=value description consumed by tb/tb_isa_v01.cpp
    desc.txt    human readable dump of the packets/descriptors (debug aid)

Bit layouts, the meta keys and the file formats are specified in spec/ and must
stay in sync with rtl/isa_v01_pkg.sv.

The ATTN golden model mirrors the RTL exactly: it reads the exponential LUT
straight out of rtl/luts/isa_v01_exp_lut.svh, so it is a bit-exact model of the
hardware approximation, *not* a float reference.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- geometry ----
ADDR_W = 16
MEM_BYTES = 1 << ADDR_W
MEM_WORDS = MEM_BYTES // 4

PKT_W = 512
DESC_W = 128
DESC_DEPTH = 16
PKT_DEPTH = 8

OP_NOP = 0x00
OP_GEMM = 0x01
OP_ATTN = 0x02

DTYPE_INT8_INT32 = 0
KIND_GEMM = 0
KIND_ATTN = 1
STAGE_FUSED = 0

EXP_SHIFT = 10
EXP_LUT_DEPTH = 64

# ---------------------------------------------------------------- packing -----
def pack_pkt(opcode, flags=0, desc_idx=0, dep_mask=0, comp_token=0, imm0=0, imm1=0):
    """64 B packet -> 512-bit integer (LSB = byte 0 = opcode)."""
    v = 0
    v |= (opcode & 0xFF) << 0
    v |= (flags & 0xFF) << 8
    v |= (desc_idx & 0xFF) << 16
    v |= (dep_mask & 0xFFFF) << 24
    v |= (comp_token & 0xFFFF) << 40
    v |= (imm0 & 0xFF) << 56
    v |= (imm1 & 0xFFFFFFFFFFFFFFFF) << 64
    return v


def pack_desc(base_a, base_b, base_c, m, n, k, stride_a, stride_b, stride_c,
              dtype=DTYPE_INT8_INT32, valid=1, kind=KIND_GEMM, stage=STAGE_FUSED):
    """GEMM descriptor (kind=0)."""
    v = 0
    v |= (base_a & 0xFFFF) << 0
    v |= (base_b & 0xFFFF) << 16
    v |= (base_c & 0xFFFF) << 32
    v |= (m & 0xFF) << 48
    v |= (n & 0xFF) << 56
    v |= (k & 0xFF) << 64
    v |= (stride_a & 0xFFFF) << 72
    v |= (stride_b & 0xFFFF) << 88
    v |= (stride_c & 0xFFFF) << 104
    v |= (dtype & 0x3) << 120
    v |= (valid & 0x1) << 122
    v |= (kind & 0x1) << 123
    v |= (stage & 0x3) << 124
    return v


def pack_attn_desc(base_q, base_k, base_v, base_o, d, s, stride_k, stride_v,
                   dtype=DTYPE_INT8_INT32, valid=1, stage=STAGE_FUSED):
    """ATTN descriptor (kind=1): same 128-bit entry, different interpretation."""
    v = 0
    v |= (base_q & 0xFFFF) << 0
    v |= (base_k & 0xFFFF) << 16
    v |= (base_v & 0xFFFF) << 32
    v |= (base_o & 0xFFFF) << 48
    v |= (d & 0xFF) << 64
    v |= (s & 0xFF) << 72
    v |= (stride_k & 0xFFFF) << 80
    v |= (stride_v & 0xFFFF) << 96
    v |= (dtype & 0x3) << 120
    v |= (valid & 0x1) << 122
    v |= (KIND_ATTN & 0x1) << 123
    v |= (stage & 0x3) << 124
    return v


# ---------------------------------------------------------------- golden ------
def parse_exp_lut(path: Path):
    """Read the RTL LUT literals so the golden model cannot drift from the RTL."""
    text = path.read_text()
    entries = {}
    for idx, val in re.findall(r"6'd(\d+):\s*isa_v01_exp_lut\s*=\s*32'd(\d+);", text):
        entries[int(idx)] = int(val)
    if len(entries) != EXP_LUT_DEPTH or sorted(entries) != list(range(EXP_LUT_DEPTH)):
        raise SystemExit(f"{path}: expected {EXP_LUT_DEPTH} LUT entries, found {len(entries)}")
    return [entries[i] for i in range(EXP_LUT_DEPTH)]


def gemm_golden(a, b):
    return np.matmul(a.astype(np.int32), b.astype(np.int32))


def attn_golden(q, k, v, lut):
    """Bit-exact model of isa_v01_attn: int32 scores, Q16 exp LUT, rounded norm."""
    s_dim, d_dim = k.shape
    scores = [int(sum(int(q[d]) * int(k[s][d]) for d in range(d_dim))) for s in range(s_dim)]
    top = max(scores)
    weights = [lut[min(EXP_LUT_DEPTH - 1, (top - sc) >> EXP_SHIFT)] for sc in scores]
    total = sum(weights)
    out = []
    for d in range(d_dim):
        acc = sum(weights[s] * int(v[s][d]) for s in range(s_dim))
        magnitude = abs(acc)
        qv = (magnitude + total // 2) // total
        out.append(qv if acc >= 0 else -qv)
    return out, scores, weights, total


# ---------------------------------------------------------------- image -------
class Image:
    """Byte-accurate model of the unified A/B/C store plus descriptors/packets."""

    def __init__(self, name):
        self.name = name
        self.mem = bytearray(MEM_BYTES)
        self.desc = [0] * DESC_DEPTH
        self.pkt = []
        self.regions = []          # [(base, word_count)] expected output regions
        self.expect = []
        self.watches = []          # [(base, words, after_token, this_token)]
        self.forbids = []          # [(base, words)]
        self.meta = []
        self.notes = []

    # -- memory helpers ------------------------------------------------------
    def put_matrix(self, base, mat, stride):
        m, n = mat.shape
        for i in range(m):
            for j in range(n):
                self.mem[base + i * stride + j] = int(mat[i, j]) & 0xFF

    def add_region(self, base, words):
        self.regions.append((base, len(words)))
        self.expect.extend(int(w) & 0xFFFFFFFF for w in words)

    # -- descriptor / packet -------------------------------------------------
    def add_desc(self, idx, packed, note):
        self.desc[idx] = packed
        self.notes.append(f"desc[{idx}] {note}")

    def add_gemm(self, idx, **kw):
        self.add_desc(idx, pack_desc(**kw), " ".join(f"{k}={v}" for k, v in kw.items()))

    def add_attn(self, idx, **kw):
        self.add_desc(idx, pack_attn_desc(**kw),
                      "ATTN " + " ".join(f"{k}={v}" for k, v in kw.items()))

    def add_pkt(self, opcode, flags=0, desc_idx=0, dep_mask=0, comp_token=0):
        self.pkt.append(pack_pkt(opcode, flags, desc_idx, dep_mask, comp_token))
        self.notes.append(
            f"pkt[{len(self.pkt)-1}] opcode=0x{opcode:02x} flags=0x{flags:02x} "
            f"desc={desc_idx} dep=0x{dep_mask:04x} token={comp_token}")

    def watch(self, base, words, after_token, this_token):
        self.watches.append((base, words, after_token, this_token))

    def forbid(self, base, words):
        self.forbids.append((base, words))

    def write(self, out_root, lut):
        d = out_root / self.name
        d.mkdir(parents=True, exist_ok=True)

        words = np.frombuffer(bytes(self.mem), dtype="<u4")
        (d / "mem.hex").write_text("".join(f"{int(w):08x}\n" for w in words))
        (d / "desc.hex").write_text("".join(f"{v:032x}\n" for v in self.desc))

        pkts = list(self.pkt) + [0] * (PKT_DEPTH - len(self.pkt))
        (d / "pkt.hex").write_text("".join(f"{v:0128x}\n" for v in pkts))
        (d / "expect.hex").write_text("".join(f"{w:08x}\n" for w in self.expect))

        meta = [
            f"name={self.name}",
            f"pkt_count={len(self.pkt)}",
            f"expect_error={self.expect_error}",
            f"expect_error_code={self.expect_error_code}",
            f"expect_done_mask=0x{self.expect_done_mask:04x}",
            f"expect_idle={self.expect_idle}",
            f"max_run={self.max_run}",
        ]
        if self.expect_final_fe is not None:
            meta.append(f"expect_final_fe_state={self.expect_final_fe}")
        meta += [f"region=0x{base:04x}:{cnt}" for base, cnt in self.regions]
        meta += [f"watch=0x{b:04x}:{w}:{a}:{t}" for b, w, a, t in self.watches]
        meta += [f"forbid_region=0x{b:04x}:{w}" for b, w in self.forbids]
        meta += self.meta
        (d / "meta.txt").write_text("\n".join(meta) + "\n")
        (d / "desc.txt").write_text("\n".join(self.notes) + "\n")
        return d

    # -- defaults ------------------------------------------------------------
    expect_error = 0
    expect_error_code = 0
    expect_done_mask = 0
    expect_idle = 1
    max_run = 200000
    expect_final_fe = None


# ---------------------------------------------------------------- cases -------
A0, B0, C0 = 0x0000, 0x0800, 0x1000
A1, B1, C1 = 0x2000, 0x2800, 0x3000
Q0, K0, V0, O0 = 0x4000, 0x4100, 0x4200, 0x5000
Q1, K1, V1, O1 = 0x6000, 0x6100, 0x6300, 0x7000


def rand_i8(rng, shape):
    return rng.integers(-128, 128, size=shape, dtype=np.int16).astype(np.int8)


def case_gemm_8x8x8(rng, lut):
    img = Image("gemm_8x8x8")
    a = rand_i8(rng, (8, 8))
    b = rand_i8(rng, (8, 8))
    img.put_matrix(A0, a, 8)
    img.put_matrix(B0, b, 8)
    img.add_gemm(0, base_a=A0, base_b=B0, base_c=C0, m=8, n=8, k=8,
                 stride_a=8, stride_b=8, stride_c=32)
    img.add_pkt(OP_GEMM, desc_idx=0, comp_token=1)
    img.add_region(C0, gemm_golden(a, b).reshape(-1))
    img.expect_done_mask = 1 << 1
    return img


def case_gemv_1x8x8(rng, lut):
    """GEMV: the same GEMM macro with M=1 (vector x matrix)."""
    img = Image("gemv_1x8x8")
    a = rand_i8(rng, (1, 8))
    b = rand_i8(rng, (8, 8))
    img.put_matrix(A0, a, 8)
    img.put_matrix(B0, b, 8)
    img.add_gemm(0, base_a=A0, base_b=B0, base_c=C0, m=1, n=8, k=8,
                 stride_a=8, stride_b=8, stride_c=32)
    img.add_pkt(OP_GEMM, desc_idx=0, comp_token=1)
    img.add_region(C0, gemm_golden(a, b).reshape(-1))
    img.expect_done_mask = 1 << 1
    return img


def case_dependency_2pkt(rng, lut):
    """Packet 2 depends on packet 1: it must not issue (or write C1) early."""
    img = Image("dependency_2pkt")
    a0, b0 = rand_i8(rng, (8, 8)), rand_i8(rng, (8, 8))
    a1, b1 = rand_i8(rng, (8, 8)), rand_i8(rng, (8, 8))
    img.put_matrix(A0, a0, 8)
    img.put_matrix(B0, b0, 8)
    img.put_matrix(A1, a1, 8)
    img.put_matrix(B1, b1, 8)

    img.add_gemm(0, base_a=A0, base_b=B0, base_c=C0, m=8, n=8, k=8,
                 stride_a=8, stride_b=8, stride_c=32)
    img.add_gemm(1, base_a=A1, base_b=B1, base_c=C1, m=8, n=8, k=8,
                 stride_a=8, stride_b=8, stride_c=32)

    img.add_pkt(OP_GEMM, desc_idx=0, dep_mask=0x0000, comp_token=1)
    img.add_pkt(OP_GEMM, desc_idx=1, dep_mask=1 << 1, comp_token=2)

    img.add_region(C0, gemm_golden(a0, b0).reshape(-1))
    img.add_region(C1, gemm_golden(a1, b1).reshape(-1))
    img.expect_done_mask = (1 << 1) | (1 << 2)
    img.watch(C1, 64, 1, 2)
    img.meta.append("min_dep_stall=100")
    return img


def case_dep_unsatisfied(rng, lut):
    """A dependency that never becomes true must block issue forever."""
    img = Image("dep_unsatisfied")
    a0, b0 = rand_i8(rng, (8, 8)), rand_i8(rng, (8, 8))
    a1, b1 = rand_i8(rng, (8, 8)), rand_i8(rng, (8, 8))
    a2, b2 = rand_i8(rng, (8, 8)), rand_i8(rng, (8, 8))
    img.put_matrix(A0, a0, 8)
    img.put_matrix(B0, b0, 8)
    img.put_matrix(A1, a1, 8)
    img.put_matrix(B1, b1, 8)
    img.put_matrix(A1 + 0x1000, a2, 8)
    img.put_matrix(B1 + 0x1000, b2, 8)

    img.add_gemm(0, base_a=A0, base_b=B0, base_c=C0, m=8, n=8, k=8,
                 stride_a=8, stride_b=8, stride_c=32)
    img.add_gemm(1, base_a=A1, base_b=B1, base_c=C1, m=8, n=8, k=8,
                 stride_a=8, stride_b=8, stride_c=32)
    img.add_gemm(2, base_a=A1 + 0x1000, base_b=B1 + 0x1000, base_c=0x4000,
                 m=8, n=8, k=8, stride_a=8, stride_b=8, stride_c=32)

    img.add_pkt(OP_GEMM, desc_idx=0, dep_mask=0x0000, comp_token=1)
    img.add_pkt(OP_GEMM, desc_idx=1, dep_mask=1 << 1, comp_token=2)
    img.add_pkt(OP_GEMM, desc_idx=2, dep_mask=1 << 7, comp_token=3)   # token 7 never exists

    img.add_region(C0, gemm_golden(a0, b0).reshape(-1))
    img.add_region(C1, gemm_golden(a1, b1).reshape(-1))
    img.expect_done_mask = (1 << 1) | (1 << 2)
    img.watch(C1, 64, 1, 2)
    img.forbid(0x4000, 64)
    img.expect_idle = 0
    img.max_run = 8000
    img.expect_final_fe = 4
    img.meta.append("min_dep_stall=100")
    return img


def case_oob_desc(rng, lut):
    """base_c + extent crosses MEM_BYTES -> error, nothing written, halt."""
    img = Image("oob_desc")
    a = rand_i8(rng, (8, 8))
    b = rand_i8(rng, (8, 8))
    img.put_matrix(A0, a, 8)
    img.put_matrix(B0, b, 8)

    img.add_gemm(0, base_a=A0, base_b=B0, base_c=0xFF10, m=8, n=8, k=8,
                 stride_a=8, stride_b=8, stride_c=32)
    img.add_gemm(1, base_a=A0, base_b=B0, base_c=C0, m=8, n=8, k=8,
                 stride_a=8, stride_b=8, stride_c=32)

    img.add_pkt(OP_GEMM, desc_idx=0, comp_token=5)
    img.add_pkt(OP_GEMM, desc_idx=1, comp_token=6)

    img.expect_error = 1
    img.expect_error_code = 6          # ERR_DESC_OOB
    img.expect_done_mask = 1 << 5
    return img


def case_accum_4x4x4(rng, lut):
    """4x4x4 tile, second packet accumulates into the same C tile."""
    img = Image("accum_4x4x4")
    a0, b0 = rand_i8(rng, (4, 4)), rand_i8(rng, (4, 4))
    a1, b1 = rand_i8(rng, (4, 4)), rand_i8(rng, (4, 4))
    img.put_matrix(A0, a0, 4)
    img.put_matrix(B0, b0, 4)
    img.put_matrix(A1, a1, 4)
    img.put_matrix(B1, b1, 4)

    img.add_gemm(0, base_a=A0, base_b=B0, base_c=C0, m=4, n=4, k=4,
                 stride_a=4, stride_b=4, stride_c=16)
    img.add_gemm(1, base_a=A1, base_b=B1, base_c=C0, m=4, n=4, k=4,
                 stride_a=4, stride_b=4, stride_c=16)

    img.add_pkt(OP_GEMM, flags=0x0, desc_idx=0, dep_mask=0x0000, comp_token=1)
    img.add_pkt(OP_GEMM, flags=0x1, desc_idx=1, dep_mask=1 << 1, comp_token=2)

    golden = gemm_golden(a0, b0) + gemm_golden(a1, b1)
    img.add_region(C0, golden.reshape(-1))
    img.expect_done_mask = (1 << 1) | (1 << 2)
    return img


def case_attn_decode_d8_s8(rng, lut):
    """D=8, S=8, padded (non-contiguous) K/V row stride."""
    img = Image("attn_decode_d8_s8")
    d_dim, s_dim = 8, 8
    stride = 16                       # rows padded to 16 B on purpose
    q = rand_i8(rng, (1, d_dim))
    k = rand_i8(rng, (s_dim, d_dim))
    v = rand_i8(rng, (s_dim, d_dim))
    img.put_matrix(Q0, q, d_dim)
    img.put_matrix(K0, k, stride)
    img.put_matrix(V0, v, stride)

    img.add_attn(0, base_q=Q0, base_k=K0, base_v=V0, base_o=O0,
                 d=d_dim, s=s_dim, stride_k=stride, stride_v=stride)
    img.add_pkt(OP_ATTN, desc_idx=0, comp_token=1)

    out, scores, weights, total = attn_golden(q[0], k, v, lut)
    img.add_region(O0, out)
    img.expect_done_mask = 1 << 1
    img.notes.append(f"scores={scores}")
    img.notes.append(f"weights={weights} sum={total}")
    img.notes.append(f"O={out}")
    return img


def case_attn_decode_d16_s16(rng, lut):
    """Largest ATTN macro: D=16, S=16, padded K/V rows.

    Covers the shape that the throughput harness streams (`attn_d16s16`) with a
    numeric check, i.e. the pipelined S*D score and PV loops are verified at the
    full macro size, not only at D=8.
    """
    img = Image("attn_decode_d16_s16")
    d_dim, s_dim = 16, 16
    stride = 20                       # rows padded to 20 B on purpose
    q = rand_i8(rng, (1, d_dim))
    k = rand_i8(rng, (s_dim, d_dim))
    v = rand_i8(rng, (s_dim, d_dim))
    img.put_matrix(Q1, q, d_dim)
    img.put_matrix(K1, k, stride)
    img.put_matrix(V1, v, stride)

    img.add_attn(0, base_q=Q1, base_k=K1, base_v=V1, base_o=O1,
                 d=d_dim, s=s_dim, stride_k=stride, stride_v=stride)
    img.add_pkt(OP_ATTN, desc_idx=0, comp_token=1)

    out, scores, weights, total = attn_golden(q[0], k, v, lut)
    img.add_region(O1, out)
    img.expect_done_mask = 1 << 1
    img.notes.append(f"scores={scores}")
    img.notes.append(f"weights={weights} sum={total}")
    img.notes.append(f"O={out}")
    return img


def case_attn_s1(rng, lut):
    """S=1 boundary: softmax degenerates, so O must equal V[0] exactly."""
    img = Image("attn_s1")
    d_dim = 8
    q = rand_i8(rng, (1, d_dim))
    k = rand_i8(rng, (1, d_dim))
    v = rand_i8(rng, (1, d_dim))
    img.put_matrix(Q0, q, d_dim)
    img.put_matrix(K0, k, d_dim)
    img.put_matrix(V0, v, d_dim)

    img.add_attn(0, base_q=Q0, base_k=K0, base_v=V0, base_o=O0,
                 d=d_dim, s=1, stride_k=d_dim, stride_v=d_dim)
    img.add_pkt(OP_ATTN, desc_idx=0, comp_token=1)

    out, scores, weights, total = attn_golden(q[0], k, v, lut)
    if out != [int(x) for x in v[0]]:
        raise SystemExit(f"attn_s1: golden {out} != V[0] {list(map(int, v[0]))}")
    if total != lut[0]:
        raise SystemExit("attn_s1: normalisation sum must be exactly EXP_LUT[0]")
    img.add_region(O0, out)
    img.expect_done_mask = 1 << 1
    img.notes.append(f"score={scores} weight={weights} O={out} (== V[0])")
    return img


def case_attn_dep_chain(rng, lut):
    """GEMM -> ATTN -> GEMM: wait on a GEMM token, then wake a downstream GEMM."""
    img = Image("attn_dep_chain")
    d_dim, s_dim = 8, 8
    q = rand_i8(rng, (1, d_dim))
    k = rand_i8(rng, (s_dim, d_dim))
    v = rand_i8(rng, (s_dim, d_dim))
    img.put_matrix(Q0, q, d_dim)
    img.put_matrix(K0, k, d_dim)
    img.put_matrix(V0, v, d_dim)

    a0, b0 = rand_i8(rng, (4, 4)), rand_i8(rng, (4, 4))
    a1, b1 = rand_i8(rng, (4, 4)), rand_i8(rng, (4, 4))
    img.put_matrix(A0, a0, 4)
    img.put_matrix(B0, b0, 4)
    img.put_matrix(A1, a1, 4)
    img.put_matrix(B1, b1, 4)

    img.add_gemm(0, base_a=A0, base_b=B0, base_c=C0, m=4, n=4, k=4,
                 stride_a=4, stride_b=4, stride_c=16)
    img.add_attn(1, base_q=Q0, base_k=K0, base_v=V0, base_o=O0,
                 d=d_dim, s=s_dim, stride_k=d_dim, stride_v=d_dim)
    img.add_gemm(2, base_a=A1, base_b=B1, base_c=C1, m=4, n=4, k=4,
                 stride_a=4, stride_b=4, stride_c=16)

    img.add_pkt(OP_GEMM, desc_idx=0, dep_mask=0x0000, comp_token=1)
    img.add_pkt(OP_ATTN, desc_idx=1, dep_mask=1 << 1, comp_token=2)   # waits on GEMM
    img.add_pkt(OP_GEMM, desc_idx=2, dep_mask=1 << 2, comp_token=3)   # waits on ATTN

    img.add_region(C0, gemm_golden(a0, b0).reshape(-1))
    attn_out, scores, weights, total = attn_golden(q[0], k, v, lut)
    img.add_region(O0, attn_out)
    img.add_region(C1, gemm_golden(a1, b1).reshape(-1))

    img.expect_done_mask = (1 << 1) | (1 << 2) | (1 << 3)
    img.watch(O0, d_dim, 1, 2)        # ATTN O only after the GEMM token (1)
    img.watch(C1, 16, 2, 3)           # downstream GEMM C only after the ATTN token (2)
    img.meta.append("min_dep_stall=100")
    img.notes.append(f"attn scores={scores} weights={weights} sum={total} O={attn_out}")
    return img


def case_attn_oob(rng, lut):
    """O extent crosses MEM_BYTES -> error, no writes at all, halt."""
    img = Image("attn_oob")
    d_dim, s_dim = 8, 8
    q = rand_i8(rng, (1, d_dim))
    k = rand_i8(rng, (s_dim, d_dim))
    v = rand_i8(rng, (s_dim, d_dim))
    img.put_matrix(Q0, q, d_dim)
    img.put_matrix(K0, k, d_dim)
    img.put_matrix(V0, v, d_dim)

    # 8 int32 outputs from 0xFFF0 need 0x10010 bytes: 16 B past the end.
    img.add_attn(0, base_q=Q0, base_k=K0, base_v=V0, base_o=0xFFF0,
                 d=d_dim, s=s_dim, stride_k=d_dim, stride_v=d_dim)
    img.add_attn(1, base_q=Q0, base_k=K0, base_v=V0, base_o=O0,
                 d=d_dim, s=s_dim, stride_k=d_dim, stride_v=d_dim)

    img.add_pkt(OP_ATTN, desc_idx=0, comp_token=4)
    img.add_pkt(OP_ATTN, desc_idx=1, comp_token=5)

    img.expect_error = 1
    img.expect_error_code = 6
    img.expect_done_mask = 1 << 4
    return img


def case_overlap_gemm_attn(rng, lut):
    """Independent GEMM + ATTN: they must run concurrently and both be correct."""
    img = Image("overlap_gemm_attn")
    d_dim, s_dim = 8, 8
    a = rand_i8(rng, (8, 8))
    b = rand_i8(rng, (8, 8))
    q = rand_i8(rng, (1, d_dim))
    k = rand_i8(rng, (s_dim, d_dim))
    v = rand_i8(rng, (s_dim, d_dim))
    img.put_matrix(A0, a, 8)
    img.put_matrix(B0, b, 8)
    img.put_matrix(Q0, q, d_dim)
    img.put_matrix(K0, k, d_dim)
    img.put_matrix(V0, v, d_dim)

    img.add_gemm(0, base_a=A0, base_b=B0, base_c=C0, m=8, n=8, k=8,
                 stride_a=8, stride_b=8, stride_c=32)
    img.add_attn(1, base_q=Q0, base_k=K0, base_v=V0, base_o=O0,
                 d=d_dim, s=s_dim, stride_k=d_dim, stride_v=d_dim)

    img.add_pkt(OP_GEMM, desc_idx=0, dep_mask=0x0000, comp_token=1)
    img.add_pkt(OP_ATTN, desc_idx=1, dep_mask=0x0000, comp_token=2)   # no dependency

    img.add_region(C0, gemm_golden(a, b).reshape(-1))
    attn_out, scores, weights, total = attn_golden(q[0], k, v, lut)
    img.add_region(O0, attn_out)
    img.expect_done_mask = (1 << 1) | (1 << 2)
    # the two engines must be busy at the same time, otherwise this case would
    # pass on a serial design as well (v0.3: the ATTN macro is ~150 cycles, so the
    # bound is the ATTN duration minus issue skew)
    img.meta.append("min_overlap=100")
    img.notes.append(f"attn scores={scores} weights={weights} sum={total} O={attn_out}")
    return img


def case_overlap_attn_gemm(rng, lut):
    """Same, ATTN issued first: the short macro must still hide under the GEMM."""
    img = Image("overlap_attn_gemm")
    d_dim, s_dim = 8, 8
    a = rand_i8(rng, (8, 8))
    b = rand_i8(rng, (8, 8))
    q = rand_i8(rng, (1, d_dim))
    k = rand_i8(rng, (s_dim, d_dim))
    v = rand_i8(rng, (s_dim, d_dim))
    img.put_matrix(A0, a, 8)
    img.put_matrix(B0, b, 8)
    img.put_matrix(Q0, q, d_dim)
    img.put_matrix(K0, k, d_dim)
    img.put_matrix(V0, v, d_dim)

    img.add_attn(0, base_q=Q0, base_k=K0, base_v=V0, base_o=O0,
                 d=d_dim, s=s_dim, stride_k=d_dim, stride_v=d_dim)
    img.add_gemm(1, base_a=A0, base_b=B0, base_c=C0, m=8, n=8, k=8,
                 stride_a=8, stride_b=8, stride_c=32)

    img.add_pkt(OP_ATTN, desc_idx=0, dep_mask=0x0000, comp_token=1)
    img.add_pkt(OP_GEMM, desc_idx=1, dep_mask=0x0000, comp_token=2)

    attn_out, scores, weights, total = attn_golden(q[0], k, v, lut)
    img.add_region(O0, attn_out)
    img.add_region(C0, gemm_golden(a, b).reshape(-1))
    img.expect_done_mask = (1 << 1) | (1 << 2)
    img.meta.append("min_overlap=100")
    img.notes.append(f"attn scores={scores} weights={weights} sum={total} O={attn_out}")
    return img


CASES = [
    case_gemm_8x8x8,
    case_gemv_1x8x8,
    case_dependency_2pkt,
    case_dep_unsatisfied,
    case_oob_desc,
    case_accum_4x4x4,
    case_attn_decode_d8_s8,
    case_attn_decode_d16_s16,
    case_attn_s1,
    case_attn_dep_chain,
    case_attn_oob,
    case_overlap_gemm_attn,
    case_overlap_attn_gemm,
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="vectors", help="output directory")
    ap.add_argument("--lut", default="rtl/luts/isa_v01_exp_lut.svh",
                    help="RTL exponential LUT (parsed for the golden model)")
    ap.add_argument("--seed", type=int, default=20240101)
    args = ap.parse_args()

    lut = parse_exp_lut(Path(args.lut))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for idx, factory in enumerate(CASES):
        img = factory(np.random.default_rng(args.seed + idx), lut)
        d = img.write(out, lut)
        print(f"generated {d}  regions={len(img.regions)} words={len(img.expect)}")


if __name__ == "__main__":
    main()
