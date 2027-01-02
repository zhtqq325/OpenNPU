"""Encoder / decoder for the OpenNPU custom ISA v0.1 slice.

The slice is a 64 B control packet + 16 x 128 bit descriptor table + 16 one-shot
completion tokens, driving two macros: an 8x8x8 int8 GEMM and a fused
single-query decode attention.  This module is the *only* place that knows the
bit layout; everything else (`compiler`, `ref_exec`, `vectors`) goes through the
dataclasses defined here.

Source of truth
---------------
``spec/isa_v01.json`` is a verbatim copy of
``isa_v01_rtl/spec/isa_v01.json`` (the RTL prototype's machine-readable
contract, itself validated against ``rtl/isa_v01_pkg.sv`` by the RTL's own
``scripts/check_spec.py``).  Nothing here re-interprets the spec: the field
tables below mirror it and :func:`verify_against_spec` re-checks every constant
and every field position, so a drift on either side fails a unit test instead of
silently emitting a bad packet stream.

No new opcode
-------------
The slice has exactly three opcodes (NOP, GEMM, ATTN) and two descriptor kinds.
Everything the decoder needs but the ISA cannot express -- vector add, copy,
requantisation, LayerNorm, causal masking, split-KV, multi-tile GEMM -- is
listed in :data:`GAPS` and is handled either at compile time or by an explicit
host step recorded in the program manifest.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Geometry (spec.geometry)
# ---------------------------------------------------------------------------
ADDR_W = 16
MEM_BYTES = 1 << ADDR_W
MEM_WORDS = MEM_BYTES // 4
DATA_W = 32
PKT_BYTES = 64
PKT_BITS = 512
DESC_BITS = 128
DESC_BYTES = DESC_BITS // 8
TOK_W = 16
TOKENS = 16                 # 16 one-shot completion tokens, no re-arm
DESC_DEPTH = 16
DESC_IDX_W = 4
PKT_DEPTH = 8

TILE_M = 8
TILE_N = 8
TILE_K = 8

ATTN_D_MAX = 16
ATTN_S_MAX = 16

EXP_SHIFT = 10              # (m - score) >> 10 selects the LUT entry
LUT_DEPTH = 64
LUT_FRAC = 16               # Q16; LUT[0] == 65536 == 1.0

DTYPE_INT8_INT32 = 0
STAGE_FUSED = 0

FLAG_ACCUM = 1 << 0
FLAG_RESERVED_MASK = 0xFE   # packet flags bits 7:1 are reserved

WORD_ALIGN = 4              # C/O are int32 word accesses

# ---------------------------------------------------------------------------
# v0.2 additions (ARCH_v0.2.md 2.8): capability word, ISA level, payload words
# ---------------------------------------------------------------------------
ISA_LEVEL_V01 = 0x0001
ISA_LEVEL_V02 = 0x0002
ISA_LEVEL_V03 = 0x0003

CAPS2_M1_256 = 1 << 0
CAPS2_M2_128 = 1 << 1
CAPS2_GQA_KV_MAP = 1 << 2
CAPS2_KV_INT8 = 1 << 3
CAPS2_BATCH32 = 1 << 4
CAPS2_MULTI_SLICE = 1 << 5
CAPS2_PER_ENGINE_INFLIGHT = 1 << 6
CAPS2_MACRO_SPAN_8K = 1 << 7
CAPS2_KV_SEG_128M = 1 << 8
CAPS2_KV_V_DEQUANT = 1 << 9
CAPS2_M8_32 = 1 << 10
CAPS2_VPU_MICRO = 1 << 11      # v0.3: OP3 vector/normalisation micro-op block
CAPS2_ROPE = 1 << 12           # v0.3: Q15 rotary-position micro-op
CAPS2_HOST_STEP_FREE = 1 << 13  # v0.3: a layer can run with zero host steps
CAPS2_RESERVED = 0xFFFF_0000    # bits 14..31

#: What the Python model implements (a **v0.3** device).  The M=1/2/8 PE morphing
#: (bits 0/1/10) and the macro-span verifier knob (bit 7) are still not modelled,
#: so a mirror that requires them is rejected instead of silently running.
CAPS2_MODEL = (CAPS2_GQA_KV_MAP | CAPS2_KV_INT8 | CAPS2_BATCH32
               | CAPS2_MULTI_SLICE | CAPS2_KV_SEG_128M | CAPS2_KV_V_DEQUANT
               | CAPS2_VPU_MICRO | CAPS2_ROPE | CAPS2_HOST_STEP_FREE)

#: What a v0.2 device offers: everything above minus the v0.3 micro-ops.
CAPS2_MODEL_V02 = CAPS2_MODEL & ~(CAPS2_VPU_MICRO | CAPS2_ROPE | CAPS2_HOST_STEP_FREE)

#: Capabilities a GQA + int8-KV image (v0.2) needs from the device.
CAPS2_GQA_IMAGE = CAPS2_GQA_KV_MAP | CAPS2_KV_INT8 | CAPS2_KV_V_DEQUANT

#: Capabilities an all-in-ISA layer (v0.3) needs.
CAPS2_V03_IMAGE = CAPS2_GQA_IMAGE | CAPS2_VPU_MICRO | CAPS2_HOST_STEP_FREE

#: 56 B of payload behind the 8 B control prefix: w0..w13.
PAYLOAD_WORDS = 14
PAYLOAD_BITS = 8 * 4 * PAYLOAD_WORDS
PAYLOAD_LSB = 64             # payload starts after opcode/flags/desc_idx/dep/token/imm0

KV_SEG_SHIFT_DEFAULT = 27    # 128 MiB KV segment (ARCH_v0.2.md 2.8)
SLOT_BYTES = 32              # OP35 slot entry: token_id, kv_base, seq_len, state, done


class IsaError(ValueError):
    """A packet/descriptor that cannot be encoded or that the RTL would fault on."""


class Op(IntEnum):
    NOP = 0
    GEMM = 1
    ATTN = 2
    # v0.3: vector / normalisation / control micro-op block (spec only, no RTL)
    VPU = 3
    # v0.2 additions (ARCH_v0.2.md 2.2); 37..63 stay reserved
    KV_META = 34
    TOKEN_SLOTS = 35
    SLICE_MAP = 36


V2_OPS = (Op.KV_META, Op.TOKEN_SLOTS, Op.SLICE_MAP)
V3_OPS = (Op.VPU,)


class DescKind(IntEnum):
    GEMM = 0
    ATTN = 1


class Err(IntEnum):
    """Error codes of spec.error_codes, in the order the front-end checks them.

    ``UNSUPPORTED_CAP``/``KV_META`` are v0.2 extensions (ARCH_v0.2.md 2.8):
    codes 10/11 are not in the v0.1 spec, which stops at 9.
    """

    NONE = 0
    OPCODE = 1
    DESC_INDEX = 2
    DESC_INVALID = 3
    DTYPE = 4
    DIMS = 5
    DESC_OOB = 6
    TOKEN = 7
    DESC_KIND = 8
    STAGE = 9
    UNSUPPORTED_CAP = 10
    KV_META = 11
    VPU = 12                 # v0.3: micro-op fault (bad operand/flag)


ERR_NAME = {int(v): v.name for v in Err}


def err_name(code: int) -> str:
    return ERR_NAME.get(int(code), f"UNKNOWN({int(code)})")


# ---------------------------------------------------------------------------
# Field layout (spec.packet.fields, spec.descriptor.*)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Field:
    name: str
    lsb: int
    width: int

    @property
    def msb(self) -> int:
        return self.lsb + self.width - 1

    @property
    def mask(self) -> int:
        return ((1 << self.width) - 1) << self.lsb

    def get(self, word: int) -> int:
        return (word >> self.lsb) & ((1 << self.width) - 1)

    def put(self, word: int, value: int) -> int:
        if value < 0:
            value += 1 << self.width
        if not 0 <= value < (1 << self.width):
            raise IsaError(f"{self.name}={value} does not fit in {self.width} bits")
        return (word & ~self.mask) | (value << self.lsb)


PKT_OPCODE = Field("opcode", 0, 8)
PKT_FLAGS = Field("flags", 8, 8)
PKT_DESC_IDX = Field("desc_idx", 16, 8)
PKT_DEP_MASK = Field("dep_mask", 24, 16)
PKT_COMP_TOKEN = Field("comp_token", 40, 16)
PKT_IMM0 = Field("imm0", 56, 8)
PKT_IMM1 = Field("imm1", 64, 64)
PKT_RESERVED = Field("reserved", 128, 384)

PACKET_FIELDS = (
    PKT_OPCODE, PKT_FLAGS, PKT_DESC_IDX, PKT_DEP_MASK,
    PKT_COMP_TOKEN, PKT_IMM0, PKT_IMM1, PKT_RESERVED,
)

# v0.2 extended flags word (payload w0 = packet bytes 8..11).  Bit numbers are
# the ones in ARCH_v0.2.md 2.1/2.2; bits 7:0 are the existing control byte, so
# they are not repeated here and must be zero in w0.
FLAG2_M_TILE_SEL = Field("m_tile_sel", 14, 2)
FLAG2_M_ALIGN_RELAXED = Field("m_align_relaxed", 16, 1)
FLAG2_BATCH_SLOTS = Field("batch_slots", 17, 1)
FLAG2_KV_META_ID = Field("kv_meta_id", 18, 7)
FLAG2_KV_INT8 = Field("kv_int8", 25, 1)
FLAG2_MULTI_SLICE = Field("multi_slice", 26, 1)

FLAG2_FIELDS = (
    FLAG2_M_TILE_SEL, FLAG2_M_ALIGN_RELAXED, FLAG2_BATCH_SLOTS,
    FLAG2_KV_META_ID, FLAG2_KV_INT8, FLAG2_MULTI_SLICE,
)

FLAG2_ALLOWED = 0x07FF_C000     # bits 26:14, the only ones v0.2 defines
FLAG2_RESERVED_MASK = ~FLAG2_ALLOWED & 0xFFFF_FFFF

DESC_DTYPE = Field("dtype", 120, 2)
DESC_VALID = Field("valid", 122, 1)
DESC_KIND = Field("kind", 123, 1)
DESC_STAGE = Field("stage", 124, 2)
DESC_TOP_RESERVED_BITS = 2   # [127:126], not listed as a field in the spec

DESC_COMMON_FIELDS = (DESC_DTYPE, DESC_VALID, DESC_KIND, DESC_STAGE)

DESC_BASE_A = Field("base_a", 0, 16)
DESC_BASE_B = Field("base_b", 16, 16)
DESC_BASE_C = Field("base_c", 32, 16)
DESC_M = Field("m", 48, 8)
DESC_N = Field("n", 56, 8)
DESC_K = Field("k", 64, 8)
DESC_STRIDE_A = Field("stride_a", 72, 16)
DESC_STRIDE_B = Field("stride_b", 88, 16)
DESC_STRIDE_C = Field("stride_c", 104, 16)

GEMM_FIELDS = (
    DESC_BASE_A, DESC_BASE_B, DESC_BASE_C,
    DESC_M, DESC_N, DESC_K,
    DESC_STRIDE_A, DESC_STRIDE_B, DESC_STRIDE_C,
)

DESC_ATTN_BASE_Q = Field("base_q", 0, 16)
DESC_ATTN_BASE_K = Field("base_k", 16, 16)
DESC_ATTN_BASE_V = Field("base_v", 32, 16)
DESC_ATTN_BASE_O = Field("base_o", 48, 16)
DESC_ATTN_D = Field("d", 64, 8)
DESC_ATTN_S = Field("s", 72, 8)
DESC_ATTN_STRIDE_K = Field("stride_k", 80, 16)
DESC_ATTN_STRIDE_V = Field("stride_v", 96, 16)
DESC_ATTN_RESERVED = Field("reserved", 112, 8)

ATTN_FIELDS = (
    DESC_ATTN_BASE_Q, DESC_ATTN_BASE_K, DESC_ATTN_BASE_V, DESC_ATTN_BASE_O,
    DESC_ATTN_D, DESC_ATTN_S, DESC_ATTN_STRIDE_K, DESC_ATTN_STRIDE_V,
    DESC_ATTN_RESERVED,
)


def _check_tiling(fields: Sequence[Field], bits: int) -> None:
    """Fields must tile [0, bits) without overlap (the same rule check_spec.py uses)."""
    covered = 0
    for f in fields:
        span = ((1 << f.width) - 1) << f.lsb
        if covered & span:
            raise IsaError(f"field {f.name} overlaps a previous field")
        if f.msb >= bits:
            raise IsaError(f"field {f.name} exceeds {bits} bits")
        covered |= span


# ---------------------------------------------------------------------------
# Exponential LUT (spec.attention.lut_formula)
# ---------------------------------------------------------------------------
def build_exp_lut() -> tuple[int, ...]:
    """EXP_LUT[u] = round_half_up(2^16 * exp(-u/8)), u = 0..63.

    The spec ships the 64 literals; they are recomputed here from the documented
    formula so that the table cannot be transcribed wrong.  A unit test compares
    this tuple with the spec list entry by entry.
    """
    return tuple(int(math.floor(2 ** LUT_FRAC * math.exp(-u / 8.0) + 0.5)) for u in range(LUT_DEPTH))


EXP_LUT: tuple[int, ...] = build_exp_lut()


# ---------------------------------------------------------------------------
# Packet
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Packet:
    """One 64 B control packet (spec.packet).

    ``imm1`` is bits 64..127 of the word, i.e. payload words ``w0``/``w1`` of
    ARCH_v0.2.md.  ``ext`` holds payload words ``w2..w13`` (bits 128..511) for
    v0.2 packets; it is the empty tuple for every v0.1 packet, whose reserved
    tail must stay zero.
    """

    opcode: int = Op.NOP
    flags: int = 0
    desc_idx: int = 0
    dep_mask: int = 0
    comp_token: int = 0
    imm0: int = 0
    imm1: int = 0
    ext: tuple[int, ...] = ()

    # -- helpers ------------------------------------------------------------
    @property
    def accum(self) -> bool:
        return bool(self.flags & FLAG_ACCUM)

    @property
    def payload(self) -> tuple[int, ...]:
        """The 14 payload words w0..w13 (zero-extended when ``ext`` is empty)."""
        tail = self.ext or (0,) * (PAYLOAD_WORDS - 2)
        return (self.imm1 & 0xFFFF_FFFF, (self.imm1 >> 32) & 0xFFFF_FFFF) + tuple(tail)

    @property
    def ext_flags(self) -> int:
        """v0.2 flags word w0 (bits 26:14 only)."""
        return self.imm1 & 0xFFFF_FFFF

    def flag2(self, field: Field) -> int:
        return field.get(self.ext_flags)

    def dep_tokens(self) -> list[int]:
        return [t for t in range(TOKENS) if self.dep_mask >> t & 1]

    @property
    def kind(self) -> DescKind | None:
        if self.opcode == Op.GEMM or self.opcode == Op.VPU:
            return DescKind.GEMM
        if self.opcode == Op.ATTN:
            return DescKind.ATTN
        return None

    # -- validation ---------------------------------------------------------
    def validate(self) -> None:
        if not 0 <= int(self.opcode) <= 0xFF:
            raise IsaError(f"opcode {self.opcode} does not fit in 8 bits")
        for name, value, width in (
            ("flags", self.flags, 8),
            ("desc_idx", self.desc_idx, 8),
            ("dep_mask", self.dep_mask, 16),
            ("comp_token", self.comp_token, 16),
            ("imm0", self.imm0, 8),
            ("imm1", self.imm1, 64),
        ):
            if not 0 <= int(value) < (1 << width):
                raise IsaError(f"{name}={value} does not fit in {width} bits")
        if self.flags & FLAG_RESERVED_MASK:
            raise IsaError(f"flags 0x{self.flags:02x} sets reserved bits 7:1")
        if self.ext:
            if len(self.ext) != PAYLOAD_WORDS - 2:
                raise IsaError(f"ext must hold {PAYLOAD_WORDS - 2} words, got {len(self.ext)}")
            for i, word in enumerate(self.ext):
                if not 0 <= int(word) < (1 << 32):
                    raise IsaError(f"payload w{i + 2}={word} does not fit in 32 bits")
        if int(self.opcode) in V2_OPS and (self.imm1 & 0xFFFF_FFFF):
            # the control opcodes have no extended-flags word
            raise IsaError(f"opcode {int(self.opcode)} must keep payload w0 zero")

    # -- codec --------------------------------------------------------------
    def encode(self) -> int:
        self.validate()
        v = 0
        for field, value in (
            (PKT_OPCODE, self.opcode), (PKT_FLAGS, self.flags),
            (PKT_DESC_IDX, self.desc_idx), (PKT_DEP_MASK, self.dep_mask),
            (PKT_COMP_TOKEN, self.comp_token), (PKT_IMM0, self.imm0),
            (PKT_IMM1, self.imm1),
        ):
            v = field.put(v, int(value))
        for i, word in enumerate(self.ext):
            v |= int(word) << (128 + 32 * i)
        return v

    @classmethod
    def decode(cls, raw: int) -> "Packet":
        if not 0 <= raw < (1 << PKT_BITS):
            raise IsaError(f"packet 0x{raw:x} exceeds {PKT_BITS} bits")
        ext = tuple((raw >> (128 + 32 * i)) & 0xFFFF_FFFF
                    for i in range(PAYLOAD_WORDS - 2))
        return cls(
            opcode=PKT_OPCODE.get(raw),
            flags=PKT_FLAGS.get(raw),
            desc_idx=PKT_DESC_IDX.get(raw),
            dep_mask=PKT_DEP_MASK.get(raw),
            comp_token=PKT_COMP_TOKEN.get(raw),
            imm0=PKT_IMM0.get(raw),
            imm1=PKT_IMM1.get(raw),
            ext=ext if any(ext) else (),
        )

    @classmethod
    def from_words(cls, opcode: int, words: Sequence[int], *, flags: int = 0,
                   desc_idx: int = 0, dep_mask: int = 0, comp_token: int = 0,
                   imm0: int = 0) -> "Packet":
        """Build a v0.2 packet from its 14 payload words w0..w13."""
        if len(words) != PAYLOAD_WORDS:
            raise IsaError(f"payload needs {PAYLOAD_WORDS} words, got {len(words)}")
        vals = [int(w) & 0xFFFF_FFFF for w in words]
        imm1 = vals[0] | vals[1] << 32
        ext = tuple(vals[2:])
        return cls(opcode=opcode, flags=flags, desc_idx=desc_idx, dep_mask=dep_mask,
                   comp_token=comp_token, imm0=imm0, imm1=imm1,
                   ext=ext if any(ext) else ())

    def to_bytes(self) -> bytes:
        return self.encode().to_bytes(PKT_BYTES, "little")

    @classmethod
    def from_bytes(cls, data: bytes) -> "Packet":
        if len(data) != PKT_BYTES:
            raise IsaError(f"packet must be {PKT_BYTES} B, got {len(data)}")
        return cls.decode(int.from_bytes(data, "little"))

    @classmethod
    def from_hex(cls, text: str) -> "Packet":
        """Parse the pkt.hex form: 128 hex digits, most significant digit first."""
        text = text.strip()
        if len(text) != PKT_BYTES * 2:
            raise IsaError(f"packet hex must be {PKT_BYTES * 2} digits, got {len(text)}")
        return cls.decode(int(text, 16))

    def to_hex(self) -> str:
        return f"{self.encode():0{PKT_BYTES * 2}x}"


def pack_packets(packets: Iterable[Packet]) -> bytes:
    return b"".join(p.to_bytes() for p in packets)


# ---------------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GemmDescriptor:
    """kind = 0: single 8x8x8-ish int8 tile (m, n, k in 1..8)."""

    base_a: int
    base_b: int
    base_c: int
    m: int
    n: int
    k: int
    stride_a: int
    stride_b: int
    stride_c: int
    dtype: int = DTYPE_INT8_INT32
    valid: bool = True
    stage: int = STAGE_FUSED

    kind = DescKind.GEMM

    # -- extents (mirrors isa_v01_frontend.sv) ------------------------------
    def extents(self) -> tuple[int, int, int]:
        ext_a = (self.m - 1) * self.stride_a + self.k
        ext_b = (self.k - 1) * self.stride_b + self.n
        ext_c = (self.m - 1) * self.stride_c + 4 * self.n
        return ext_a, ext_b, ext_c

    def faults(self, mem_bytes: int = MEM_BYTES) -> int:
        """First fault code the RTL front-end would report, or Err.NONE."""
        if min(self.m, self.n, self.k) < 1 or max(self.m, self.n, self.k) > 8:
            return Err.DIMS
        ext_a, ext_b, ext_c = self.extents()
        if (self.base_a + ext_a > mem_bytes or self.base_b + ext_b > mem_bytes
                or self.base_c + ext_c > mem_bytes):
            return Err.DESC_OOB
        return Err.NONE

    def validate(self) -> None:
        _check_common(self.dtype, self.valid, self.stage)
        for name in ("base_a", "base_b", "base_c", "stride_a", "stride_b", "stride_c"):
            _check_u16(name, getattr(self, name))
        for name in ("m", "n", "k"):
            v = getattr(self, name)
            if not 1 <= v <= 8:
                raise IsaError(f"GEMM {name}={v} outside 1..8 (spec.limits.gemm)")
        if self.base_c % WORD_ALIGN:
            raise IsaError(f"base_c=0x{self.base_c:04x} is not {WORD_ALIGN} B aligned")
        if self.stride_c % WORD_ALIGN:
            raise IsaError(f"stride_c={self.stride_c} is not {WORD_ALIGN} B aligned")

    def warnings(self) -> list[str]:
        out = []
        if self.base_c % WORD_ALIGN or self.stride_c % WORD_ALIGN:
            out.append("C word port rounds the low two address bits down")
        return out

    def encode(self) -> int:
        self.validate()
        v = 0
        for field, value in (
            (DESC_BASE_A, self.base_a), (DESC_BASE_B, self.base_b),
            (DESC_BASE_C, self.base_c), (DESC_M, self.m), (DESC_N, self.n),
            (DESC_K, self.k), (DESC_STRIDE_A, self.stride_a),
            (DESC_STRIDE_B, self.stride_b), (DESC_STRIDE_C, self.stride_c),
            (DESC_DTYPE, self.dtype), (DESC_VALID, 1 if self.valid else 0),
            (DESC_KIND, int(DescKind.GEMM)), (DESC_STAGE, self.stage),
        ):
            v = field.put(v, int(value))
        return v

    @classmethod
    def decode(cls, raw: int) -> "GemmDescriptor":
        return cls(
            base_a=DESC_BASE_A.get(raw), base_b=DESC_BASE_B.get(raw),
            base_c=DESC_BASE_C.get(raw), m=DESC_M.get(raw), n=DESC_N.get(raw),
            k=DESC_K.get(raw), stride_a=DESC_STRIDE_A.get(raw),
            stride_b=DESC_STRIDE_B.get(raw), stride_c=DESC_STRIDE_C.get(raw),
            dtype=DESC_DTYPE.get(raw), valid=bool(DESC_VALID.get(raw)),
            stage=DESC_STAGE.get(raw),
        )


@dataclass(frozen=True)
class AttnDescriptor:
    """kind = 1: fused single-query, single-head decode attention."""

    base_q: int
    base_k: int
    base_v: int
    base_o: int
    d: int
    s: int
    stride_k: int
    stride_v: int
    dtype: int = DTYPE_INT8_INT32
    valid: bool = True
    stage: int = STAGE_FUSED

    kind = DescKind.ATTN

    def extents(self) -> tuple[int, int, int, int]:
        return (
            self.d,
            (self.s - 1) * self.stride_k + self.d,
            (self.s - 1) * self.stride_v + self.d,
            4 * self.d,
        )

    def faults(self, mem_bytes: int = MEM_BYTES) -> int:
        if min(self.d, self.s) < 1 or self.d > ATTN_D_MAX or self.s > ATTN_S_MAX:
            return Err.DIMS
        if self.stage != STAGE_FUSED:
            return Err.STAGE
        ext_q, ext_k, ext_v, ext_o = self.extents()
        if (self.base_q + ext_q > mem_bytes or self.base_k + ext_k > mem_bytes
                or self.base_v + ext_v > mem_bytes or self.base_o + ext_o > mem_bytes):
            return Err.DESC_OOB
        return Err.NONE

    def validate(self) -> None:
        _check_common(self.dtype, self.valid, self.stage)
        for name in ("base_q", "base_k", "base_v", "base_o", "stride_k", "stride_v"):
            _check_u16(name, getattr(self, name))
        if not 1 <= self.d <= ATTN_D_MAX:
            raise IsaError(f"ATTN d={self.d} outside 1..{ATTN_D_MAX}")
        if not 1 <= self.s <= ATTN_S_MAX:
            raise IsaError(f"ATTN s={self.s} outside 1..{ATTN_S_MAX}")
        if self.stage != STAGE_FUSED:
            raise IsaError(f"ATTN stage={self.stage}: split-KV is not implemented (ERR_STAGE)")
        if self.base_o % WORD_ALIGN:
            raise IsaError(f"base_o=0x{self.base_o:04x} is not {WORD_ALIGN} B aligned")

    def warnings(self) -> list[str]:
        return []

    def encode(self) -> int:
        self.validate()
        v = 0
        for field, value in (
            (DESC_ATTN_BASE_Q, self.base_q), (DESC_ATTN_BASE_K, self.base_k),
            (DESC_ATTN_BASE_V, self.base_v), (DESC_ATTN_BASE_O, self.base_o),
            (DESC_ATTN_D, self.d), (DESC_ATTN_S, self.s),
            (DESC_ATTN_STRIDE_K, self.stride_k), (DESC_ATTN_STRIDE_V, self.stride_v),
            (DESC_DTYPE, self.dtype), (DESC_VALID, 1 if self.valid else 0),
            (DESC_KIND, int(DescKind.ATTN)), (DESC_STAGE, self.stage),
        ):
            v = field.put(v, int(value))
        return v

    @classmethod
    def decode(cls, raw: int) -> "AttnDescriptor":
        return cls(
            base_q=DESC_ATTN_BASE_Q.get(raw), base_k=DESC_ATTN_BASE_K.get(raw),
            base_v=DESC_ATTN_BASE_V.get(raw), base_o=DESC_ATTN_BASE_O.get(raw),
            d=DESC_ATTN_D.get(raw), s=DESC_ATTN_S.get(raw),
            stride_k=DESC_ATTN_STRIDE_K.get(raw), stride_v=DESC_ATTN_STRIDE_V.get(raw),
            dtype=DESC_DTYPE.get(raw), valid=bool(DESC_VALID.get(raw)),
            stage=DESC_STAGE.get(raw),
        )


Descriptor = GemmDescriptor | AttnDescriptor


def _check_u16(name: str, value: int) -> None:
    if not 0 <= int(value) < (1 << 16):
        raise IsaError(f"{name}={value} does not fit in 16 bits")


def _check_common(dtype: int, valid: bool, stage: int) -> None:
    if dtype != DTYPE_INT8_INT32:
        raise IsaError(f"dtype={dtype} is reserved (only int8 -> int32 exists)")
    if not valid:
        raise IsaError("descriptor valid bit must be set")
    if not 0 <= int(stage) < 4:
        raise IsaError(f"stage={stage} does not fit in 2 bits")


def decode_descriptor(raw: int) -> Descriptor:
    if not 0 <= raw < (1 << DESC_BITS):
        raise IsaError(f"descriptor 0x{raw:x} exceeds {DESC_BITS} bits")
    if DESC_KIND.get(raw) == int(DescKind.ATTN):
        return AttnDescriptor.decode(raw)
    return GemmDescriptor.decode(raw)


def desc_bytes(desc: Descriptor) -> bytes:
    return desc.encode().to_bytes(DESC_BYTES, "little")


# ---------------------------------------------------------------------------
# bf16 scale encoding (ARCH_v0.2.md 2.2: k_scale/v_scale are bf16 words)
# ---------------------------------------------------------------------------
def f32_to_bf16_bits(value: float) -> int:
    """Round-to-nearest-even conversion to a 16-bit bf16 pattern."""
    bits = struct.unpack(">I", struct.pack(">f", float(value)))[0]
    if bits & 0x7F80_0000 == 0x7F80_0000:        # inf / NaN: keep it canonical
        return (bits >> 16) & 0xFFFF
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def bf16_bits_to_f32(bits: int) -> float:
    return struct.unpack(">f", struct.pack(">I", (int(bits) & 0xFFFF) << 16))[0]


def to_bf16(value: float) -> float:
    """The value a v0.2 mirror actually sees after the bf16 round trip."""
    return bf16_bits_to_f32(f32_to_bf16_bits(value))


# ---------------------------------------------------------------------------
# v0.2 control records (ARCH_v0.2.md 2.2): OP34 / OP35 / OP36
#
# Payload mapping used here: word ``wk`` of the doc lives in packet bytes
# ``8+4k .. 11+4k``.  The record's existing 8 B control prefix already carries
# the opcode, so payload ``w0`` is *not* a copy of it: for OP2 it is the 32-bit
# extended flags word, for the control opcodes it is unused (must be 0) and the
# doc's ``w1..w13`` keep their documented numbers.
# ---------------------------------------------------------------------------
class KvMetaError(IsaError):
    pass


@dataclass(frozen=True)
class KvMeta:
    """OP34: one entry of the 128-entry KV view table."""

    meta_id: int
    kv_base: int
    token_stride: int
    head_stride: int
    kv_heads: int
    q_per_kv: int
    seq_len: int
    k_scale: float
    v_scale: float
    k_zp: int = 0
    v_zp: int = 0
    layer_id: int = 0
    int8: bool = True
    v_dequant: bool = True
    dual_layer: bool = False
    seg_shift: int = KV_SEG_SHIFT_DEFAULT

    # -- derived ------------------------------------------------------------
    @property
    def kv_block(self) -> int:
        """Bytes of K (or V) per token: ``Hkv * head_stride``."""
        return self.kv_heads * self.head_stride

    def address(self, pos: int, kv_head: int) -> tuple[int, int]:
        """(k_addr, v_addr) of key/value `pos` of `kv_head` (token-major layout)."""
        if not 0 <= kv_head < self.kv_heads:
            raise IsaError(f"kv_head {kv_head} outside 0..{self.kv_heads - 1}")
        if not 0 <= pos < max(self.seq_len, 1):
            raise IsaError(f"position {pos} outside the {self.seq_len}-token view")
        base_k = self.kv_base + pos * self.token_stride + kv_head * self.head_stride
        return base_k, base_k + self.kv_block

    def kv_head_for(self, q_head: int) -> int:
        """GQA map: ``kv_head = q_head // q_per_kv``."""
        if not 0 <= q_head < self.kv_heads * self.q_per_kv:
            raise IsaError(
                f"q_head {q_head} outside 0..{self.kv_heads * self.q_per_kv - 1} "
                f"({self.kv_heads} KV heads x {self.q_per_kv})")
        return q_head // self.q_per_kv

    def span(self) -> int:
        """Highest byte the view touches (exclusive), for bound checks."""
        return self.kv_base + self.seq_len * self.token_stride

    # -- validation ---------------------------------------------------------
    def validate(self) -> None:
        if not 0 <= self.meta_id < 128:
            raise KvMetaError(f"meta_id={self.meta_id} outside 0..127")
        if not 0 <= self.layer_id < 128:
            raise KvMetaError(f"layer_id={self.layer_id} outside 0..127")
        if not 0 <= self.kv_base < (1 << 40):
            raise KvMetaError(f"kv_base={self.kv_base} does not fit in 40 bits")
        for name in ("token_stride", "head_stride", "seq_len"):
            v = int(getattr(self, name))
            if not 0 <= v < (1 << 32):
                raise KvMetaError(f"{name}={v} does not fit in 32 bits")
        if not 1 <= self.head_stride:
            raise KvMetaError("head_stride must be positive")
        if not 1 <= self.kv_heads <= 255:
            raise KvMetaError(f"kv_heads={self.kv_heads} outside 1..255")
        if not 1 <= self.q_per_kv <= 255:
            raise KvMetaError(f"q_per_kv={self.q_per_kv} outside 1..255")
        if self.kv_block > self.token_stride:
            raise KvMetaError(
                f"token_stride={self.token_stride} cannot hold K+V "
                f"({2 * self.kv_block} B for {self.kv_heads} heads)")
        if self.seq_len < 1:
            raise KvMetaError("seq_len must be >= 1")
        for name in ("k_scale", "v_scale"):
            v = float(getattr(self, name))
            if not v > 0.0 or not math.isfinite(v):
                raise KvMetaError(f"{name}={v} must be positive and finite")
            if to_bf16(v) != v:
                raise KvMetaError(
                    f"{name}={v!r} is not bf16 representable (use isa.to_bf16)")
        for name in ("k_zp", "v_zp"):
            if not -128 <= getattr(self, name) <= 127:
                raise KvMetaError(f"{name}={getattr(self, name)} outside -128..127")
        if not 0 <= self.seg_shift <= 31:
            raise KvMetaError(f"seg_shift={self.seg_shift} outside 0..31")
        if not self.int8:
            raise IsaError("OP34 without int8 K/V is a v0.1 image; leave the flag clear")

    def faults(self, mem_bytes: int = MEM_BYTES) -> Err:
        if self.span() > mem_bytes:
            return Err.DESC_OOB
        return Err.NONE

    # -- codec --------------------------------------------------------------
    @property
    def flag_bits(self) -> int:
        return (1 if self.int8 else 0) | (2 if self.v_dequant else 0) | (4 if self.dual_layer else 0)

    def words(self) -> tuple[int, ...]:
        words = [0] * PAYLOAD_WORDS
        words[0] = 0                                    # not the opcode: control byte has it
        words[1] = self.flag_bits
        words[2] = self.kv_base & 0xFFFF_FFFF
        words[3] = (self.kv_base >> 32) & 0xFF
        words[4] = self.token_stride
        words[5] = self.head_stride
        words[6] = self.kv_heads | self.q_per_kv << 8
        words[7] = self.seq_len
        words[8] = f32_to_bf16_bits(self.k_scale)
        words[9] = f32_to_bf16_bits(self.v_scale)
        words[10] = (self.k_zp & 0xFF) | (self.v_zp & 0xFF) << 8
        words[11] = self.meta_id | self.layer_id << 8
        words[12] = self.seg_shift
        words[13] = 0
        return tuple(words)

    @classmethod
    def from_words(cls, words: Sequence[int]) -> "KvMeta":
        if len(words) != PAYLOAD_WORDS:
            raise KvMetaError(f"OP34 needs {PAYLOAD_WORDS} words, got {len(words)}")
        if words[0] or words[13]:
            raise KvMetaError("OP34 payload w0/w13 are reserved and must be 0")
        if words[1] & ~0x7:
            raise KvMetaError(f"OP34 flags 0x{words[1]:x} sets reserved bits")
        if words[3] & ~0xFF:
            raise KvMetaError("OP34 kv_base high word is wider than 8 bits")

        def s8(v: int) -> int:
            v &= 0xFF
            return v - 256 if v & 0x80 else v

        meta = cls(
            meta_id=words[11] & 0x7F, layer_id=(words[11] >> 8) & 0x7F,
            kv_base=(words[2] | words[3] << 32),
            token_stride=words[4], head_stride=words[5],
            kv_heads=words[6] & 0xFF, q_per_kv=(words[6] >> 8) & 0xFF,
            seq_len=words[7],
            k_scale=bf16_bits_to_f32(words[8]), v_scale=bf16_bits_to_f32(words[9]),
            k_zp=s8(words[10]), v_zp=s8(words[10] >> 8),
            int8=bool(words[1] & 1), v_dequant=bool(words[1] & 2),
            dual_layer=bool(words[1] & 4), seg_shift=words[12],
        )
        meta.validate()
        return meta

    def to_packet(self, *, dep_mask: int = 0, comp_token: int = 0) -> Packet:
        return Packet.from_words(Op.KV_META, self.words(), dep_mask=dep_mask,
                                 comp_token=comp_token)

    @classmethod
    def from_packet(cls, packet: Packet) -> "KvMeta":
        if packet.opcode != Op.KV_META:
            raise KvMetaError(f"packet opcode {int(packet.opcode)} is not KV_META")
        return cls.from_words(packet.payload)

    def to_json(self) -> dict:
        return {
            "meta_id": self.meta_id, "layer_id": self.layer_id,
            "kv_base": f"0x{self.kv_base:05x}", "token_stride": self.token_stride,
            "head_stride": self.head_stride, "kv_heads": self.kv_heads,
            "q_per_kv": self.q_per_kv, "seq_len": self.seq_len,
            "k_scale": self.k_scale, "v_scale": self.v_scale,
            "k_zp": self.k_zp, "v_zp": self.v_zp, "seg_shift": self.seg_shift,
            "int8": self.int8, "v_dequant": self.v_dequant,
        }


@dataclass(frozen=True)
class TokenSlots:
    """OP35: batch slot table pointer (32 slots x 32 B)."""

    slot_count: int
    table_addr: int
    step_id: int
    slot_stride: int = SLOT_BYTES
    overwrite: bool = True
    clear_done: bool = False

    def validate(self) -> None:
        if not 1 <= self.slot_count <= 32:
            raise IsaError(f"slot_count={self.slot_count} outside 1..32")
        if not 0 <= self.table_addr < (1 << 32):
            raise IsaError(f"table_addr={self.table_addr} does not fit in 32 bits")
        if self.slot_stride != SLOT_BYTES:
            raise IsaError(f"slot_stride={self.slot_stride}, the spec fixes it at {SLOT_BYTES}")
        if not 0 <= self.step_id < (1 << 32):
            raise IsaError(f"step_id={self.step_id} does not fit in 32 bits")

    def faults(self, mem_bytes: int = MEM_BYTES) -> Err:
        if self.table_addr + self.slot_count * self.slot_stride > mem_bytes:
            return Err.DESC_OOB
        return Err.NONE

    @property
    def flag_bits(self) -> int:
        return (1 if self.overwrite else 0) | (2 if self.clear_done else 0)

    def words(self) -> tuple[int, ...]:
        words = [0] * PAYLOAD_WORDS
        words[1] = self.flag_bits
        words[2] = self.slot_count
        words[3] = self.table_addr
        words[4] = self.slot_stride
        words[5] = self.step_id
        return tuple(words)

    @classmethod
    def from_words(cls, words: Sequence[int]) -> "TokenSlots":
        if len(words) != PAYLOAD_WORDS:
            raise IsaError(f"OP35 needs {PAYLOAD_WORDS} words, got {len(words)}")
        if words[0] or any(words[6:]):
            raise IsaError("OP35 payload w0 and w6..w13 are reserved and must be 0")
        if words[1] & ~0x3:
            raise IsaError(f"OP35 flags 0x{words[1]:x} sets reserved bits")
        slots = cls(slot_count=words[2], table_addr=words[3], slot_stride=words[4],
                    step_id=words[5], overwrite=bool(words[1] & 1),
                    clear_done=bool(words[1] & 2))
        slots.validate()
        return slots

    def to_packet(self, *, comp_token: int = 0) -> Packet:
        return Packet.from_words(Op.TOKEN_SLOTS, self.words(), comp_token=comp_token)

    @classmethod
    def from_packet(cls, packet: Packet) -> "TokenSlots":
        if packet.opcode != Op.TOKEN_SLOTS:
            raise IsaError(f"packet opcode {int(packet.opcode)} is not TOKEN_SLOTS")
        return cls.from_words(packet.payload)

    def to_json(self) -> dict:
        return {"slot_count": self.slot_count, "table_addr": f"0x{self.table_addr:04x}",
                "slot_stride": self.slot_stride, "step_id": self.step_id,
                "overwrite": self.overwrite, "clear_done": self.clear_done}


@dataclass(frozen=True)
class SliceMap:
    """OP36: which slice of a partitioned macro this core executes."""

    slice_count: int
    slice_id: int
    work_base: int
    work_count: int
    rows_per_slice: int = 0
    weight_multicast: bool = False
    kv_partition: bool = False

    def validate(self) -> None:
        if not 1 <= self.slice_count <= 64:
            raise IsaError(f"slice_count={self.slice_count} outside 1..64")
        if not 0 <= self.slice_id < self.slice_count:
            raise IsaError(f"slice_id={self.slice_id} outside 0..{self.slice_count - 1}")
        for name in ("work_base", "work_count", "rows_per_slice"):
            v = int(getattr(self, name))
            if not 0 <= v < (1 << 32):
                raise IsaError(f"{name}={v} does not fit in 32 bits")

    def faults(self, mem_bytes: int = MEM_BYTES) -> Err:
        return Err.NONE

    @property
    def flag_bits(self) -> int:
        return (1 if self.weight_multicast else 0) | (2 if self.kv_partition else 0)

    def words(self) -> tuple[int, ...]:
        words = [0] * PAYLOAD_WORDS
        words[1] = self.flag_bits
        words[2] = self.slice_count
        words[3] = self.slice_id
        words[4] = self.work_base
        words[5] = self.work_count
        words[6] = self.rows_per_slice
        return tuple(words)

    @classmethod
    def from_words(cls, words: Sequence[int]) -> "SliceMap":
        if len(words) != PAYLOAD_WORDS:
            raise IsaError(f"OP36 needs {PAYLOAD_WORDS} words, got {len(words)}")
        if words[0] or any(words[7:]):
            raise IsaError("OP36 payload w0 and w7..w13 are reserved and must be 0")
        if words[1] & ~0x3:
            raise IsaError(f"OP36 flags 0x{words[1]:x} sets reserved bits")
        smap = cls(slice_count=words[2], slice_id=words[3], work_base=words[4],
                   work_count=words[5], rows_per_slice=words[6],
                   weight_multicast=bool(words[1] & 1), kv_partition=bool(words[1] & 2))
        smap.validate()
        return smap

    def to_packet(self, *, comp_token: int = 0) -> Packet:
        return Packet.from_words(Op.SLICE_MAP, self.words(), comp_token=comp_token)

    @classmethod
    def from_packet(cls, packet: Packet) -> "SliceMap":
        if packet.opcode != Op.SLICE_MAP:
            raise IsaError(f"packet opcode {int(packet.opcode)} is not SLICE_MAP")
        return cls.from_words(packet.payload)

    def to_json(self) -> dict:
        return {"slice_count": self.slice_count, "slice_id": self.slice_id,
                "work_base": self.work_base, "work_count": self.work_count,
                "rows_per_slice": self.rows_per_slice}


# ---------------------------------------------------------------------------
# Page header / capability negotiation (ARCH_v0.2.md 2.8)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MirrorHeader:
    """The per-page header words a mirror declares before execution starts."""

    isa_level: int = ISA_LEVEL_V01
    required_caps: int = 0
    page_id: int = 0
    records: int = 0

    def validate(self) -> None:
        if not 0 <= self.required_caps <= 0xFFFF_FFFF:
            raise IsaError(f"required_caps=0x{self.required_caps:x} does not fit in 32 bits")
        if self.isa_level not in (ISA_LEVEL_V01, ISA_LEVEL_V02, ISA_LEVEL_V03):
            raise IsaError(f"isa_level=0x{self.isa_level:04x} is not a released level")

    def check(self, caps2: int = CAPS2_MODEL, isa_level: int = ISA_LEVEL_V03) -> Err:
        """Rule 3 of ARCH_v0.2.md 2.8: all-or-nothing page admission.

        A v0.1 image (``required_caps=0``, ``isa_level`` 1) is admitted on any
        device.  A v0.2 image needs both the level and every capability bit.
        """
        if self.isa_level > isa_level:
            return Err.UNSUPPORTED_CAP
        if self.required_caps & ~caps2:
            return Err.UNSUPPORTED_CAP
        return Err.NONE

    def to_json(self) -> dict:
        return {"isa_level": f"0x{self.isa_level:04x}",
                "required_caps": f"0x{self.required_caps:08x}",
                "page_id": self.page_id, "records": self.records}


def caps2_names(mask: int) -> list[str]:
    table = {
        CAPS2_M1_256: "M1_256", CAPS2_M2_128: "M2_128",
        CAPS2_GQA_KV_MAP: "GQA_KV_MAP", CAPS2_KV_INT8: "KV_INT8",
        CAPS2_BATCH32: "BATCH32", CAPS2_MULTI_SLICE: "MULTI_SLICE",
        CAPS2_PER_ENGINE_INFLIGHT: "PER_ENGINE_INFLIGHT",
        CAPS2_MACRO_SPAN_8K: "MACRO_SPAN_8K", CAPS2_KV_SEG_128M: "KV_SEG_128M",
        CAPS2_KV_V_DEQUANT: "KV_V_DEQUANT", CAPS2_M8_32: "M8_32",
        CAPS2_VPU_MICRO: "VPU_MICRO", CAPS2_ROPE: "ROPE",
        CAPS2_HOST_STEP_FREE: "HOST_STEP_FREE",
    }
    return [name for bit, name in table.items() if mask & bit]


def attn_v2_flags(kv_meta_id: int, kv_int8: bool = True) -> int:
    """The extended flags word (payload w0) of a v0.2 ATTN packet."""
    if not 0 <= kv_meta_id < 128:
        raise IsaError(f"kv_meta_id={kv_meta_id} outside 0..127")
    v = 0
    v = FLAG2_KV_META_ID.put(v, kv_meta_id)
    v = FLAG2_KV_INT8.put(v, 1 if kv_int8 else 0)
    return v


def attn_v2_qkv_heads(packet: Packet) -> tuple[int, int]:
    """(q_head, kv_head) of a v0.2 ATTN packet (payload w1 = q | kv<<8)."""
    word = (packet.imm1 >> 32) & 0xFFFF_FFFF
    if word & ~0xFFFF:
        raise IsaError(f"ATTN v0.2 q/kv head word 0x{word:08x} sets reserved bits")
    return word & 0xFF, (word >> 8) & 0xFF


def validate_attn_v2(packet: Packet) -> int:
    """Check the v0.2 payload of an ATTN packet; returns the referenced meta id.

    Raises :class:`IsaError` for a malformed payload and for any flag this slice
    cannot honour (M-tile selection, batch slots, multi-slice), so the caller can
    turn it into ``E_KV_META`` / ``E_UNSUPPORTED_CAP``.
    """
    if packet.opcode != Op.ATTN:
        raise IsaError(f"packet opcode {int(packet.opcode)} is not ATTN")
    if packet.ext and any(packet.ext):
        raise IsaError("v0.2 ATTN payload w2..w13 is reserved and must be 0")
    flags = packet.ext_flags
    if flags & FLAG2_RESERVED_MASK:
        raise IsaError(f"ATTN v0.2 flags 0x{flags:08x} set bit(s) outside 26:14")
    for field in (FLAG2_M_TILE_SEL, FLAG2_BATCH_SLOTS, FLAG2_MULTI_SLICE):
        if field.get(flags):
            raise IsaError(f"ATTN v0.2 {field.name}={field.get(flags)} is not modelled")
    if not FLAG2_KV_INT8.get(flags):
        raise IsaError("ATTN v0.2 must reference an int8 KV view (KV_INT8=0)")
    meta_id = FLAG2_KV_META_ID.get(flags)
    if meta_id == 0:
        raise IsaError("ATTN v0.2 kv_meta_id=0 means 'no view'; address K/V directly")
    return meta_id


# ---------------------------------------------------------------------------
# Front-end level validation (the order isa_v01_frontend.sv checks in)
# ---------------------------------------------------------------------------
def check_packet(packet: Packet, descriptors: Sequence[int], mem_bytes: int = MEM_BYTES,
                 mode: int = ISA_LEVEL_V01) -> Err:
    """Return the first fault the RTL front-end would raise for `packet`.

    `descriptors` is the raw 16-entry descriptor table (ints).  The check order
    matches the RTL: opcode -> NOP early-out -> desc index -> token -> valid ->
    dtype -> kind -> (dims | stage) -> bounds.

    ``mode`` selects the accepted opcode set.  A v0.1 core (the default) rejects
    OP34-36 with ``E_OPCODE`` -- the documented behaviour of old hardware facing a
    v0.2 image (ARCH_v0.2.md 2.8 rule 4); OP3 is rejected below v0.3 for the same
    reason.  In ``ISA_LEVEL_V02`` mode the three control opcodes are decoded and
    validated instead, and 37..63 stay reserved.
    """
    allowed = (Op.NOP, Op.GEMM, Op.ATTN)
    if mode >= ISA_LEVEL_V02:
        allowed = allowed + V2_OPS
    if mode >= ISA_LEVEL_V03:
        allowed = allowed + V3_OPS
    if int(packet.opcode) not in allowed:
        return Err.OPCODE
    if packet.opcode == Op.NOP:
        return Err.NONE
    if packet.opcode in V2_OPS:
        try:
            record = {Op.KV_META: KvMeta, Op.TOKEN_SLOTS: TokenSlots,
                      Op.SLICE_MAP: SliceMap}[Op(packet.opcode)].from_packet(packet)
        except IsaError:
            return Err.DIMS
        return record.faults(mem_bytes)
    if packet.desc_idx >= DESC_DEPTH:
        return Err.DESC_INDEX
    if packet.comp_token >= TOKENS:
        return Err.TOKEN
    raw = descriptors[packet.desc_idx]
    if not DESC_VALID.get(raw):
        return Err.DESC_INVALID
    if DESC_DTYPE.get(raw) != DTYPE_INT8_INT32:
        return Err.DTYPE
    if DESC_KIND.get(raw) != int(packet.kind):
        return Err.DESC_KIND
    if packet.opcode == Op.VPU:
        try:
            record = VpuRecord.from_packet(packet, raw)
        except IsaError:
            return Err.DIMS
        return record.faults(mem_bytes)
    desc = decode_descriptor(raw)
    if mode >= ISA_LEVEL_V02 and packet.opcode == Op.ATTN and packet.imm1:
        try:
            validate_attn_v2(packet)
            attn_v2_qkv_heads(packet)
        except IsaError:
            return Err.KV_META
    return desc.faults(mem_bytes)


# ---------------------------------------------------------------------------
# Capability gaps of the v0.1 slice (nothing below adds an opcode)
# ---------------------------------------------------------------------------
GAPS: tuple[dict[str, str], ...] = (
    {
        "id": "no-vector-op",
        "spec": "opcodes = NOP | GEMM | ATTN only",
        "impact": "residual adds, requantisation, LayerNorm, the int32->int8 byte pack and "
                  "argmax have no instruction",
        "workaround": "compiler emits explicit host steps (memory pre/post-processing) that are "
                      "recorded in the program manifest; residual adds are folded into the GEMM "
                      "accumulator by pre-seeding C (ACCUM reads C first)",
    },
    {
        "id": "fixed-attention-temperature",
        "spec": "attention.exp_shift = 10, lut_formula = 2^16 * exp(-u/8), no scale field",
        "impact": "the hardware softmax runs at a fixed temperature of 8192 raw score units; "
                  "there is no way to pass 1/sqrt(D)",
        "workaround": "compiler derives the Q/K/V int8 scales so that s_q * s_k = sqrt(D) / 8192, "
                      "which makes the macro agree with standard softmax within quantisation error",
    },
    {
        "id": "no-vector-add-or-dma",
        "spec": "packet has no source/destination list, descriptors only describe one macro",
        "impact": "no on-device copy, so buffers cannot be laid out by the packet stream",
        "workaround": "the compiler's memory planner fixes every buffer address at compile time and "
                      "the whole 64 KiB image (weights + activations) is part of the package",
    },
    {
        "id": "single-tile-gemm",
        "spec": "limits.gemm = M,N,K in 1..8, exactly one tile per descriptor",
        "impact": "K = 64 needs an 8-packet ACCUM chain, K = 128 needs 16 (two segments)",
        "workaround": "compiler tiles K and chips ACCUM over the chain with token dependencies",
    },
    {
        "id": "queue-and-table-depth",
        "spec": "PKT_DEPTH = 8, DESC_DEPTH = 16, 16 one-shot tokens",
        "impact": "a full decoder step (644 packets) cannot be pushed into one RTL run",
        "workaround": "compiler splits the program into self-contained segments of <= 8 packets / "
                      "<= 16 descriptors / <= 16 tokens; each segment is a valid RTL case",
    },
    {
        "id": "no-causal-mask",
        "spec": "attention has no mask field",
        "impact": "prefill / S x S attention cannot be expressed",
        "workaround": "decode only: the KV cache is truncated to S = sequence position + 1, so every "
                      "key is visible and no mask is needed",
    },
    {
        "id": "c-alignment-unchecked",
        "spec": "limits.addressing: C/O word accesses assume 4-byte alignment",
        "impact": "a misaligned descriptor is silently rounded down by the word port",
        "workaround": "isa.GemmDescriptor/AttnDescriptor.validate() reject misaligned addresses at "
                      "compile time (isa.GAPS + tests enforce it)",
    },
)


# ---------------------------------------------------------------------------
# Capability gaps of the v0.2 slice
# ---------------------------------------------------------------------------
GAPS_V02: tuple[dict[str, str], ...] = (
    {
        "id": "no-m1-m2-datapath",
        "spec": "ARCH_v0.2.md 2.1 morph_mode=3 + m_tile_sel adds 1x256 / 2x128 / 8x32",
        "impact": "this model has one 8x8x8 GEMM macro and no PE morphing, so it cannot "
                  "execute an M=2 datapath image",
        "workaround": "CAPS2_MODEL leaves M1_256/M2_128/M8_32 clear; an image that requires "
                      "them is rejected with E_UNSUPPORTED_CAP instead of being mis-executed",
    },
    {
        "id": "kv-scale-bf16",
        "spec": "ARCH_v0.2.md 2.2: k_scale/v_scale are bf16 words",
        "impact": "an 8-bit mantissa rounds a scale by up to 2^-9 (0.2% relative), which "
                  "would detune the macro's fixed softmax temperature",
        "workaround": "the compiler encodes k_scale first and derives s_q = sqrt(D)/(8192*k_scale) "
                      "from the *decoded* bf16 value, so the temperature product stays exact; "
                      "the Q grid absorbs the rounding",
    },
    {
        "id": "kv-k-zp-cancels",
        "spec": "OP34 w10 carries k_zp; softmax has no bias input",
        "impact": "k_zp shifts every score by the same constant, so it has no effect on the "
                  "attention weights; only V's zero point reaches the output",
        "workaround": "the model still applies it (scores -= k_zp*sum(q)) and a unit test "
                      "asserts the weights are bit-identical with and without it",
    },
    {
        "id": "no-bf16-av-datapath",
        "spec": "ARCH_v0.2.md 2.4: VPU dequantises V to bf16 before the AV product",
        "impact": "the AV stage here is the integer macro (int32 accumulator); V's scale/zp "
                  "are applied immediately after it, not on a bf16 datapath",
        "workaround": "V's dequantisation is a compiler-declared host step; zp is applied at the "
                      "V read so the macro output is already in V's int8 units",
    },
    {
        "id": "batch32-capacity",
        "spec": "ARCH_v0.2.md 2.5: OP35 supports 32 slots, E_KV_CAPACITY on 4 GiB",
        "impact": "the 64 KiB reference store cannot hold the KV cache of 32 sequences",
        "workaround": "the model implements the slot table and validates slot_count<=32 and the "
                      "table extent; the decode step itself runs b1 with slot_count=1",
    },
    {
        "id": "macro-span-verifier",
        "spec": "ARCH_v0.2.md 2.6: decode macro span >= 8192 tiles is a hard v0.2 gate",
        "impact": "this slice has no macro-loop opcode (OP33); one packet is one 8x8x8 tile",
        "workaround": "the span rule is not enforced and CAPS2_MACRO_SPAN_8K stays clear; the "
                      "packet-count implication is reported in statistics instead",
    },
)


# ---------------------------------------------------------------------------
# Spec parity
# ---------------------------------------------------------------------------
def load_spec(path: Path | str | None = None) -> dict:
    return json.loads(Path(path or (Path(__file__).with_name("spec") / "isa_v01.json")).read_text())


def verify_against_spec(spec: dict | None = None) -> list[str]:
    """Return a list of mismatches between this module and the JSON contract."""
    spec = spec if spec is not None else load_spec()
    bad: list[str] = []

    def expect(what: str, got, want) -> None:
        if got != want:
            bad.append(f"{what}: module={got!r} spec={want!r}")

    geo = spec["geometry"]
    expect("addr_w", ADDR_W, geo["addr_w"]["value"])
    expect("mem_bytes", MEM_BYTES, geo["mem_bytes"]["value"])
    expect("data_w", DATA_W, geo["data_w"]["value"])
    expect("packet_bytes", PKT_BYTES, geo["packet_bytes"]["value"])
    expect("packet_bits", PKT_BITS, geo["packet_bits"]["value"])
    expect("descriptor_bits", DESC_BITS, geo["descriptor_bits"]["value"])
    expect("token_bits", TOK_W, geo["token_bits"]["value"])
    expect("descriptor_depth", DESC_DEPTH, geo["descriptor_depth"]["value"])
    expect("descriptor_index_bits", DESC_IDX_W, geo["descriptor_index_bits"]["value"])
    expect("packet_queue_depth", PKT_DEPTH, geo["packet_queue_depth"]["value"])
    expect("gemm_tile_m", TILE_M, geo["gemm_tile_m"]["value"])
    expect("gemm_tile_n", TILE_N, geo["gemm_tile_n"]["value"])
    expect("gemm_tile_k", TILE_K, geo["gemm_tile_k"]["value"])
    expect("attn_d_max", ATTN_D_MAX, geo["attn_d_max"]["value"])
    expect("attn_s_max", ATTN_S_MAX, geo["attn_s_max"]["value"])

    for op in spec["opcodes"]:
        expect(f"opcode {op['name']}", int(getattr(Op, op["name"])), op["value"])
    for kind in spec["descriptor"]["kinds"]:
        expect(f"kind {kind['name']}", int(getattr(DescKind, kind["name"])), kind["value"])
    for err in spec["error_codes"]:
        expect(f"error {err['name']}", int(getattr(Err, err["name"])), err["value"])
    # 16 one-shot completion tokens; the spec states it as a limit, not a constant
    expect("tokens", TOKENS, 1 << DESC_IDX_W)

    # packet fields
    want_pkt = [(f["name"], f["lsb"], f["width"]) for f in spec["packet"]["fields"]]
    got_pkt = [(f.name, f.lsb, f.width) for f in PACKET_FIELDS]
    expect("packet.fields", got_pkt, want_pkt)
    expect("packet.bytes", PKT_BYTES, spec["packet"]["bytes"])
    _check_tiling(PACKET_FIELDS, PKT_BITS)

    # descriptors
    want_common = [(f["name"], f["lsb"], f["width"]) for f in spec["descriptor"]["common_fields"]]
    got_common = [(f.name, f.lsb, f.width) for f in DESC_COMMON_FIELDS]
    expect("descriptor.common_fields", got_common, want_common)
    want_gemm = [(f["name"], f["lsb"], f["width"]) for f in spec["descriptor"]["gemm_fields"]]
    got_gemm = [(f.name, f.lsb, f.width) for f in GEMM_FIELDS]
    expect("descriptor.gemm_fields", got_gemm, want_gemm)
    want_attn = [(f["name"], f["lsb"], f["width"]) for f in spec["descriptor"]["attn_fields"]]
    got_attn = [(f.name, f.lsb, f.width) for f in ATTN_FIELDS]
    expect("descriptor.attn_fields", got_attn, want_attn)
    _check_tiling(GEMM_FIELDS + DESC_COMMON_FIELDS, DESC_BITS)
    _check_tiling(ATTN_FIELDS + DESC_COMMON_FIELDS, DESC_BITS)
    expect("attn reserved width", DESC_ATTN_RESERVED.width, 8)

    # attention numerics
    attn = spec["attention"]
    expect("exp_shift", EXP_SHIFT, attn["exp_shift"]["value"])
    expect("lut_depth", LUT_DEPTH, attn["lut_depth"]["value"])
    expect("lut_fraction_bits", LUT_FRAC, attn["lut_fraction_bits"]["value"])
    expect("stage_fused", STAGE_FUSED, attn["stage"]["value"])
    expect("LUT", list(EXP_LUT), list(attn["lut"]))
    return bad


def self_check() -> None:
    """Raise on any internal inconsistency (used by the CLI `check` command)."""
    problems = verify_against_spec()
    if problems:
        raise IsaError("spec mismatch:\n  " + "\n  ".join(problems))
    # round-trip a packet and both descriptor layouts
    pkt = Packet(Op.GEMM, FLAG_ACCUM, 3, 0x8001, 9, 7, 0xDEADBEEF)
    if Packet.from_bytes(pkt.to_bytes()) != pkt:
        raise IsaError("packet round-trip failed")
    gemm = GemmDescriptor(1, 2, 4, 8, 8, 8, 8, 64, 256)
    if decode_descriptor(gemm.encode()) != gemm:
        raise IsaError("gemm descriptor round-trip failed")
    attn = AttnDescriptor(0x1000, 0x1100, 0x1200, 0x2000, 16, 8, 64, 64)
    if decode_descriptor(attn.encode()) != attn:
        raise IsaError("attn descriptor round-trip failed")
    # v0.2: control records, extended flags and the page-level negotiation
    meta = KvMeta(meta_id=1, kv_base=0x2000, token_stride=64, head_stride=16,
                  kv_heads=2, q_per_kv=2, seq_len=8,
                  k_scale=to_bf16(0.0221), v_scale=to_bf16(0.02))
    if KvMeta.from_packet(meta.to_packet()) != meta:
        raise IsaError("KV_META round-trip failed")
    slots = TokenSlots(slot_count=1, table_addr=0x100, step_id=3)
    if TokenSlots.from_packet(slots.to_packet()) != slots:
        raise IsaError("TOKEN_SLOTS round-trip failed")
    smap = SliceMap(slice_count=2, slice_id=1, work_base=8, work_count=8)
    if SliceMap.from_packet(smap.to_packet()) != smap:
        raise IsaError("SLICE_MAP round-trip failed")
    v2 = Packet.from_words(Op.ATTN, [attn_v2_flags(1), 3 | 1 << 8] + [0] * 12)
    if Packet.from_bytes(v2.to_bytes()) != v2:
        raise IsaError("v0.2 ATTN packet round-trip failed")
    if attn_v2_qkv_heads(v2) != (3, 1) or v2.flag2(FLAG2_KV_META_ID) != 1:
        raise IsaError("v0.2 ATTN head mapping failed")
    if MirrorHeader().check() != Err.NONE:
        raise IsaError("a v0.1 page must be admitted by a v0.2 device")
    wanted = MirrorHeader(isa_level=ISA_LEVEL_V02, required_caps=CAPS2_M2_128)
    if wanted.check() != Err.UNSUPPORTED_CAP:
        raise IsaError("a page needing an absent capability must be rejected")


if __name__ == "__main__":
    self_check()
    print("isa_v01 codec self-check: OK")


# ===========================================================================
# v0.3: host-step closure -- OP3 VPU micro-ops
#
# The v0.1/v0.2 programs still ran LayerNorm, residual add, requantisation, KV
# append, embedding lookup and argmax on the host.  v0.3 gives them one opcode:
# OP3 with the micro-op in ``imm0`` and the operand block in the packet payload.
# The 128-bit descriptor keeps the *GEMM* bit layout (kind = 0) but is read as a
# generic vector descriptor -- src/aux/dst, element count, row count.
#
# **RTL status: not implemented.**  isa_v01_rtl is a v0.1 macro set and treats
# OP3 as E_OPCODE; everything below is spec + compiler + reference executor only.
# ===========================================================================
class VpuMicro(IntEnum):
    LNORM = 1        # LayerNorm / RMSNorm   int8 -> int8
    ROPE = 2         # rotary position, Q15 table, in place
    REQUANT = 3      # int32 (+ReLU) [+ int8 residual] -> int8
    ADD = 4          # int8 + int8 -> int8 (residual on a dense tensor)
    ARGMAX = 5       # int32 (scaled) -> u32 index
    COPY = 6         # int8 block copy
    GATHER = 7       # int8 row gather indexed by a u32 in memory


VPU_MICRO_NAMES = {int(v): v.name for v in VpuMicro}

# micro-op parameter bits of payload w5 ("misc")
MISC_LNORM_RMS = 1 << 0        # skip the mean term  -> RMSNorm
MISC_LNORM_NO_BETA = 1 << 1
MISC_REQUANT_RELU = 1 << 16
MISC_REQUANT_PER_CHANNEL_DST = 1 << 17
MISC_ROPE_PAIRS_SHIFT = 16     # bits 31:16 = pairs per table row
MISC_ADDR_MASK = 0xFFFF
MISC_IDX_ADDR_SHIFT = 16       # GATHER: bits 31:16 = index word address


@dataclass(frozen=True)
class VpuDescriptor:
    """The 128-bit descriptor of an OP3 packet (GEMM field positions)."""

    src: int = 0
    aux: int = 0
    dst: int = 0
    count: int = 0
    rows: int = 1
    elem: int = 1           # bytes per element of src/dst (1 = int8, 4 = int32)
    stride_src: int = 0
    stride_aux: int = 0
    stride_dst: int = 0
    dtype: int = DTYPE_INT8_INT32
    valid: bool = True
    stage: int = STAGE_FUSED

    kind = DescKind.GEMM

    def validate(self) -> None:
        for name in ("src", "aux", "dst"):
            if not 0 <= getattr(self, name) < (1 << 16):
                raise IsaError(f"{name}=0x{getattr(self, name):x} does not fit in 16 bits")
        if not 0 <= self.count < (1 << 8):
            raise IsaError(f"count={self.count} does not fit in 8 bits")
        if not 1 <= self.rows < (1 << 8):
            raise IsaError(f"rows={self.rows} outside 1..255")
        if self.elem not in (1, 4):
            raise IsaError(f"elem={self.elem} must be 1 (int8) or 4 (int32)")

    def extents(self) -> tuple[int, int, int]:
        ext_src = (self.rows - 1) * self.stride_src + self.count * self.elem
        ext_aux = (self.rows - 1) * self.stride_aux + self.count * self.elem
        ext_dst = (self.rows - 1) * self.stride_dst + self.count * self.elem
        return ext_src, ext_aux, ext_dst

    def faults(self, mem_bytes: int = MEM_BYTES) -> Err:
        self.validate()
        ext_src, ext_aux, ext_dst = self.extents()
        if (self.src + ext_src > mem_bytes or self.aux + ext_aux > mem_bytes
                or self.dst + ext_dst > mem_bytes):
            return Err.DESC_OOB
        return Err.NONE

    # -- codec --------------------------------------------------------------
    def encode(self) -> int:
        v = 0
        v = DESC_BASE_A.put(v, self.src)
        v = DESC_BASE_B.put(v, self.aux)
        v = DESC_BASE_C.put(v, self.dst)
        v = DESC_M.put(v, self.rows)
        v = DESC_N.put(v, self.count)
        v = DESC_K.put(v, self.elem)
        v = DESC_STRIDE_A.put(v, self.stride_src)
        v = DESC_STRIDE_B.put(v, self.stride_aux)
        v = DESC_STRIDE_C.put(v, self.stride_dst)
        v = DESC_DTYPE.put(v, self.dtype)
        v = DESC_VALID.put(v, 1 if self.valid else 0)
        v = DESC_KIND.put(v, int(DescKind.GEMM))
        v = DESC_STAGE.put(v, self.stage)
        return v

    @classmethod
    def from_raw(cls, raw: int) -> "VpuDescriptor":
        desc = cls(
            src=DESC_BASE_A.get(raw), aux=DESC_BASE_B.get(raw), dst=DESC_BASE_C.get(raw),
            rows=DESC_M.get(raw), count=DESC_N.get(raw), elem=DESC_K.get(raw),
            stride_src=DESC_STRIDE_A.get(raw), stride_aux=DESC_STRIDE_B.get(raw),
            stride_dst=DESC_STRIDE_C.get(raw),
            dtype=DESC_DTYPE.get(raw), valid=bool(DESC_VALID.get(raw)),
            stage=DESC_STAGE.get(raw),
        )
        desc.validate()
        return desc


@dataclass(frozen=True)
class VpuRecord:
    """One OP3 micro-op: descriptor operands + the payload parameter block.

    Payload words (v0.3 block, ``w0`` stays the extended-flags word):
    ``w1`` f32 src scale, ``w2`` f32 aux (gamma) scale, ``w3`` f32 dst scale,
    ``w4`` f32 eps, ``w5`` u32 misc (micro-op flags / addresses), ``w6`` f32
    beta scale (0 = no bias lane).
    """

    micro: int
    desc: VpuDescriptor
    s_src: float = 1.0
    s_aux: float = 1.0
    s_beta: float = 0.0
    s_dst: float = 1.0
    eps: float = 0.0
    misc: int = 0

    def __post_init__(self) -> None:
        if int(self.micro) not in VPU_MICRO_NAMES:
            raise IsaError(f"unknown VPU micro-op {int(self.micro)}")
        # the payload is f32, so the record must *be* what the mirror will read
        for name in ("s_src", "s_aux", "s_beta", "s_dst", "eps"):
            object.__setattr__(self, name, bits_to_f32(f32_to_bits(getattr(self, name))))

    # -- derived ------------------------------------------------------------
    @property
    def name(self) -> str:
        return VPU_MICRO_NAMES[int(self.micro)]

    @property
    def count(self) -> int:
        return self.desc.count

    def faults(self, mem_bytes: int = MEM_BYTES) -> Err:
        code = self.desc.faults(mem_bytes)
        if code != Err.NONE:
            return code
        # extra regions per micro-op (gamma/beta, scale tables, index word)
        extra: list[tuple[int, int]] = []
        micro = VpuMicro(int(self.micro))
        if micro is VpuMicro.LNORM:
            extra.append((self.desc.aux, self.count))              # gamma
            if not self.misc & MISC_LNORM_NO_BETA:
                extra.append((self.desc.aux + self.count, self.count))   # beta
                if not self.s_beta > 0.0:
                    raise IsaError("LNORM with a beta lane needs a positive s_beta")
        elif micro is VpuMicro.REQUANT:
            extra.append((self.desc.aux, 4 * self.count))          # per-channel scales
            if not self.misc & MISC_REQUANT_PER_CHANNEL_DST:
                extra.append((self.desc.aux + 4 * self.count, 4 * self.count))
            addend = self.misc & MISC_ADDR_MASK
            if addend:
                extra.append((addend, self.count))
        elif micro is VpuMicro.GATHER:
            extra.append(((self.misc >> MISC_IDX_ADDR_SHIFT) & 0xFFFF, 4))
        for addr, nbytes in extra:
            if addr + nbytes > mem_bytes:
                return Err.DESC_OOB
        return Err.NONE

    # -- codec --------------------------------------------------------------
    def words(self) -> tuple[int, ...]:
        words = [0] * PAYLOAD_WORDS
        words[1] = f32_to_bits(self.s_src)
        words[2] = f32_to_bits(self.s_aux)
        words[3] = f32_to_bits(self.s_dst)
        words[4] = f32_to_bits(self.eps)
        words[5] = self.misc & 0xFFFF_FFFF
        words[6] = f32_to_bits(self.s_beta)
        return tuple(words)

    def to_packet(self, *, desc_idx: int = 0, dep_mask: int = 0,
                  comp_token: int = 0) -> Packet:
        return Packet.from_words(Op.VPU, self.words(), desc_idx=desc_idx,
                                 dep_mask=dep_mask, comp_token=comp_token,
                                 imm0=int(self.micro))

    @classmethod
    def from_packet(cls, packet: Packet, raw_desc: int) -> "VpuRecord":
        if packet.opcode != Op.VPU:
            raise IsaError(f"packet opcode {int(packet.opcode)} is not VPU")
        if not 0 <= int(packet.imm0) < 256:
            raise IsaError(f"micro-op {packet.imm0} does not fit in 8 bits")
        payload = packet.payload
        if payload[0] or any(payload[7:]):
            raise IsaError("OP3 payload w0 and w7..w13 are reserved and must be 0")
        return cls(
            micro=int(packet.imm0), desc=VpuDescriptor.from_raw(raw_desc),
            s_src=bits_to_f32(payload[1]), s_aux=bits_to_f32(payload[2]),
            s_dst=bits_to_f32(payload[3]), eps=bits_to_f32(payload[4]),
            misc=payload[5], s_beta=bits_to_f32(payload[6]),
        )

    def to_json(self) -> dict:
        return {
            "micro": self.name, "src": f"0x{self.desc.src:04x}",
            "aux": f"0x{self.desc.aux:04x}", "dst": f"0x{self.desc.dst:04x}",
            "count": self.count, "elem": self.desc.elem,
            "s_src": self.s_src, "s_aux": self.s_aux, "s_beta": self.s_beta,
            "s_dst": self.s_dst,
            "eps": self.eps, "misc": f"0x{self.misc:08x}",
        }


def f32_to_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFF_FFFF))[0]


# ---------------------------------------------------------------------------
# Capability gaps of the v0.3 slice
# ---------------------------------------------------------------------------
GAPS_V03: tuple[dict[str, str], ...] = (
    {
        "id": "vpu-not-in-rtl",
        "spec": "v0.3 OP3 VPU (7 micro-ops)",
        "impact": "isa_v01_rtl has no vector/normalisation datapath; OP3 faults with "
                  "E_OPCODE on the shipped bitstream",
        "workaround": "spec + compiler + reference executor only; images declare "
                      "required_caps=0x... and a v0.2/v0.1 device rejects the whole page "
                      "with E_UNSUPPORTED_CAP, so nothing half-runs",
    },
    {
        "id": "vpu-f32-params",
        "spec": "OP3 payload carries f32 scales/eps; per-channel tables are f32 in memory",
        "impact": "an RTL implementation would need f32 propagation or a frozen fixed-point "
                  "recipe; the per-channel tables also cost 4 B/channel of store",
        "workaround": "the executor is the reference: the contract is 'bit-identical int8 at "
                      "the dst boundary', implementation precision is free as long as the "
                      "rounding model (half away from zero, then clip) is honoured",
    },
    {
        "id": "lnorm-needs-rsqrt",
        "spec": "V_LNORM computes mean/var exactly in int64 then 1/sqrt(var+eps) in float64",
        "impact": "rsqrt is not a cheap integer op; a real VPU needs a Q16 table or a "
                  "Newton step, which will differ in the last int8 LSB",
        "workaround": "documented as the one non-integer step; unit tests pin the int8 "
                      "output of the reference and report the LSB-level tolerance a future "
                      "RTL would need",
    },
    {
        "id": "rope-q15",
        "spec": "V_ROPE rotates pairs with a Q15 cos/sin table (round half away from zero)",
        "impact": "rotation is not exactly norm preserving in int8; angle resolution is 1/32767",
        "workaround": "table is precomputed per (position, pair) by the compiler; the model "
                      "measures the resulting error against the float golden",
    },
    {
        "id": "argmax-scope",
        "spec": "V_ARGMAX returns the first index of the maximum after dequantisation",
        "impact": "no top-k, no temperature, no sampling; ties resolve to the lowest index",
        "workaround": "documented; sampling stays outside the ISA (host/next layer)",
    },
    {
        "id": "no-scalar-math",
        "spec": "OP3 has no scalar arithmetic (no immediate add/mul on memory)",
        "impact": "position indices, token ids and loop counters must be compile-time "
                  "constants or read from a table",
        "workaround": "each decode step is its own page with position baked into the packet "
                      "payload; a real runtime would add a counter register file",
    },
)


def v03_self_check() -> None:
    """Round-trip the v0.3 records and the page-level capability rules."""
    rec = VpuRecord(
        micro=VpuMicro.LNORM,
        desc=VpuDescriptor(src=0x100, aux=0x200, dst=0x300, count=64, elem=1),
        s_src=0.02, s_aux=0.01, s_beta=0.001, s_dst=0.02, eps=1e-5,
    )
    raw = rec.desc.encode()
    if VpuRecord.from_packet(rec.to_packet(), raw) != rec:
        raise IsaError("VPU record round-trip failed")
    if Packet.from_bytes(rec.to_packet().to_bytes()).payload != rec.to_packet().payload:
        raise IsaError("VPU packet payload round-trip failed")
    if MirrorHeader(isa_level=ISA_LEVEL_V03,
                    required_caps=CAPS2_V03_IMAGE).check() != Err.NONE:
        raise IsaError("a v0.3 page must be admitted by a v0.3 device")
    if MirrorHeader(isa_level=ISA_LEVEL_V03,
                    required_caps=CAPS2_V03_IMAGE).check(
                        caps2=CAPS2_MODEL_V02) != Err.UNSUPPORTED_CAP:
        raise IsaError("a v0.2 device must reject a v0.3 page")
