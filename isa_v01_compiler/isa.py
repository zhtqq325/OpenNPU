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


class IsaError(ValueError):
    """A packet/descriptor that cannot be encoded or that the RTL would fault on."""


class Op(IntEnum):
    NOP = 0
    GEMM = 1
    ATTN = 2


class DescKind(IntEnum):
    GEMM = 0
    ATTN = 1


class Err(IntEnum):
    """Error codes of spec.error_codes, in the order the front-end checks them."""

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
    """One 64 B control packet (spec.packet)."""

    opcode: int = Op.NOP
    flags: int = 0
    desc_idx: int = 0
    dep_mask: int = 0
    comp_token: int = 0
    imm0: int = 0
    imm1: int = 0

    # -- helpers ------------------------------------------------------------
    @property
    def accum(self) -> bool:
        return bool(self.flags & FLAG_ACCUM)

    def dep_tokens(self) -> list[int]:
        return [t for t in range(TOKENS) if self.dep_mask >> t & 1]

    @property
    def kind(self) -> DescKind | None:
        if self.opcode == Op.GEMM:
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
        return v

    @classmethod
    def decode(cls, raw: int) -> "Packet":
        if not 0 <= raw < (1 << PKT_BITS):
            raise IsaError(f"packet 0x{raw:x} exceeds {PKT_BITS} bits")
        return cls(
            opcode=PKT_OPCODE.get(raw),
            flags=PKT_FLAGS.get(raw),
            desc_idx=PKT_DESC_IDX.get(raw),
            dep_mask=PKT_DEP_MASK.get(raw),
            comp_token=PKT_COMP_TOKEN.get(raw),
            imm0=PKT_IMM0.get(raw),
            imm1=PKT_IMM1.get(raw),
        )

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
# Front-end level validation (the order isa_v01_frontend.sv checks in)
# ---------------------------------------------------------------------------
def check_packet(packet: Packet, descriptors: Sequence[int], mem_bytes: int = MEM_BYTES) -> Err:
    """Return the first fault the RTL front-end would raise for `packet`.

    `descriptors` is the raw 16-entry descriptor table (ints).  The check order
    matches the RTL: opcode -> NOP early-out -> desc index -> token -> valid ->
    dtype -> kind -> (dims | stage) -> bounds.
    """
    if int(packet.opcode) not in (Op.NOP, Op.GEMM, Op.ATTN):
        return Err.OPCODE
    if packet.opcode == Op.NOP:
        return Err.NONE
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
    desc = decode_descriptor(raw)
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


if __name__ == "__main__":
    self_check()
    print("isa_v01 codec self-check: OK")
