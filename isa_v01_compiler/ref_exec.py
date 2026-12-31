"""Bit-exact Python reference executor for the ISA v0.1 slice.

The model is deliberately literal: it follows ``isa_v01_gemm.sv``,
``isa_v01_attn.sv`` and ``isa_v01_frontend.sv`` line by line, so that a packet
stream that runs here runs on the RTL, and a value computed here is the value the
RTL writes.

What is modelled
----------------
* the 64 KiB unified store (byte reads for A/B, word reads/writes for C/O);
* the 16-entry descriptor table, reloaded per segment;
* the 16-bit one-shot completion-token scoreboard and ``dep_mask`` gating;
* the front-end fault order (opcode, desc index, token, valid, dtype, kind,
  dims, stage, bounds) including the two RTL quirks: a NOP packet retires no
  token, and an ``ERR_TOKEN`` fault retires nothing either;
* the GEMM macro (int8 x int8 -> int32, ``2K+1`` cycles per output element,
  optional C read-back for ``ACCUM``);
* the fused decode-ATTN macro (int32 scores, Q16 fixed-point exponential LUT,
  round-half-away-from-zero normalisation).

What is *not* modelled
----------------------
Timing (the engines are behavioural: a segment is executed in issue order), and
anything the ISA cannot express (see ``isa.GAPS``).  ``estimate_cycles`` returns
the RTL cycle model from the slice README so that generated test vectors can size
their ``max_run`` budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from . import isa
from .isa import (
    ATTN_D_MAX,
    ATTN_S_MAX,
    DESC_DEPTH,
    EXP_LUT,
    EXP_SHIFT,
    LUT_DEPTH,
    MEM_BYTES,
    AttnDescriptor,
    Err,
    GemmDescriptor,
    IsaError,
    Op,
    Packet,
)

FE_IDLE = 0
FE_WAIT_DEP = 4
FE_HALT = 6


class RefExecError(RuntimeError):
    """Raised when a packet stream cannot be executed (fault or deadlock)."""


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
class Memory:
    """Byte-accurate model of the unified 64 KiB store."""

    __slots__ = ("data", "size")

    def __init__(self, size: int = MEM_BYTES, fill: int = 0) -> None:
        self.size = size
        self.data = bytearray([fill]) * size

    # -- bytes --------------------------------------------------------------
    def _check(self, addr: int, nbytes: int = 1) -> int:
        if addr < 0 or addr + nbytes > self.size:
            raise RefExecError(f"access at 0x{addr:04x}+{nbytes} outside the {self.size} B store")
        return addr

    def read_u8(self, addr: int) -> int:
        return self.data[self._check(addr)]

    def read_i8(self, addr: int) -> int:
        v = self.data[self._check(addr)]
        return v - 256 if v & 0x80 else v

    def read_u32(self, addr: int) -> int:
        a = self._check(addr, 4)
        return int.from_bytes(self.data[a:a + 4], "little")

    def read_i32(self, addr: int) -> int:
        v = self.read_u32(addr)
        return v - (1 << 32) if v & 0x8000_0000 else v

    def write_u8(self, addr: int, value: int) -> None:
        self.data[self._check(addr)] = value & 0xFF

    def write_u32(self, addr: int, value: int) -> None:
        a = self._check(addr, 4)
        self.data[a:a + 4] = (value & 0xFFFF_FFFF).to_bytes(4, "little")

    # -- blocks -------------------------------------------------------------
    def load_bytes(self, addr: int, payload: bytes) -> None:
        a = self._check(addr, len(payload))
        self.data[a:a + len(payload)] = payload

    def read_bytes(self, addr: int, count: int) -> bytes:
        a = self._check(addr, count)
        return bytes(self.data[a:a + count])

    def read_words(self, addr: int, count: int) -> list[int]:
        return [self.read_u32(addr + 4 * i) for i in range(count)]

    def read_i8_matrix(self, base: int, rows: int, cols: int, stride: int) -> list[list[int]]:
        return [[self.read_i8(base + r * stride + c) for c in range(cols)] for r in range(rows)]

    def snapshot(self) -> bytes:
        return bytes(self.data)

    def restore(self, snapshot: bytes) -> None:
        if len(snapshot) != self.size:
            raise RefExecError(f"snapshot is {len(snapshot)} B, store is {self.size} B")
        self.data[:] = snapshot


def words_of(raw: bytes) -> list[int]:
    """Little-endian 32-bit words, the layout used by mem.hex/expect.hex."""
    if len(raw) % 4:
        raise ValueError("byte block is not a whole number of words")
    return [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw), 4)]


# ---------------------------------------------------------------------------
# Macro models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Write:
    addr: int
    word: int
    token: int
    packet: int

    def as_tuple(self) -> tuple[int, int]:
        return self.addr, self.word


def gemm_tile(mem: Memory, desc: GemmDescriptor, accum: bool) -> list[tuple[int, int]]:
    """One GEMM macro: C = A*B (or C += A*B).  Returns the (addr, word) writes."""
    writes: list[tuple[int, int]] = []
    for i in range(desc.m):
        for j in range(desc.n):
            c_addr = desc.base_c + i * desc.stride_c + 4 * j
            acc = mem.read_i32(c_addr) if accum else 0
            for kk in range(desc.k):
                a = mem.read_i8(desc.base_a + i * desc.stride_a + kk)
                b = mem.read_i8(desc.base_b + kk * desc.stride_b + j)
                acc += a * b
            if not -2 ** 31 <= acc < 2 ** 31:
                raise RefExecError(f"int32 accumulator overflow in GEMM tile at 0x{c_addr:04x}")
            mem.write_u32(c_addr, acc)
            writes.append((c_addr, acc & 0xFFFF_FFFF))
    return writes


@dataclass
class AttnDetail:
    scores: list[int]
    weights: list[int]
    total: int
    outputs: list[int]


def attn_decode_detail(mem: Memory, desc: AttnDescriptor) -> AttnDetail:
    """Fused single-query decode attention, bit-exact vs isa_v01_attn.sv."""
    if desc.d > ATTN_D_MAX or desc.s > ATTN_S_MAX:
        raise RefExecError(f"ATTN d={desc.d} s={desc.s} above the macro limit")
    q = [mem.read_i8(desc.base_q + d) for d in range(desc.d)]
    k = mem.read_i8_matrix(desc.base_k, desc.s, desc.d, desc.stride_k)
    v = mem.read_i8_matrix(desc.base_v, desc.s, desc.d, desc.stride_v)

    scores = [sum(q[d] * k[s][d] for d in range(desc.d)) for s in range(desc.s)]
    top = max(scores)
    weights = [
        EXP_LUT[min(LUT_DEPTH - 1, (top - sc) >> EXP_SHIFT)]
        for sc in scores
    ]
    total = sum(weights)

    outputs = []
    for d in range(desc.d):
        acc = sum(weights[s] * v[s][d] for s in range(desc.s))
        magnitude = abs(acc)
        qv = (magnitude + total // 2) // total      # round half away from zero
        outputs.append(qv if acc >= 0 else -qv)
    return AttnDetail(scores=scores, weights=weights, total=total, outputs=outputs)


def attn_decode(mem: Memory, desc: AttnDescriptor) -> list[tuple[int, int]]:
    detail = attn_decode_detail(mem, desc)
    writes = []
    for d, value in enumerate(detail.outputs):
        addr = desc.base_o + 4 * d
        mem.write_u32(addr, value)
        writes.append((addr, value & 0xFFFF_FFFF))
    return writes


# ---------------------------------------------------------------------------
# Scoreboard / front-end level execution
# ---------------------------------------------------------------------------
@dataclass
class SegmentResult:
    error: int = 0
    error_code: int = int(Err.NONE)
    done_mask: int = 0
    blocked: bool = False
    halted: bool = False
    retired: list[int] = field(default_factory=list)
    writes: list[Write] = field(default_factory=list)
    executed: int = 0
    pending: int = 0
    cycles: int = 0

    @property
    def final_fe_state(self) -> int:
        if self.halted:
            return FE_HALT
        if self.blocked:
            return FE_WAIT_DEP
        return FE_IDLE

    @property
    def idle(self) -> bool:
        """Mirror of isa_v01_top.idle: a halted core is idle, a stalled one is not."""
        return self.halted or (not self.blocked and self.pending == 0)

    @property
    def ok(self) -> bool:
        return self.error == 0 and not self.blocked and self.pending == 0


AttnOverride = Callable[[Memory, AttnDescriptor], list[tuple[int, int]]]


def execute_segment(
    mem: Memory,
    descriptors: Sequence[int],
    packets: Sequence[Packet],
    *,
    mem_bytes: int = MEM_BYTES,
    attn_override: AttnOverride | None = None,
    trace: bool = True,
) -> SegmentResult:
    """Execute one self-contained segment (<= 8 packets, <= 16 descriptors).

    Execution is in-order, exactly like the front-end: the head packet is
    validated, its ``dep_mask`` is tested against the one-shot token bitmap, the
    macro runs to completion, then its ``comp_token`` is published.  If a head
    packet waits on a token that no earlier packet published, no later packet can
    satisfy it either (in-order issue, no re-arm), so the segment is reported as
    ``blocked`` -- the RTL equivalent of parking in ``FE_WAIT_DEP`` forever.

    ``attn_override`` replaces the attention macro's numeric model; it is used by
    the ablation runs that separate quantisation error from the fixed-point
    attention approximation.  It never changes the packet stream.
    """
    if len(descriptors) > DESC_DEPTH:
        raise IsaError(f"{len(descriptors)} descriptors, table depth is {DESC_DEPTH}")

    result = SegmentResult(pending=len(packets))
    done = 0
    for index, packet in enumerate(packets):
        code = isa.check_packet(packet, descriptors, mem_bytes)
        if code != Err.NONE:
            result.error = 1
            result.error_code = int(code)
            result.halted = True
            # the front-end retires the faulting packet's token so dependent
            # packets cannot hang -- except for ERR_TOKEN, which retires nothing
            if code != Err.TOKEN:
                done |= 1 << packet.comp_token
                result.retired.append(packet.comp_token)
            # the faulting packet is consumed; the rest stay in the queue and are
            # never executed (the front-end parks in FE_HALT until reset)
            result.pending = len(packets) - index - 1
            break

        if packet.opcode == Op.NOP:
            result.executed += 1
            result.pending = len(packets) - index - 1
            continue

        missing = packet.dep_mask & ~done
        if missing:
            result.blocked = True
            result.pending = len(packets) - index
            break

        desc = isa.decode_descriptor(descriptors[packet.desc_idx])
        if isinstance(desc, GemmDescriptor):
            writes = gemm_tile(mem, desc, packet.accum)
            result.cycles += estimate_gemm_cycles(desc, packet.accum)
        else:
            if attn_override is not None:
                writes = attn_override(mem, desc)
            else:
                writes = attn_decode(mem, desc)
            result.cycles += estimate_attn_cycles(desc.s, desc.d)

        done |= 1 << packet.comp_token
        result.retired.append(packet.comp_token)
        result.executed += 1
        result.pending = len(packets) - index - 1
        if trace:
            result.writes.extend(Write(a, w, packet.comp_token, index) for a, w in writes)

    result.done_mask = done
    return result


def execute_program(
    mem: Memory,
    segments: Iterable[tuple[Sequence[int], Sequence[Packet]]],
    *,
    attn_override: AttnOverride | None = None,
    stop_on_fault: bool = True,
) -> list[SegmentResult]:
    """Execute a whole program (a list of self-contained segments), in order."""
    results: list[SegmentResult] = []
    for descriptors, packets in segments:
        res = execute_segment(mem, descriptors, packets, attn_override=attn_override)
        results.append(res)
        if stop_on_fault and (res.halted or res.blocked):
            break
    return results


# ---------------------------------------------------------------------------
# Cycle model (README section 8) -- used only to size test-vector budgets
# ---------------------------------------------------------------------------
def estimate_gemm_cycles(desc: GemmDescriptor, accum: bool) -> int:
    return desc.m * desc.n * (2 * desc.k + 1 + (2 if accum else 0)) + 8


def estimate_attn_cycles(s: int, d: int) -> int:
    return s * (2 * d + 2) + d * (2 * s + 2) + 11


def estimate_packet_cycles(packet: Packet, desc: isa.Descriptor) -> int:
    if isinstance(desc, GemmDescriptor):
        return estimate_gemm_cycles(desc, packet.accum)
    return estimate_attn_cycles(desc.s, desc.d)


def format_writes(writes: Sequence[Write], limit: int = 8) -> str:
    head = ", ".join(f"0x{a:04x}={w:08x}" for a, w, _t, _p in writes[:limit])
    more = "" if len(writes) <= limit else f" ... (+{len(writes) - limit})"
    return head + more


# ---------------------------------------------------------------------------
# Loading the exported artifacts
# ---------------------------------------------------------------------------
def parse_packets(blob: bytes) -> list[Packet]:
    """Split a raw packet stream (64 B records, little-endian) into packets."""
    if len(blob) % isa.PKT_BYTES:
        raise RefExecError(f"packet stream is {len(blob)} B, not a multiple of {isa.PKT_BYTES}")
    return [Packet.from_bytes(blob[i:i + isa.PKT_BYTES])
            for i in range(0, len(blob), isa.PKT_BYTES)]


def parse_descriptor_table(blob: bytes) -> list[int]:
    """Split a descriptor table blob (16 B records, little-endian) into raw words."""
    if len(blob) % isa.DESC_BYTES:
        raise RefExecError(f"descriptor table is {len(blob)} B, not a multiple of {isa.DESC_BYTES}")
    words = [int.from_bytes(blob[i:i + isa.DESC_BYTES], "little")
             for i in range(0, len(blob), isa.DESC_BYTES)]
    if len(words) > DESC_DEPTH:
        raise RefExecError(f"{len(words)} descriptors, table depth is {DESC_DEPTH}")
    return words


@dataclass
class CaseRun:
    """Result of replaying one RTL test-vector directory."""

    mem: Memory
    result: SegmentResult
    regions: list[tuple[int, int]]
    meta: dict

    def region_words(self) -> list[int]:
        out: list[int] = []
        for base, words in self.regions:
            out.extend(self.mem.read_words(base, words))
        return out


def load_case(case_dir) -> tuple[Memory, list[int], list[Packet], list[tuple[int, int]], dict]:
    """Load a vector case directory (mem/desc/pkt/meta) exactly like the testbench."""
    from pathlib import Path

    case_dir = Path(case_dir)
    mem = Memory()
    words = [int(x, 16) for x in (case_dir / "mem.hex").read_text().split()]
    mem.load_bytes(0, b"".join(w.to_bytes(4, "little") for w in words))

    descriptors = [int(x, 16) for x in (case_dir / "desc.hex").read_text().split()]
    packets = [Packet.from_hex(x) for x in (case_dir / "pkt.hex").read_text().split()]

    meta: dict = {}
    regions: list[tuple[int, int]] = []
    for line in (case_dir / "meta.txt").read_text().splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition("=")
        if key == "region":
            base, count = value.split(":")
            regions.append((int(base, 16), int(count)))
        else:
            meta[key] = value
    count = int(meta.get("pkt_count", len(packets)))
    return mem, descriptors, packets[:count], regions, meta


def execute_case(case_dir, *, attn_override: AttnOverride | None = None) -> CaseRun:
    """Replay an exported test-vector directory and return the resulting memory."""
    mem, descriptors, packets, regions, meta = load_case(case_dir)
    result = execute_segment(mem, descriptors, packets, attn_override=attn_override)
    return CaseRun(mem=mem, result=result, regions=regions, meta=meta)


__all__ = [
    "AttnDetail", "CaseRun", "Memory", "RefExecError", "SegmentResult", "Write",
    "attn_decode", "attn_decode_detail", "estimate_attn_cycles",
    "estimate_gemm_cycles", "estimate_packet_cycles", "execute_case",
    "execute_program", "execute_segment", "format_writes", "load_case",
    "parse_descriptor_table", "parse_packets", "words_of",
]
