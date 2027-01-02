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
* the GEMM macro (int8 x int8 -> int32, one MAC per cycle in steady state,
  ``m*n*k + k + 2`` cycles per tile, +2 for the C read-back an ``ACCUM`` tile
  needs);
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

import math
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
# v0.2: KV view table, GQA addressing and int8 K/V dequantisation
# ---------------------------------------------------------------------------
@dataclass
class V2State:
    """Mirror state a v0.2 image mutates with OP34/35/36 (survives a reset)."""

    meta: dict[int, isa.KvMeta] = field(default_factory=dict)
    slots: dict[int, isa.TokenSlots] = field(default_factory=dict)
    slices: dict[int, isa.SliceMap] = field(default_factory=dict)

    def view(self, meta_id: int) -> isa.KvMeta:
        try:
            return self.meta[meta_id]
        except KeyError:
            raise RefExecError(f"kv_meta_id={meta_id} was never written by an OP34") from None

    def apply(self, packet: Packet) -> str:
        """Execute one control packet; returns a short trace label."""
        op = Op(packet.opcode)
        if op is Op.KV_META:
            record = isa.KvMeta.from_packet(packet)
            self.meta[record.meta_id] = record
            return f"kv_meta[{record.meta_id}]"
        if op is Op.TOKEN_SLOTS:
            record = isa.TokenSlots.from_packet(packet)
            self.slots[record.step_id] = record
            return f"token_slots[step {record.step_id}]"
        record = isa.SliceMap.from_packet(packet)
        self.slices[record.slice_id] = record
        return f"slice_map[{record.slice_id}]"


@dataclass
class AttnDetailV2(AttnDetail):
    """v0.1 detail plus the view/head indices the packet resolved to."""

    meta_id: int = 0
    q_head: int = 0
    kv_head: int = 0
    base_k: int = 0
    base_v: int = 0
    k_scale: float = 1.0
    v_scale: float = 1.0


def attn_decode_detail_v2(mem: Memory, desc: AttnDescriptor, view: isa.KvMeta,
                          q_head: int, kv_head: int) -> AttnDetailV2:
    """Fused decode attention behind an OP34 view: GQA map + int8 K/V.

    Addresses come from the *view*, not the descriptor: the descriptor's
    ``base_k``/``base_v``/``stride_k``/``stride_v`` are re-derived from
    ``kv_base + pos*token_stride + kv_head*head_stride`` and must agree, which is
    how a hardware address-generation bug would surface here.

    K's zero point shifts every score by ``k_zp * sum(q)``, a constant, so it
    cancels exactly in the softmax; V's zero point is applied at the V read, so
    the int32 output is already in V's (shifted) int8 units.
    """
    if desc.d > ATTN_D_MAX or desc.s > ATTN_S_MAX:
        raise RefExecError(f"ATTN d={desc.d} s={desc.s} above the macro limit")
    if desc.s > view.seq_len:
        raise RefExecError(f"ATTN s={desc.s} exceeds the view's seq_len={view.seq_len}")
    if not 0 <= q_head < view.kv_heads * view.q_per_kv:
        raise RefExecError(
            f"q_head={q_head} outside 0..{view.kv_heads * view.q_per_kv - 1}")
    if view.kv_head_for(q_head) != kv_head:
        raise RefExecError(
            f"q_head={q_head} maps to kv_head={view.kv_head_for(q_head)}, packet says {kv_head}")
    base_k, base_v = view.address(0, kv_head)
    if (desc.base_k, desc.base_v) != (base_k, base_v):
        raise RefExecError(
            f"descriptor K/V 0x{desc.base_k:04x}/0x{desc.base_v:04x} disagree with the "
            f"OP34 view 0x{base_k:04x}/0x{base_v:04x}")
    if desc.stride_k != view.token_stride or desc.stride_v != view.token_stride:
        raise RefExecError(
            f"descriptor strides {desc.stride_k}/{desc.stride_v} != token_stride "
            f"{view.token_stride}")

    q = [mem.read_i8(desc.base_q + d) for d in range(desc.d)]
    k = [[mem.read_i8(base_k + s * view.token_stride + d) for d in range(desc.d)]
         for s in range(desc.s)]
    v = [[mem.read_i8(base_v + s * view.token_stride + d) - view.v_zp for d in range(desc.d)]
         for s in range(desc.s)]

    bias = view.k_zp * sum(q)
    scores = [sum(q[d] * k[s][d] for d in range(desc.d)) - bias for s in range(desc.s)]
    top = max(scores)
    weights = [EXP_LUT[min(LUT_DEPTH - 1, (top - sc) >> EXP_SHIFT)] for sc in scores]
    total = sum(weights)

    outputs = []
    for d in range(desc.d):
        acc = sum(weights[s] * v[s][d] for s in range(desc.s))
        magnitude = abs(acc)
        qv = (magnitude + total // 2) // total
        outputs.append(qv if acc >= 0 else -qv)
    return AttnDetailV2(scores=scores, weights=weights, total=total, outputs=outputs,
                        meta_id=view.meta_id, q_head=q_head, kv_head=kv_head,
                        base_k=base_k, base_v=base_v,
                        k_scale=view.k_scale, v_scale=view.v_scale)


def attn_decode_v2(mem: Memory, desc: AttnDescriptor, view: isa.KvMeta,
                   q_head: int, kv_head: int) -> list[tuple[int, int]]:
    detail = attn_decode_detail_v2(mem, desc, view, q_head, kv_head)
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
    control_packets: int = 0
    meta_updates: int = 0
    vpu_ops: int = 0
    bytes_written: int = 0
    message: str = ""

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
    state: V2State | None = None,
    mode: int = isa.ISA_LEVEL_V01,
    caps2: int = isa.CAPS2_MODEL,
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

    ``mode``/``state`` select the v0.2 behaviour: the control opcodes (OP34/35/36)
    mutate ``state`` and ATTN packets that carry a ``kv_meta_id`` resolve their K/V
    addresses and int8 scales through it.  With the defaults this function is the
    v0.1 executor, bit for bit.
    """
    if len(descriptors) > DESC_DEPTH:
        raise IsaError(f"{len(descriptors)} descriptors, table depth is {DESC_DEPTH}")

    result = SegmentResult(pending=len(packets))
    done = 0
    for index, packet in enumerate(packets):
        code = isa.check_packet(packet, descriptors, mem_bytes, mode=mode)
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

        if packet.opcode in isa.V2_OPS:
            if state is None:
                state = V2State()
            try:
                state.apply(packet)
            except IsaError:
                result.error = 1
                result.error_code = int(Err.DIMS)
                result.halted = True
                result.pending = len(packets) - index - 1
                break
            result.control_packets += 1
            if packet.opcode == Op.KV_META:
                result.meta_updates += 1
            result.cycles += estimate_control_cycles()
            result.executed += 1
            result.pending = len(packets) - index - 1
            continue

        missing = packet.dep_mask & ~done
        if missing:
            result.blocked = True
            result.pending = len(packets) - index
            break

        desc = isa.decode_descriptor(descriptors[packet.desc_idx])
        try:
            if packet.opcode == Op.VPU:
                # v0.3: the descriptor is a vector descriptor, not a GEMM tile
                record = isa.VpuRecord.from_packet(packet,
                                                   descriptors[packet.desc_idx])
                result.bytes_written += vpu_exec(mem, record)
                result.vpu_ops += 1
                result.cycles += estimate_vpu_cycles(record)
                writes = []
            elif isinstance(desc, GemmDescriptor):
                writes = gemm_tile(mem, desc, packet.accum)
                result.cycles += estimate_gemm_cycles(desc, packet.accum)
            elif mode >= isa.ISA_LEVEL_V02 and packet.imm1:
                # v0.2: the packet names a KV view and a q/kv head pair
                meta_id = isa.validate_attn_v2(packet)
                q_head, kv_head = isa.attn_v2_qkv_heads(packet)
                store = state if state is not None else V2State()
                if attn_override is not None:
                    writes = attn_override(mem, desc)
                else:
                    writes = attn_decode_v2(mem, desc, store.view(meta_id), q_head, kv_head)
                result.cycles += estimate_attn_cycles(desc.s, desc.d)
            else:
                if attn_override is not None:
                    writes = attn_override(mem, desc)
                else:
                    writes = attn_decode(mem, desc)
                result.cycles += estimate_attn_cycles(desc.s, desc.d)
        except (RefExecError, IsaError) as exc:
            result.error = 1
            result.error_code = int(Err.VPU if packet.opcode == Op.VPU else Err.KV_META)
            result.halted = True
            result.pending = len(packets) - index - 1
            result.message = str(exc)
            break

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


@dataclass
class ImageResult:
    """Outcome of replaying a whole page (all-or-nothing admission)."""

    error: int = 0
    error_code: int = int(Err.NONE)
    results: list[SegmentResult] = field(default_factory=list)
    state: V2State = field(default_factory=V2State)
    message: str = ""

    @property
    def admitted(self) -> bool:
        return self.error == 0


def execute_image(
    mem: Memory,
    segments: Iterable[tuple[Sequence[int], Sequence[Packet]]],
    *,
    header: isa.MirrorHeader | None = None,
    caps2: int = isa.CAPS2_MODEL,
    isa_level: int = isa.ISA_LEVEL_V03,
    attn_override: AttnOverride | None = None,
    stop_on_fault: bool = True,
) -> ImageResult:
    """Replay a page, first checking its ``required_caps``/``isa_level``.

    ARCH_v0.2.md 2.8 rule 3: a page that needs a capability the device does not
    have is rejected **as a whole** -- no packet runs, no byte of the store is
    touched -- instead of being half-executed.
    """
    header = header or isa.MirrorHeader()
    code = header.check(caps2=caps2, isa_level=isa_level)
    if code != Err.NONE:
        return ImageResult(
            error=1, error_code=int(code),
            message=(f"page needs isa_level=0x{header.isa_level:04x} "
                     f"caps=0x{header.required_caps:08x}; device has "
                     f"0x{isa_level:04x}/0x{caps2:08x} "
                     f"(missing {isa.caps2_names(header.required_caps & ~caps2)})"))
    out = ImageResult()
    mode = header.isa_level
    for descriptors, packets in segments:
        res = execute_segment(mem, descriptors, packets, attn_override=attn_override,
                              state=out.state, mode=mode, caps2=caps2)
        out.results.append(res)
        if res.halted or res.blocked:
            out.error = res.error
            out.error_code = res.error_code
            out.message = res.message
            if stop_on_fault:
                break
    return out


# ---------------------------------------------------------------------------
# Cycle model -- used only to size test-vector budgets and report est_cycles
#
# GEMM: the v0.2 MAC pipeline issues one MAC per cycle in steady state, so a
# tile costs ``m*n*k`` MAC cycles plus ``k`` cycles of pipeline fill (one A/B row
# per stage) plus 2 control/drain cycles; an ``ACCUM`` tile also reads C back,
# which costs 2 more.  8x8x8 therefore estimates 512+8+2 = **522** cycles, the
# number the RTL measured for the redesigned macro (0.981 MAC/cycle over the
# whole tile, 0.99+ in steady state).  The v0.1 macro cost ``m*n*(2k+1) + 8``
# (1096 for 8x8x8), i.e. one MAC per 2 cycles.
#
# ATTN is unchanged: the fused decode macro's timing did not change in v0.2.
# ---------------------------------------------------------------------------
GEMM_ACCUM_READBACK = 2      # C read-back before the first MAC


def estimate_gemm_cycles(desc: GemmDescriptor, accum: bool) -> int:
    mac = desc.m * desc.n * desc.k
    fill = desc.k                # one A/B row per pipeline stage
    return mac + fill + 2 + (GEMM_ACCUM_READBACK if accum else 0)


def estimate_attn_cycles(s: int, d: int) -> int:
    return s * (2 * d + 2) + d * (2 * s + 2) + 11


def estimate_control_cycles() -> int:
    """OP34/35/36 are COMP-engine register writes: a fixed issue cost."""
    return 8


def estimate_packet_cycles(packet: Packet, desc: isa.Descriptor | None) -> int:
    if desc is None:
        return estimate_control_cycles()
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
    "AttnDetail", "AttnDetailV2", "CaseRun", "ImageResult", "Memory", "RefExecError",
    "SegmentResult", "V2State", "Write", "attn_decode", "attn_decode_detail",
    "attn_decode_detail_v2", "attn_decode_v2", "estimate_attn_cycles",
    "estimate_control_cycles", "estimate_gemm_cycles", "estimate_packet_cycles",
    "estimate_packet_cycles_v3", "estimate_vpu_cycles",
    "execute_case", "execute_image", "execute_program", "execute_segment",
    "format_writes", "load_case", "parse_descriptor_table", "parse_packets",
    "round_haz", "clip_i8", "vpu_exec", "words_of",
]


# ===========================================================================
# v0.3: OP3 VPU micro-ops
#
# **Not implemented in RTL.**  These are the reference semantics a future vector
# datapath must match; the contract is the int8 (or u32) value written to `dst`,
# with round-half-away-from-zero and clipping.  Only two steps are not exact
# integers: rsqrt in LNORM (float64) and the scale multiplications (f32 params,
# float64 accumulation).  Everything that can be integer is integer.
# ===========================================================================
def round_haz(value: float) -> int:
    """Round half away from zero -- the ISA's only rounding rule."""
    magnitude = math.floor(abs(value) + 0.5)
    return int(magnitude) if value >= 0 else -int(magnitude)


def clip_i8(value: int) -> int:
    return -128 if value < -128 else (127 if value > 127 else value)


def vpu_read_i8(mem: "Memory", addr: int, count: int) -> list[int]:
    return [mem.read_i8(addr + i) for i in range(count)]


def vpu_read_i32(mem: "Memory", addr: int, count: int) -> list[int]:
    return [mem.read_i32(addr + 4 * i) for i in range(count)]


def vpu_read_f32(mem: "Memory", addr: int, count: int) -> list[float]:
    return [isa.bits_to_f32(mem.read_u32(addr + 4 * i)) for i in range(count)]


def vpu_lnorm(mem: "Memory", rec: isa.VpuRecord) -> list[int]:
    """y = ((x*s_src - mean) * rstd * gamma*s_aux) + beta*s_beta, quantised to s_dst."""
    n = rec.count
    d = rec.desc
    x = vpu_read_i8(mem, d.src, n)
    gamma = vpu_read_i8(mem, d.aux, n)
    rms = bool(rec.misc & isa.MISC_LNORM_RMS)
    no_beta = bool(rec.misc & isa.MISC_LNORM_NO_BETA)
    beta = [0] * n if no_beta else vpu_read_i8(mem, d.aux + n, n)
    sum_x = sum(x)
    sum_sq = sum(v * v for v in x)
    mean = 0.0 if rms else rec.s_src * sum_x / n
    var = (rec.s_src * rec.s_src) * sum_sq / n
    if not rms:
        var -= mean * mean
    var = max(var, 0.0)
    rstd = 1.0 / math.sqrt(var + rec.eps)
    out = []
    for i in range(n):
        y = (x[i] * rec.s_src - mean) * rstd * (gamma[i] * rec.s_aux)
        if not no_beta:
            y += beta[i] * rec.s_beta
        out.append(clip_i8(round_haz(y / rec.s_dst)))
    return out


def vpu_rope(mem: "Memory", rec: isa.VpuRecord) -> list[int]:
    """Rotate pairs in place with a Q15 cos/sin table (one row per position)."""
    d = rec.desc
    n = rec.count
    pairs = (rec.misc >> isa.MISC_ROPE_PAIRS_SHIFT) & 0xFFFF
    if pairs < 1:
        raise RefExecError("V_ROPE needs the pairs-per-row count in misc[31:16]")
    x = vpu_read_i8(mem, d.src, n)
    out = list(x)
    for i in range(n // 2):
        j = i % pairs
        cos_q = mem.read_i32(d.aux + 4 * j)
        c = cos_q & 0xFFFF
        s = (cos_q >> 16) & 0xFFFF
        if c & 0x8000:
            c -= 0x10000
        if s & 0x8000:
            s -= 0x10000
        a, b = x[2 * i], x[2 * i + 1]
        out[2 * i] = clip_i8(round_haz((a * c - b * s) / 32768.0))
        out[2 * i + 1] = clip_i8(round_haz((a * s + b * c) / 32768.0))
    return out


def vpu_requant(mem: "Memory", rec: isa.VpuRecord) -> list[int]:
    """int32 accumulator (+ optional int8 residual, + optional ReLU) -> int8."""
    d = rec.desc
    n = rec.count
    src = vpu_read_i32(mem, d.src, n)
    scales = vpu_read_f32(mem, d.aux, n)
    dst_scales = (vpu_read_f32(mem, d.aux + 4 * n, n)
                  if rec.misc & isa.MISC_REQUANT_PER_CHANNEL_DST else None)
    addend_addr = rec.misc & isa.MISC_ADDR_MASK
    addend = vpu_read_i8(mem, addend_addr, n) if addend_addr else [0] * n
    relu = bool(rec.misc & isa.MISC_REQUANT_RELU)
    out = []
    for i in range(n):
        v = src[i] * scales[i]
        if addend_addr:
            v += addend[i] * rec.s_aux
        if relu and v < 0.0:
            v = 0.0
        divisor = dst_scales[i] if dst_scales is not None else rec.s_dst
        out.append(clip_i8(round_haz(v / divisor)))
    return out


def vpu_add(mem: "Memory", rec: isa.VpuRecord) -> list[int]:
    d = rec.desc
    n = rec.count
    a = vpu_read_i8(mem, d.src, n)
    b = vpu_read_i8(mem, d.aux, n)
    return [clip_i8(round_haz((a[i] * rec.s_src + b[i] * rec.s_aux) / rec.s_dst))
            for i in range(n)]


def vpu_argmax(mem: "Memory", rec: isa.VpuRecord) -> int:
    d = rec.desc
    n = rec.count
    src = vpu_read_i32(mem, d.src, n)
    scales = vpu_read_f32(mem, d.aux, n)
    best, best_i = src[0] * scales[0], 0
    for i in range(1, n):
        v = src[i] * scales[i]
        if v > best:                      # ties resolve to the lowest index
            best, best_i = v, i
    return best_i


#: Per-micro-op cycle model (spec only; the RTL does not implement OP3 yet).
VPU_CYCLES = {
    isa.VpuMicro.LNORM: lambda n: 4 * n + 21,
    isa.VpuMicro.ROPE: lambda n: 3 * n + 6,
    isa.VpuMicro.REQUANT: lambda n: 3 * n + 6,
    isa.VpuMicro.ADD: lambda n: 2 * n + 4,
    isa.VpuMicro.ARGMAX: lambda n: 2 * n + 4,
    isa.VpuMicro.COPY: lambda n: n + 4,
    isa.VpuMicro.GATHER: lambda n: n + 6,
}


def estimate_vpu_cycles(rec: isa.VpuRecord) -> int:
    return VPU_CYCLES[isa.VpuMicro(int(rec.micro))](rec.count)


def vpu_exec(mem: "Memory", rec: isa.VpuRecord) -> int:
    """Run one OP3 micro-op; returns the number of bytes written to dst."""
    micro = isa.VpuMicro(int(rec.micro))
    d = rec.desc
    n = rec.count
    if micro is isa.VpuMicro.LNORM:
        values = vpu_lnorm(mem, rec)
    elif micro is isa.VpuMicro.ROPE:
        values = vpu_rope(mem, rec)
    elif micro is isa.VpuMicro.REQUANT:
        values = vpu_requant(mem, rec)
    elif micro is isa.VpuMicro.ADD:
        values = vpu_add(mem, rec)
    elif micro is isa.VpuMicro.ARGMAX:
        mem.write_u32(d.dst, vpu_argmax(mem, rec))
        return 4
    elif micro is isa.VpuMicro.COPY:
        mem.load_bytes(d.dst, mem.read_bytes(d.src, n))
        return n
    elif micro is isa.VpuMicro.GATHER:
        idx = mem.read_u32((rec.misc >> isa.MISC_IDX_ADDR_SHIFT) & 0xFFFF)
        row = d.src + idx * d.stride_src
        mem.load_bytes(d.dst, mem.read_bytes(row, n))
        return n
    else:                                        # pragma: no cover - enum is closed
        raise RefExecError(f"unhandled VPU micro-op {micro.name}")
    mem.load_bytes(d.dst, bytes((v & 0xFF) for v in values))
    return n


def estimate_packet_cycles_v3(packet: Packet, desc: isa.Descriptor | None,
                              vpu: isa.VpuRecord | None = None) -> int:
    if vpu is not None:
        return estimate_vpu_cycles(vpu)
    return estimate_packet_cycles(packet, desc)
