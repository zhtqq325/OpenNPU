"""Graph -> packet stream compiler for the ISA v0.1 slice.

Pipeline
--------
1. :class:`MemoryMap` places every tensor at a fixed byte address in the 64 KiB
   store (the ISA has no copy or address-computation instruction, so all
   addresses must be resolved at compile time).
2. :func:`lower_matmul` turns a ``1 x N x K`` int8 matmul into ``8 x 8 x 8``
   GEMM tiles: one packet per (n-tile, k-tile), with ``ACCUM`` on every k-tile
   after the first and on the first tile when C is pre-seeded with a residual.
3. :func:`lower_attention` emits one ATTN packet per head.
4. :func:`segment` packs packets into the prototype's hard limits -- 8 packets
   (queue depth), 16 descriptors (table depth) and 16 one-shot completion
   tokens -- and assigns the dependency chain inside each segment.
5. :func:`compile_ops` emits the binary packet stream, the per-segment
   descriptor tables and a JSON manifest describing the whole program.

Why segments exist
------------------
A full decode step is ~644 packets; the prototype's packet queue is 8 deep and
the testbench pushes without back-pressure, so at most 8 packets can be in
flight per run.  A segment is therefore the *unit of RTL execution*: it is
self-contained (its own descriptor table, its own tokens) and never splits a
dependency chain across a reset boundary -- an ACCUM chain that spans two
segments carries its partial sums through memory instead of through tokens.

Layout rules baked in here
--------------------------
* A is a ``1 x K`` int8 row vector, B is the weight matrix already transposed to
  ``K x N`` (the ISA addresses ``B[k][j] = MEM[base_b + k*stride_b + j]``).
* C is a ``1 x N`` int32 row, so ``stride_c = 4n`` and the tile base advances by
  4 bytes per output column.
* Remainders are legal: a tail n-tile may be narrower than 8 and a tail k-tile
  shorter than 8, because the macro accepts any ``m, n, k`` in ``1..8``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from . import isa
from .isa import (
    DESC_DEPTH,
    MEM_BYTES,
    PKT_DEPTH,
    TILE_K,
    TILE_N,
    TOKENS,
    AttnDescriptor,
    DescKind,
    Descriptor,
    GemmDescriptor,
    IsaError,
    Op,
    Packet,
    WORD_ALIGN,
)


# ---------------------------------------------------------------------------
# Memory map
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Buffer:
    name: str
    addr: int
    size: int
    align: int
    kind: str = "int8"
    alias_of: str | None = None

    @property
    def end(self) -> int:
        return self.addr + self.size

    def offset(self, byte_offset: int) -> int:
        if not 0 <= byte_offset < self.size:
            raise IsaError(f"{self.name}: offset {byte_offset} outside [0,{self.size})")
        return self.addr + byte_offset


class MemoryMap:
    """Bump allocator over the unified store, with overlap/limit checks."""

    def __init__(self, size: int = MEM_BYTES) -> None:
        self.size = size
        self._cursor = 0
        self._buffers: dict[str, Buffer] = {}

    def alloc(self, name: str, size: int, align: int = 16, kind: str = "int8",
              alias_of: str | None = None) -> Buffer:
        """Place a buffer in the store.

        ``alias_of`` reuses another buffer's block instead of bumping the
        cursor: legal when the two lifetimes are disjoint (e.g. a scratch
        accumulator released before the LM head runs).  The alias must fit and
        keep the requested alignment; ``check`` tolerates exactly the
        alias/owner pair and still flags every other overlap.
        """
        if name in self._buffers:
            raise IsaError(f"buffer {name!r} already allocated")
        if size <= 0:
            raise IsaError(f"buffer {name!r} needs a positive size")
        if alias_of is not None:
            target = self._buffers.get(alias_of)
            if target is None:
                raise IsaError(f"buffer {name!r} aliases unknown buffer {alias_of!r}")
            if size > target.size:
                raise IsaError(f"buffer {name!r} ({size} B) does not fit in "
                               f"{alias_of!r} ({target.size} B)")
            if target.addr % align:
                raise IsaError(f"buffer {name!r} at 0x{target.addr:04x} breaks its "
                               f"{align} B alignment")
            addr = target.addr
        else:
            addr = (self._cursor + align - 1) // align * align
        if addr + size > self.size:
            raise IsaError(
                f"buffer {name!r} ({size} B at 0x{addr:04x}) overflows the "
                f"{self.size} B store ({self.size - addr} B left)")
        buf = Buffer(name=name, addr=addr, size=size, align=align, kind=kind,
                     alias_of=alias_of)
        self._buffers[name] = buf
        if alias_of is None:
            self._cursor = addr + size
        return buf

    def __getitem__(self, name: str) -> Buffer:
        try:
            return self._buffers[name]
        except KeyError:
            raise KeyError(f"unknown buffer {name!r}") from None

    def get(self, name: str) -> Buffer | None:
        return self._buffers.get(name)

    @property
    def buffers(self) -> list[Buffer]:
        return sorted(self._buffers.values(), key=lambda b: b.addr)

    @property
    def used(self) -> int:
        return self._cursor

    def describe(self) -> dict:
        return {
            "bytes": self.size,
            "used": self.used,
            "buffers": [
                {"name": b.name, "addr": f"0x{b.addr:04x}", "size": b.size, "kind": b.kind,
                 **({"alias_of": b.alias_of} if b.alias_of else {})}
                for b in self.buffers
            ],
        }

    def check(self) -> list[str]:
        def root(b: Buffer) -> str:
            seen = {b.name}
            while b.alias_of and b.alias_of not in seen:
                seen.add(b.alias_of)
                b = self._buffers[b.alias_of]
            return b.name

        problems = []
        prev: Buffer | None = None
        for b in self.buffers:
            if prev is not None and b.addr < prev.end:
                # aliases may share (transitively) one underlying block
                if root(b) != root(prev):
                    problems.append(f"{b.name} overlaps the previous buffer ({prev.name})")
            if b.addr % b.align:
                problems.append(f"{b.name} at 0x{b.addr:04x} breaks its {b.align} B alignment")
            if b.end > self.size:
                problems.append(f"{b.name} ends at 0x{b.end:04x} past the store")
            prev = b
        return problems


# ---------------------------------------------------------------------------
# Ops fed to the compiler
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MatMul:
    """C[m][N] = A[m][K] @ B[K][N], int8 in / int32 accumulate, m in 1..8.

    ``m`` stacks that many independent rows (a batch of decode tokens) into one
    GEMM tile: A rows are ``stride_a = k`` bytes apart, C rows ``stride_c = 4n``
    bytes apart, so one packet computes all rows at once.

    ``b`` holds the weight matrix already transposed to the ISA's ``[k][j]``
    layout with a row stride of ``n`` bytes.  ``preseed=True`` means C already
    holds a residual in the accumulator scale, so the first k-tile must ACCUM.
    """

    name: str
    a: Buffer
    b: Buffer
    c: Buffer
    n: int
    k: int
    m: int = 1
    preseed: bool = False
    tag: str = ""


@dataclass(frozen=True)
class Attention:
    """One fused decode-ATTN packet: Q[1][D], K[S][D], V[S][D] -> O[1][D] int32.

    With ``kv_meta_id`` set the packet is the v0.2 form: K/V addresses and the int8
    scales come from the OP34 view of that id, and payload ``w1`` names the
    ``q_head``/``kv_head`` pair (the GQA map is ``q_head // q_per_kv``).
    """

    name: str
    q: int
    k: int
    v: int
    o: int
    d: int
    s: int
    stride_k: int
    stride_v: int
    tag: str = ""
    kv_meta_id: int = 0
    q_head: int = 0
    kv_head: int = 0
    kv_int8: bool = True


@dataclass(frozen=True)
class Control:
    """One v0.2 control packet (ARCH_v0.2.md 2.2: OP34 / OP35 / OP36)."""

    name: str
    record: isa.KvMeta | isa.TokenSlots | isa.SliceMap
    tag: str = ""


@dataclass(frozen=True)
class HostStep:
    """A non-ISA step (see isa.GAPS): memory pre/post-processing around segments.

    The step is data, not code: the parameters fully describe a pure function of
    the 64 KiB store, so the manifest alone is enough to replay the program.
    """

    name: str
    op: str
    params: dict = field(default_factory=dict)
    note: str = ""

    def to_json(self) -> dict:
        return {"kind": "host", "name": self.name, "op": self.op, "note": self.note, **self.params}


Op_ = MatMul | Attention | HostStep | Control


# ---------------------------------------------------------------------------
# Lowering
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Macro:
    """One packet + its descriptor, before segmentation.

    ``desc`` is ``None`` for the v0.2 control packets (OP34/35/36), which carry
    their operands in the 56 B payload instead of a descriptor-table entry.
    """

    kind: DescKind | None
    desc: Descriptor | None
    accum: bool
    group: str
    chain_pos: int
    name: str
    opcode: int = Op.GEMM
    imm1: int = 0
    ext: tuple[int, ...] = ()


def lower_matmul(op: MatMul) -> list[Macro]:
    if op.n <= 0 or op.k <= 0:
        raise IsaError(f"{op.name}: n={op.n} k={op.k} must be positive")
    if not 1 <= op.m <= 8:
        raise IsaError(f"{op.name}: m={op.m} outside the macro's 1..8 rows")
    if op.b.size != op.k * op.n:
        raise IsaError(f"{op.name}: B is {op.b.size} B, expected k*n = {op.k * op.n}")
    if op.c.size != 4 * op.n * op.m:
        raise IsaError(f"{op.name}: C is {op.c.size} B, expected 4*n*m = {4 * op.n * op.m}")
    if op.a.size < op.k * op.m:
        raise IsaError(f"{op.name}: A is {op.a.size} B, shorter than k*m = {op.k * op.m}")
    if op.c.addr % WORD_ALIGN:
        raise IsaError(f"{op.name}: C at 0x{op.c.addr:04x} is not word aligned")

    macros: list[Macro] = []
    for n0 in range(0, op.n, TILE_N):
        n_t = min(TILE_N, op.n - n0)
        for k0 in range(0, op.k, TILE_K):
            k_t = min(TILE_K, op.k - k0)
            desc = GemmDescriptor(
                base_a=op.a.addr + k0,
                base_b=op.b.addr + k0 * op.n + n0,
                base_c=op.c.addr + 4 * n0,
                m=op.m, n=n_t, k=k_t,
                stride_a=op.k,          # A rows are k bytes apart
                stride_b=op.n,          # B rows are n bytes apart
                stride_c=4 * op.n,      # C rows are n int32 apart
            )
            desc.validate()
            macros.append(Macro(
                kind=DescKind.GEMM,
                desc=desc,
                accum=bool(op.preseed or k0 > 0),
                group=f"{op.name}:n{n0}",
                chain_pos=k0 // TILE_K,
                name=f"{op.name}.n{n0}.k{k0}",
            ))
    return macros


def lower_attention(op: Attention) -> list[Macro]:
    desc = AttnDescriptor(
        base_q=op.q, base_k=op.k, base_v=op.v, base_o=op.o,
        d=op.d, s=op.s, stride_k=op.stride_k, stride_v=op.stride_v,
    )
    desc.validate()
    if not op.kv_meta_id:
        return [Macro(kind=DescKind.ATTN, desc=desc, accum=False,
                      group=op.name, chain_pos=0, name=op.name, opcode=Op.ATTN)]
    # v0.2 form: extended flags in w0, q|kv head pair in w1
    imm1 = isa.attn_v2_flags(op.kv_meta_id, op.kv_int8) | ((op.q_head | op.kv_head << 8) << 32)
    return [Macro(kind=DescKind.ATTN, desc=desc, accum=False, group=op.name,
                  chain_pos=0, name=op.name, opcode=Op.ATTN, imm1=imm1)]


def lower_control(op: Control) -> list[Macro]:
    record = op.record
    words = record.words()
    packet = isa.Packet.from_words(int(_control_opcode(record)), words)
    return [Macro(kind=None, desc=None, accum=False, group=op.name, chain_pos=0,
                  name=op.name, opcode=int(packet.opcode), imm1=packet.imm1,
                  ext=packet.ext)]


def _control_opcode(record) -> isa.Op:
    if isinstance(record, isa.KvMeta):
        return isa.Op.KV_META
    if isinstance(record, isa.TokenSlots):
        return isa.Op.TOKEN_SLOTS
    if isinstance(record, isa.SliceMap):
        return isa.Op.SLICE_MAP
    raise IsaError(f"cannot lower {type(record).__name__}")


def lower(op: Op_) -> list[Macro]:
    if isinstance(op, MatMul):
        return lower_matmul(op)
    if isinstance(op, Attention):
        return lower_attention(op)
    if isinstance(op, Control):
        return lower_control(op)
    raise IsaError(f"cannot lower {type(op).__name__}")


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
@dataclass
class Segment:
    index: int
    name: str
    macros: list[Macro] = field(default_factory=list)
    descriptors: list[int] = field(default_factory=list)
    packets: list[Packet] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.packets)

    @property
    def est_cycles(self) -> int:
        from .ref_exec import estimate_packet_cycles
        return 8 + sum(estimate_packet_cycles(p, m.desc) for p, m in zip(self.packets, self.macros))

    def packet_hex(self) -> list[str]:
        return [p.to_hex() for p in self.packets]

    def desc_hex(self) -> list[str]:
        return [f"{d:032x}" for d in self.descriptors]

    def to_json(self) -> dict:
        return {
            "index": self.index,
            "name": self.name,
            "packets": [
                {
                    "hex": pkt.to_hex(),
                    "opcode": int(pkt.opcode),
                    "macro": _macro_label(pkt),
                    "accum": pkt.accum,
                    "desc_idx": pkt.desc_idx,
                    "dep_mask": f"0x{pkt.dep_mask:04x}",
                    "comp_token": pkt.comp_token,
                    "desc": _desc_to_json(m.desc),
                }
                for pkt, m in zip(self.packets, self.macros)
            ],
            "descriptors": [{"index": i, "hex": f"{d:032x}", "desc": _desc_to_json(isa.decode_descriptor(d))}
                            for i, d in enumerate(self.descriptors)],
            "est_cycles": self.est_cycles,
        }


def _macro_label(packet: Packet) -> str:
    if packet.opcode == Op.GEMM:
        return "GEMM"
    if packet.opcode == Op.ATTN:
        return "ATTN"
    try:
        return Op(packet.opcode).name
    except ValueError:
        return f"OP{int(packet.opcode)}"


def _desc_to_json(desc: Descriptor | None) -> dict:
    if desc is None:
        return {"kind": "CTRL"}
    if isinstance(desc, GemmDescriptor):
        return {
            "kind": "GEMM", "base_a": f"0x{desc.base_a:04x}", "base_b": f"0x{desc.base_b:04x}",
            "base_c": f"0x{desc.base_c:04x}", "m": desc.m, "n": desc.n, "k": desc.k,
            "stride_a": desc.stride_a, "stride_b": desc.stride_b, "stride_c": desc.stride_c,
        }
    return {
        "kind": "ATTN", "base_q": f"0x{desc.base_q:04x}", "base_k": f"0x{desc.base_k:04x}",
        "base_v": f"0x{desc.base_v:04x}", "base_o": f"0x{desc.base_o:04x}",
        "d": desc.d, "s": desc.s, "stride_k": desc.stride_k, "stride_v": desc.stride_v,
    }


def segment(macros: Sequence[Macro], *, max_packets: int = PKT_DEPTH,
            max_desc: int = DESC_DEPTH, max_tokens: int = TOKENS,
            name_prefix: str = "seg") -> list[Segment]:
    """Split a linear macro stream into self-contained RTL runs."""
    limit = min(max_packets, max_desc, max_tokens)
    segments: list[Segment] = []
    current: list[Macro] = []

    def flush() -> None:
        if not current:
            return
        seg = Segment(index=len(segments), name=f"{name_prefix}{len(segments):03d}")
        last_token: dict[str, int] = {}
        token = 0
        for macro in current:
            dep_mask = 0
            if macro.desc is None:
                # control packets retire no completion token (COMP engine)
                packet = Packet(opcode=macro.opcode, imm1=macro.imm1, ext=macro.ext)
            else:
                token += 1                       # 1..limit, unique inside the segment
                if macro.chain_pos > 0 and macro.group in last_token:
                    dep_mask = 1 << last_token[macro.group]
                seg.descriptors.append(macro.desc.encode())
                packet = Packet(
                    opcode=macro.opcode,
                    flags=isa.FLAG_ACCUM if macro.accum else 0,
                    desc_idx=len(seg.descriptors) - 1,
                    dep_mask=dep_mask,
                    comp_token=token,
                    imm1=macro.imm1,
                    ext=macro.ext,
                )
                seg.tokens.append(token)
                last_token[macro.group] = token
            seg.packets.append(packet)
            seg.macros.append(macro)
        segments.append(seg)
        current.clear()

    for macro in macros:
        if len(current) >= limit:
            flush()
        current.append(macro)
    flush()
    return segments


# ---------------------------------------------------------------------------
# Program
# ---------------------------------------------------------------------------
@dataclass
class Program:
    config: dict
    memmap: MemoryMap
    steps: list[dict] = field(default_factory=list)     # ordered "isa"/"host" entries
    segments: list[Segment] = field(default_factory=list)
    quant: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    header: isa.MirrorHeader = field(default_factory=isa.MirrorHeader)

    @property
    def isa_level(self) -> int:
        return self.header.isa_level

    @property
    def is_v2(self) -> bool:
        return self.header.isa_level >= isa.ISA_LEVEL_V02

    # -- binary artifacts ---------------------------------------------------
    def packets(self) -> list[Packet]:
        return [p for seg in self.segments for p in seg.packets]

    def packet_stream(self) -> bytes:
        return b"".join(p.to_bytes() for p in self.packets())

    def descriptor_table(self, segment_index: int) -> bytes:
        seg = self.segments[segment_index]
        table = seg.descriptors + [0] * (DESC_DEPTH - len(seg.descriptors))
        return b"".join(d.to_bytes(isa.DESC_BYTES, "little") for d in table)

    # -- stats --------------------------------------------------------------
    def stats(self) -> dict:
        gemm = sum(1 for p in self.packets() if p.opcode == Op.GEMM)
        attn = sum(1 for p in self.packets() if p.opcode == Op.ATTN)
        nop = sum(1 for p in self.packets() if p.opcode == Op.NOP)
        ctrl = sum(1 for p in self.packets() if int(p.opcode) in isa.V2_OPS)
        return {
            "packets": len(self.packets()),
            "gemm_packets": gemm,
            "attn_packets": attn,
            "nop_packets": nop,
            "control_packets": ctrl,
            "segments": len(self.segments),
            "max_packets_per_segment": max((len(s) for s in self.segments), default=0),
            "est_cycles": sum(s.est_cycles for s in self.segments),
            "packet_bytes": len(self.packet_stream()),
            "store_used_bytes": self.memmap.used,
        }

    def to_json(self) -> dict:
        v2 = self.is_v2
        return {
            "format": "opennpu-isa-v02-compile-manifest" if v2
                      else "opennpu-isa-v01-compile-manifest",
            "format_version": 2 if v2 else 1,
            "isa_version": "0.2" if v2 else "0.1",
            "page_header": self.header.to_json(),
            "config": self.config,
            "store": self.memmap.describe(),
            "quant": self.quant,
            "stats": self.stats(),
            "steps": self.steps,
            "segments": [s.to_json() for s in self.segments],
            "gaps": list(isa.GAPS) + (list(isa.GAPS_V02) if v2 else []),
            "notes": self.notes,
        }

    def manifest_text(self) -> str:
        return json.dumps(self.to_json(), indent=1, sort_keys=False) + "\n"


def compile_ops(ops: Iterable[Op_], *, memmap: MemoryMap, config: dict,
                quant: dict | None = None, name_prefix: str = "seg",
                max_packets: int = PKT_DEPTH,
                header: isa.MirrorHeader | None = None) -> Program:
    """Lower a linear op list into segments + the ordered plan."""
    program = Program(config=config, memmap=memmap, quant=quant or {},
                      header=header or isa.MirrorHeader())
    pending: list[Macro] = []

    def emit_segments(macros: Sequence[Macro]) -> None:
        for seg in segment(macros, max_packets=max_packets, name_prefix=name_prefix):
            seg.index = len(program.segments)
            seg.name = f"{name_prefix}{seg.index:03d}"   # globally unique
            program.segments.append(seg)
            program.steps.append({
                "kind": "isa", "segment": seg.index, "name": seg.name,
                "packets": len(seg), "est_cycles": seg.est_cycles,
            })

    for op in ops:
        if isinstance(op, HostStep):
            if pending:
                emit_segments(pending)
                pending = []
            program.steps.append(op.to_json())
        else:
            pending.extend(lower(op))
    if pending:
        emit_segments(pending)
    return program


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_program(program: Program, mem_bytes: int = MEM_BYTES) -> list[str]:
    """Static checks a host would run before starting the core."""
    problems = list(program.memmap.check())
    mode = program.header.isa_level
    for seg in program.segments:
        if len(seg) > PKT_DEPTH:
            problems.append(f"{seg.name}: {len(seg)} packets, queue depth is {PKT_DEPTH}")
        if len(seg.descriptors) > DESC_DEPTH:
            problems.append(f"{seg.name}: {len(seg.descriptors)} descriptors, table depth is {DESC_DEPTH}")
        if len(set(seg.tokens)) != len(seg.tokens):
            problems.append(f"{seg.name}: completion tokens are not unique")
        for pos, (pkt, macro) in enumerate(zip(seg.packets, seg.macros)):
            code = isa.check_packet(pkt, seg.descriptors, mem_bytes, mode=mode)
            if code != isa.Err.NONE:
                problems.append(f"{seg.name}/{macro.name}: {isa.err_name(code)}")
            if pkt.dep_mask:
                published = 0
                for earlier in seg.packets[:pos]:
                    published |= 1 << earlier.comp_token
                missing = pkt.dep_mask & ~published
                if missing:
                    problems.append(
                        f"{seg.name}/{macro.name}: dep 0x{pkt.dep_mask:04x} waits on "
                        f"token(s) that no earlier packet publishes")
    if mode < isa.ISA_LEVEL_V02:
        for pkt in program.packets():
            if int(pkt.opcode) in isa.V2_OPS:
                problems.append(
                    f"{isa.Op(pkt.opcode).name} packet in a v0.1 image (header isa_level=0x{mode:04x})")
    return problems


def write_artifacts(program: Program, out_dir) -> dict:
    """Write program.bin, per-segment descriptor tables and manifest.json."""
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "program.bin").write_bytes(program.packet_stream())
    desc_dir = out / "descriptors"
    desc_dir.mkdir(exist_ok=True)
    for seg in program.segments:
        (desc_dir / f"{seg.index:03d}_{seg.name}.bin").write_bytes(
            program.descriptor_table(seg.index))
    (out / "manifest.json").write_text(program.manifest_text())
    return {
        "program": str(out / "program.bin"),
        "manifest": str(out / "manifest.json"),
        "descriptors": str(desc_dir),
    }
