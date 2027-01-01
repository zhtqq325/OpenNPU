"""Master-slave multi-chip scale-out for the OpenNPU decode step (ISA v0.3).

Why this exists
---------------
One OpenNPU die is nowhere near the Pareto frontier: an advanced process
node costs more per MAC than the silicon it replaces, and no amount of
micro-op tuning buys back that gap.  The lever we own is *replication*:
run N commodity dies as one logical machine.  This module turns one
compiled single-chip decode program into a master-slave multi-chip
program:

* ``partition_program`` splits the ordered step list (host steps + ISA
  segments) across N slave chips, contiguous in program order, so every
  dependency still flows forward.  Each slave gets its own 64 KiB store
  image (buffers re-based, descriptors rewritten -- the packet stream
  itself is untouched, so slave ISA semantics stay v0.2-exact).
* Cross-chip dataflow becomes a link table: for every byte range a slave
  writes and a later slave reads, one LINK record says what crosses which
  boundary.  Activation traffic per token is O(H) bytes, which is why
  decode scales.
* The cycle model is the classic pipeline: latency(N) = sum(stage) +
  sum(link transfers); steady-state period = max_i(stage_i + out_link_i);
  G data-parallel groups multiply throughput by G.
* The master is not a pipeline stage: it multicasts weights at config,
  dispatches tokens round-robin over groups, and gathers logits.  Each
  slave's local host port runs the host steps that belong to it.

ISA v0.3 additions are documentation-level (see validation/ARCH_v0.3.md): the
packet's unused ``imm0`` byte becomes the route field, the link frame
format, and per-chip token scoping.  A v0.2 core ignores ``imm0``, so
unmodified v0.2 slaves execute v0.3 streams bit-exactly.

Everything here is additive: compiler.py / isa.py behaviour is frozen by
the batch=1 anchor and is not touched.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from . import compiler, isa, ref_exec, tiny_decoder
from .tiny_decoder import apply_host_step

ROUTE_LOCAL = 0x00      # imm0: no routing, execute locally
ROUTE_MASTER = 0xFF     # imm0: addressed to the master


def route_byte(chip_id: int) -> int:
    """ISA v0.3 ``imm0`` route value for slave ``chip_id`` (0-based)."""
    if not 0 <= chip_id < 254:
        raise isa.IsaError(f"chip id {chip_id} outside the 254-slave route space")
    return chip_id + 1


# ---------------------------------------------------------------------------
# Link cost model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LinkModel:
    """First-order chip-to-chip link: one frame per transferred range.

    ``overhead_cycles`` covers header/arbitration; the payload streams at
    ``bytes_per_cycle``.  Decode activations are O(H) bytes, so even a
    narrow link is noise next to a ~44 k-cycle stage.
    """

    overhead_cycles: int = 64
    bytes_per_cycle: int = 1

    def transfer(self, nbytes: int) -> int:
        if nbytes <= 0:
            return 0
        return self.overhead_cycles + -(-nbytes // self.bytes_per_cycle)


# ---------------------------------------------------------------------------
# Plan data model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Link:
    """One cross-chip transfer of a buffer byte range (buffer-relative)."""

    src_chip: int
    dst_chip: int
    buffer: str
    offset: int
    nbytes: int
    src_addr: int   # absolute in the *source* chip's store
    dst_addr: int   # absolute in the *destination* chip's store

    def to_json(self) -> dict:
        return {"src_chip": self.src_chip, "dst_chip": self.dst_chip,
                "buffer": self.buffer, "offset": self.offset,
                "nbytes": self.nbytes}


@dataclass
class ChipPlan:
    """Everything one slave chip owns: steps, buffers, links."""

    chip_id: int
    route: int
    steps: list[tuple[str, object]] = field(default_factory=list)  # ("host", dict) | ("isa", Segment)
    buffers: dict[str, compiler.Buffer] = field(default_factory=dict)
    links_out: list[Link] = field(default_factory=list)
    stage_cycles: int = 0

    @property
    def store_used(self) -> int:
        return max((b.end for b in self.buffers.values()), default=0)

    def to_json(self) -> dict:
        return {
            "chip_id": self.chip_id, "route": self.route,
            "stage_cycles": self.stage_cycles, "store_used": self.store_used,
            "buffers": [{"name": b.name, "base": f"0x{b.addr:04x}", "size": b.size}
                        for b in sorted(self.buffers.values(), key=lambda b: b.addr)],
            "steps": [payload["name"] if kind == "host" else payload.name
                      for kind, payload in self.steps],
            "links_out": [lk.to_json() for lk in self.links_out],
        }


@dataclass
class MultiChipPlan:
    """A whole master-slave program: N slave chips + the cycle model."""

    program: compiler.Program
    chips: list[ChipPlan]
    link: LinkModel = field(default_factory=LinkModel)
    # original-space read/write ranges per chip, captured at partition time
    # (the remapped descriptors live in the chip-local address space)
    chip_reads: list[dict[str, tuple[int, int]]] = field(default_factory=list)
    chip_writes: list[dict[str, tuple[int, int]]] = field(default_factory=list)
    # (global step index, "read"|"write", buffer, start, end) per chip, program order
    chip_events: list[list[tuple[int, str, str, int, int]]] = field(default_factory=list)

    @property
    def n_chips(self) -> int:
        return len(self.chips)

    @property
    def total_cycles(self) -> int:
        return sum(c.stage_cycles for c in self.chips)

    def out_cost(self, chip: ChipPlan) -> int:
        return sum(self.link.transfer(lk.nbytes) for lk in chip.links_out)

    def latency(self) -> int:
        """One token's end-to-end latency: all stages plus all transfers."""
        return self.total_cycles + sum(self.out_cost(c) for c in self.chips)

    def period(self) -> int:
        """Steady-state pipeline period: the bottleneck stage + its egress."""
        return max((c.stage_cycles + self.out_cost(c) for c in self.chips), default=0)

    def speedup(self) -> float:
        return self.total_cycles / self.period()

    def validate(self) -> list[str]:
        problems: list[str] = []
        n_steps = sum(len(c.steps) for c in self.chips)
        if n_steps != len(self.program.steps):
            problems.append(f"chips cover {n_steps} steps, program has {len(self.program.steps)}")
        for chip in self.chips:
            if chip.store_used > isa.MEM_BYTES:
                problems.append(f"chip {chip.chip_id} store {chip.store_used} B "
                                f"overflows {isa.MEM_BYTES} B")
            for kind, payload in chip.steps:
                if kind != "isa":
                    continue
                if len(payload) > isa.PKT_DEPTH:
                    problems.append(f"chip {chip.chip_id}: segment {payload.name} "
                                    f"has {len(payload)} packets")
                if len(payload.descriptors) > isa.DESC_DEPTH:
                    problems.append(f"chip {chip.chip_id}: segment {payload.name} "
                                    f"descriptor table overflows")
        for chip in self.chips:
            for lk in chip.links_out:
                if lk.src_chip >= lk.dst_chip:
                    problems.append(f"link {lk.src_chip}->{lk.dst_chip} does not flow forward")
                buf = self.program.memmap[lk.buffer]
                if lk.offset < 0 or lk.offset + lk.nbytes > buf.size:
                    problems.append(f"link {lk.buffer} [{lk.offset}+{lk.nbytes}] "
                                    f"runs outside the buffer")
        problems.extend(self._coverage_problems())
        return problems

    def _coverage_problems(self) -> list[str]:
        """Every cross-chip read must be covered by a link or the initial image.

        For each read event, find the latest program-order write to the same
        bytes: if it lives on another chip, an ingress link must carry them.
        Reads with no earlier write are served by the initial image (weights,
        prefilled caches, the token embedding).
        """
        problems: list[str] = []
        for chip in self.chips:
            for gidx, kind, bufname, rs, re in self.chip_events[chip.chip_id]:
                if kind != "read":
                    continue
                last: tuple[int, int, int, int] | None = None
                for other in self.chips:
                    for g2, kind2, buf2, ws, we in self.chip_events[other.chip_id]:
                        if (kind2 == "write" and buf2 == bufname and g2 < gidx
                                and we > rs and ws < re):
                            if last is None or g2 > last[0]:
                                last = (g2, other.chip_id, ws, we)
                if last is None or last[1] == chip.chip_id:
                    continue                      # initial image or local write
                lo, hi = max(rs, last[2]), min(re, last[3])
                base = self.program.memmap[bufname].addr
                ok = any(lk.dst_chip == chip.chip_id and lk.buffer == bufname
                         and lk.offset <= lo - base and lk.offset + lk.nbytes >= hi - base
                         for src in self.chips if src.chip_id == last[1]
                         for lk in src.links_out)
                if not ok:
                    problems.append(
                        f"chip {chip.chip_id} reads {bufname} [{rs}:{re}] written on "
                        f"chip {last[1]} with no ingress link")
        return problems

    def to_json(self) -> dict:
        return {
            "isa_version": "0.3",
            "topology": "1 master + N slaves",
            "master": {"role": "weight multicast, token dispatch, logit gather",
                       "slaves": self.n_chips},
            "link": {"overhead_cycles": self.link.overhead_cycles,
                     "bytes_per_cycle": self.link.bytes_per_cycle},
            "cycles": {"t1": self.total_cycles, "latency": self.latency(),
                       "period": self.period(), "speedup": self.speedup()},
            "chips": [c.to_json() for c in self.chips],
        }


# ---------------------------------------------------------------------------
# Touch analysis: which buffers a step reads / writes
# ---------------------------------------------------------------------------
def _seg_touches(seg: compiler.Segment):
    reads: list[tuple[int, int]] = []
    writes: list[tuple[int, int]] = []
    for macro in seg.macros:
        d = macro.desc
        if d is None:
            continue
        if isinstance(d, isa.GemmDescriptor):
            ea, eb, ec = d.extents()
            reads += [(d.base_a, ea), (d.base_b, eb)]
            if macro.accum:
                reads.append((d.base_c, ec))   # C += A*B reads the accumulator
            writes.append((d.base_c, ec))
        else:
            eq, ek, ev, eo = d.extents()
            reads += [(d.base_q, eq), (d.base_k, ek), (d.base_v, ev)]
            writes.append((d.base_o, eo))
    return reads, writes


def _host_touches(step: dict):
    reads: list[tuple[int, int]] = []
    writes: list[tuple[int, int]] = []
    op = step["op"]
    n = int(step.get("n", 0))

    def node_bytes(node: dict) -> int:
        return 4 * n if node.get("dtype") == "int32" else n

    if op in ("layernorm", "requant", "pack_low_bytes"):
        reads.append((step["src"]["addr"], node_bytes(step["src"])))
        writes.append((step["dst"]["addr"], n))
    elif op == "preseed":
        reads.append((step["values"]["addr"], node_bytes(step["values"])))
        writes.append((step["dst"]["addr"], 4 * n))
    elif op == "memcpy":
        reads.append((step["src_addr"], n))
        writes.append((step["dst_addr"], n))
    elif op == "slot_init":
        writes.append((step["addr"], 5 * 4))
    return reads, writes


def _buffer_at(buffers: list[compiler.Buffer], addr: int) -> compiler.Buffer:
    for buf in buffers:
        if buf.addr <= addr < buf.end:
            return buf
    raise isa.IsaError(f"address 0x{addr:04x} is not inside any buffer")


# ---------------------------------------------------------------------------
# Partitioning
# ---------------------------------------------------------------------------
def _cut_allowed(program: compiler.Program, step: dict) -> bool:
    """A cut may only precede a host step or a fresh dependency chain.

    Splitting an ACCUM chain across chips is *correct* (the partial sums
    travel as link bytes) but wastes a link per k-tile, so the partitioner
    simply never does it.
    """
    if step["kind"] == "host":
        return True
    first = program.segments[step["segment"]].macros[0]
    return first.desc is None or first.chain_pos == 0


def _balanced_groups(n: int, n_chips: int, cycles: list[int],
                     cutset: set[int]) -> list[list[int]]:
    """Minimax split of ``n`` steps into ``n_chips`` contiguous groups.

    Greedy "cut once the current chip reaches T1/N" starves the last chips
    whenever the safe boundaries are unevenly spaced (measured at N=8:
    max stage 7392 cycles against a 6758 optimum).  Cuts may only land on
    positions in ``cutset``; the split minimizes the largest group sum,
    which dominates the pipeline period.

    Two exact algorithms, same optimum (cross-checked in the tests):
    * ``n <= DP_STEP_LIMIT``: an O(n^2 * k) DP -- exact, microsecond-scale
      for the ~91-step decode program.
    * larger inputs: binary search on the answer + maximal-extension
      greedy, O(n log n) -- the same minimax optimum, because with
      ``len(cutset) >= n_chips - 1`` a <=k-group optimum can always be
      refined to exactly k groups by splitting at unused allowed
      positions (sums only shrink).
    """
    if n_chips > n:
        raise isa.IsaError(f"cannot split {n} steps across {n_chips} chips")
    if n_chips > 1 and len(cutset) < n_chips - 1:
        raise isa.IsaError(f"cannot split into {n_chips} chips: "
                           f"only {len(cutset)} cut boundaries available")
    if n_chips == 1:
        return [list(range(n))]
    if n <= DP_STEP_LIMIT:
        return _dp_groups(n, n_chips, cycles, cutset)
    return _bisect_groups(n, n_chips, cycles, cutset)


DP_STEP_LIMIT = 512


def _dp_groups(n: int, n_chips: int, cycles: list[int],
               cutset: set[int]) -> list[list[int]]:
    pre = [0] * (n + 1)
    for i in range(n):
        pre[i + 1] = pre[i] + cycles[i]
    inf = float("inf")
    best: list[list[float]] = [[inf] * (n_chips + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    arg = [[0] * (n_chips + 1) for _ in range(n + 1)]
    for j in range(1, n + 1):
        for m in range(1, min(j, n_chips) + 1):
            b, p_best = inf, -1
            for p in range(m - 1, j):
                if p > 0 and p not in cutset:
                    continue
                if best[p][m - 1] == inf:
                    continue
                cand = max(best[p][m - 1], pre[j] - pre[p])
                if cand < b:
                    b, p_best = cand, p
            best[j][m], arg[j][m] = b, p_best
    groups: list[list[int]] = [[] for _ in range(n_chips)]
    j = n
    for m in range(n_chips, 0, -1):
        p = arg[j][m]
        groups[m - 1] = list(range(p, j))
        j = p
    return groups


def _bisect_groups(n: int, n_chips: int, cycles: list[int],
                   cutset: set[int]) -> list[list[int]]:
    """O(n log n) minimax: binary search the cap, greedy feasibility.

    A group may end after step q only if q == n-1 or the cut before q+1 is
    allowed; extending every group as far as the cap allows minimizes the
    group count (standard exchange argument), so feasibility is monotone
    in the cap and binary search finds the exact minimax value.
    """
    import bisect as bi
    pre = [0] * (n + 1)
    for i in range(n):
        pre[i + 1] = pre[i] + cycles[i]
    ends = sorted({n - 1} | {j - 1 for j in cutset})

    def greedy(cap: int) -> list[tuple[int, int]] | None:
        parts: list[tuple[int, int]] = []
        p = 0
        while p < n:
            q_cap = bi.bisect_right(pre, pre[p] + cap) - 2
            k = bi.bisect_right(ends, q_cap) - 1
            if k < 0 or ends[k] < p:
                return None
            q = ends[k]
            parts.append((p, q))
            p = q + 1
        return parts

    def feasible(cap: int) -> bool:
        parts = greedy(cap)
        return parts is not None and len(parts) <= n_chips

    lo, hi = max(cycles), pre[n]
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid + 1
    parts = greedy(lo)
    assert parts is not None and len(parts) <= n_chips
    # refine to exactly n_chips groups: every unused allowed position is
    # strictly inside some part, and splitting never raises the max
    while len(parts) < n_chips:
        splittable = [(p, q) for (p, q) in parts if any(p < j <= q for j in cutset)]
        p, q = max(splittable, key=lambda pq: pq[1] - pq[0])
        j = min(j for j in cutset if p < j <= q)
        parts.remove((p, q))
        parts.extend([(p, j - 1), (j, q)])
    parts.sort()
    groups = []
    for p, q in parts:
        groups.append(list(range(p, q + 1)))
    return groups



def _remap_descriptor(raw: int, delta_of) -> int:
    d = isa.decode_descriptor(raw)
    if isinstance(d, isa.GemmDescriptor):
        d = dataclasses.replace(d,
                                base_a=d.base_a + delta_of(d.base_a),
                                base_b=d.base_b + delta_of(d.base_b),
                                base_c=d.base_c + delta_of(d.base_c))
    else:
        d = dataclasses.replace(d,
                                base_q=d.base_q + delta_of(d.base_q),
                                base_k=d.base_k + delta_of(d.base_k),
                                base_v=d.base_v + delta_of(d.base_v),
                                base_o=d.base_o + delta_of(d.base_o))
    d.validate()
    if d.faults() != isa.Err.NONE:
        raise isa.IsaError(f"remapped descriptor faults: {d}")
    return d.encode()


def _remap_host_step(step: dict, delta_of) -> dict:
    out = dict(step)
    for key in ("src", "dst", "values"):
        if key in out:
            node = out[key]
            out[key] = {**node, "addr": node["addr"] + delta_of(node["addr"])}
    for key in ("src_addr", "dst_addr", "addr"):
        if key in out:
            out[key] = out[key] + delta_of(out[key])
    return out


def partition_program(program: compiler.Program, n_chips: int,
                      link: LinkModel | None = None) -> MultiChipPlan:
    """Split the ordered program across ``n_chips`` slave chips.

    Contiguous in program order (dependencies stay forward), minimax-balanced
    on estimated cycles over the allowed cut boundaries.  Every chip gets its
    own 64 KiB store image; descriptors are re-based, packets are not.
    """
    if n_chips < 1:
        raise isa.IsaError("need at least one chip")
    link = link or LinkModel()
    steps = program.steps
    buffers = program.memmap.buffers

    def step_cycles(step: dict) -> int:
        return program.segments[step["segment"]].est_cycles if step["kind"] == "isa" else 0

    groups = _balanced_groups(len(steps), n_chips,
                              [step_cycles(s) for s in steps],
                              {i for i in range(1, len(steps))
                               if _cut_allowed(program, steps[i])})

    chips: list[ChipPlan] = []
    chip_reads: list[dict[str, tuple[int, int]]] = []
    chip_writes: list[dict[str, tuple[int, int]]] = []
    chip_events: list[list[tuple[int, str, str, int, int]]] = []
    for chip_id, indices in enumerate(groups):
        needed: dict[str, compiler.Buffer] = {}
        reads_by: dict[str, tuple[int, int]] = {}
        writes_by: dict[str, tuple[int, int]] = {}
        events: list[tuple[int, str, str, int, int]] = []
        for i in indices:
            step = steps[i]
            if step["kind"] == "host":
                reads, writes = _host_touches(step)
            else:
                reads, writes = _seg_touches(program.segments[step["segment"]])
            for addr, nbytes in reads:
                buf = _buffer_at(buffers, addr)
                needed.setdefault(buf.name, buf)
                lo, hi = reads_by.get(buf.name, (addr, addr + nbytes))
                reads_by[buf.name] = (min(lo, addr), max(hi, addr + nbytes))
                events.append((i, "read", buf.name, addr, addr + nbytes))
            for addr, nbytes in writes:
                buf = _buffer_at(buffers, addr)
                needed.setdefault(buf.name, buf)
                lo, hi = writes_by.get(buf.name, (addr, addr + nbytes))
                writes_by[buf.name] = (min(lo, addr), max(hi, addr + nbytes))
                events.append((i, "write", buf.name, addr, addr + nbytes))

        # chip-local image: same buffer order as the original layout
        mm = compiler.MemoryMap()
        for buf in sorted(needed.values(), key=lambda b: b.addr):
            mm.alloc(buf.name, buf.size, buf.align, buf.kind)
        local = {b.name: b for b in mm.buffers}
        delta = {name: lb.addr - program.memmap[name].addr
                 for name, lb in local.items()}

        def delta_of(addr: int) -> int:
            return delta[_buffer_at(buffers, addr).name]

        chip = ChipPlan(chip_id=chip_id, route=route_byte(chip_id))
        for i in indices:
            step = steps[i]
            if step["kind"] == "host":
                chip.steps.append(("host", _remap_host_step(step, delta_of)))
            else:
                seg = program.segments[step["segment"]]
                descs = [_remap_descriptor(raw, delta_of) for raw in seg.descriptors]
                remapped = compiler.Segment(index=len(chip.steps), name=seg.name,
                                            macros=seg.macros, descriptors=descs,
                                            packets=seg.packets, tokens=seg.tokens)
                chip.steps.append(("isa", remapped))
                chip.stage_cycles += seg.est_cycles
        chip.buffers = dict(local)
        chips.append(chip)
        chip_reads.append(reads_by)
        chip_writes.append(writes_by)
        chip_events.append(events)

    plan = MultiChipPlan(program=program, chips=chips, link=link,
                         chip_reads=chip_reads, chip_writes=chip_writes,
                         chip_events=chip_events)
    _derive_links(plan)
    return plan


def _derive_links(plan: MultiChipPlan) -> None:
    """Create one LINK per (producer chip, consumer chip, buffer range).

    Links always point forward because the split is contiguous in program
    order and the single-chip program is sequentially correct.  The payload
    is the intersection of the producer's write extent with the consumer's
    read extent -- the consumer never needs bytes it does not read.
    """
    seen: set[tuple[int, int, str, int, int]] = set()
    for consumer, reads in enumerate(plan.chip_reads):
        for bufname, (rs, re) in reads.items():
            for producer, writes in enumerate(plan.chip_writes):
                if producer == consumer or bufname not in writes:
                    continue
                ws, we = writes[bufname]
                lo, hi = max(ws, rs), min(we, re)
                if lo >= hi:
                    continue
                buf = plan.program.memmap[bufname]
                offset = lo - buf.addr
                nbytes = hi - lo
                key = (producer, consumer, bufname, offset, nbytes)
                if key in seen:
                    continue
                seen.add(key)
                src_buf = plan.chips[producer].buffers[bufname]
                dst_buf = plan.chips[consumer].buffers[bufname]
                plan.chips[producer].links_out.append(Link(
                    src_chip=producer, dst_chip=consumer, buffer=bufname,
                    offset=offset, nbytes=nbytes,
                    src_addr=src_buf.addr + offset, dst_addr=dst_buf.addr + offset))


# ---------------------------------------------------------------------------
# Execution: the multi-chip reference run (bit-exact vs the single chip)
# ---------------------------------------------------------------------------
def initial_image(built: "tiny_decoder.BuiltStep") -> ref_exec.Memory:
    """The fresh single-chip image every run starts from (weights, caches, x_in)."""
    position = len(built.tokens) - 1
    kvk, kvv = tiny_decoder.quantized_prefill(built.model, built.quant, built.tokens[:-1])
    x_i8 = tiny_decoder.quantize(built.model.embed[built.tokens[-1]], built.quant.s_x)
    return tiny_decoder.load_image(built.model, built.quant, built.layout,
                                   kvk, kvv, x_i8, position)


def build_chip_images(plan: MultiChipPlan, initial: ref_exec.Memory) -> dict[int, ref_exec.Memory]:
    """One 64 KiB store per slave, seeded from the single-chip image."""
    images: dict[int, ref_exec.Memory] = {}
    for chip in plan.chips:
        mem = ref_exec.Memory()
        for name, buf in chip.buffers.items():
            orig = plan.program.memmap[name]
            mem.load_bytes(buf.addr, initial.read_bytes(orig.addr, orig.size))
        images[chip.chip_id] = mem
    return images


@dataclass
class MultiChipRun:
    """Result of driving all slaves in order, applying links at stage ends."""

    plan: MultiChipPlan
    images: dict[int, ref_exec.Memory]
    initial: ref_exec.Memory
    results: list[ref_exec.SegmentResult] = field(default_factory=list)
    host_trace: list[dict] = field(default_factory=list)
    transfers: list[dict] = field(default_factory=list)
    faulted: bool = False
    error_code: int = 0
    message: str = ""

    @property
    def ok(self) -> bool:
        return not self.faulted

    def final_words(self, buffer_name: str, count: int) -> list[int]:
        """Words of ``buffer_name`` as they live on the chip that last wrote it."""
        owner = self._owner(buffer_name)
        buf = owner.buffers[buffer_name]
        return self.images[owner.chip_id].read_words(buf.addr, count)

    def distributed_bytes(self, buffer_name: str) -> bytes:
        """The buffer as the system sees it: per-chip written slices, in order.

        A wide buffer (acc_qkv, acc_down, acc_logits) is split column-wise
        across slaves; no single chip holds all of it.  Each chip contributes
        only the byte ranges its own steps actually wrote (the union of its
        write events, not the min/max extent -- the extent can span holes the
        chip never touched), and later chips overlay earlier ones in program
        order.
        """
        buf = self.plan.program.memmap[buffer_name]
        # the system view starts from the initial image (weights, prefilled
        # KV history, token embedding) and overlays every program write
        out = bytearray(self.initial.read_bytes(buf.addr, buf.size))
        for chip in self.plan.chips:
            for _gidx, kind, name, ws, we in self.plan.chip_events[chip.chip_id]:
                if kind != "write" or name != buffer_name:
                    continue
                base = chip.buffers[buffer_name].addr + (ws - buf.addr)
                out[ws - buf.addr:we - buf.addr] = \
                    self.images[chip.chip_id].read_bytes(base, we - ws)
        return bytes(out)

    def written_ranges(self, buffer_name: str) -> list[tuple[int, int, int]]:
        """(chip_id, offset, nbytes) actually written, for coverage checks."""
        out = []
        for chip in self.plan.chips:
            ranges = sorted((ws, we) for g, kind, name, ws, we
                            in self.plan.chip_events[chip.chip_id]
                            if kind == "write" and name == buffer_name)
            merged: list[list[int]] = []
            for ws, we in ranges:
                if merged and ws <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], we)
                else:
                    merged.append([ws, we])
            base = self.plan.program.memmap[buffer_name].addr
            out.extend((chip.chip_id, ws - base, we - ws) for ws, we in merged)
        return out

    def _owner(self, buffer_name: str) -> ChipPlan:
        owner = self.plan.chips[0]
        for chip in self.plan.chips:
            if buffer_name in self.plan.chip_writes[chip.chip_id]:
                owner = chip
        return owner


def run_multichip(plan: MultiChipPlan, initial: ref_exec.Memory) -> MultiChipRun:
    """Drive the slaves in chip order; push every link at each stage boundary.

    Because the split is contiguous in program order, all dependencies flow
    from lower to higher chip ids, so a single ordered pass plus the link
    copies reproduces the single-chip dataflow bit-exactly.
    """
    images = build_chip_images(plan, initial)
    run = MultiChipRun(plan=plan, images=images, initial=initial)
    states: dict[int, ref_exec.V2State] = {}
    for chip in plan.chips:
        mem = images[chip.chip_id]
        for kind, payload in chip.steps:
            if kind == "host":
                run.host_trace.append(apply_host_step(mem, payload))
                continue
            state = states.setdefault(chip.chip_id, ref_exec.V2State())
            res = ref_exec.execute_segment(mem, payload.descriptors, payload.packets,
                                           state=state, mode=plan.program.isa_level)
            run.results.append(res)
            if res.halted or res.blocked:
                run.faulted = True
                run.error_code = res.error_code
                run.message = res.message
                return run
        for lk in chip.links_out:
            src = images[chip.chip_id]
            dst = images[lk.dst_chip]
            dst.load_bytes(lk.dst_addr, src.read_bytes(lk.src_addr, lk.nbytes))
            run.transfers.append({"src_chip": lk.src_chip, "dst_chip": lk.dst_chip,
                                  "buffer": lk.buffer, "nbytes": lk.nbytes})
    return run


# ---------------------------------------------------------------------------
# Scalability model
# ---------------------------------------------------------------------------
WEIGHT_BUFFERS = ("w_qkv_t", "w_o_t", "w1_t", "w2_t", "wv_t")


def weight_bytes(program: compiler.Program) -> int:
    """Bytes of weights one group of slaves has to hold (per group, not total)."""
    return sum(program.memmap[name].size for name in WEIGHT_BUFFERS)


def scalability_table(program: compiler.Program,
                      chip_counts: tuple[int, ...] = (1, 2, 4, 8),
                      link: LinkModel | None = None,
                      store_budget: int | None = None) -> dict:
    """Speedup / efficiency for every layout of N chips.

    ``groups == 1`` is one deep pipeline (latency-optimal); ``groups == G``
    is G data-parallel pipelines of N/G chips (throughput-optimal, weights
    replicated G times).  The master is not counted in N: each round it
    dispatches one token embedding per group and gathers one logits vector
    per group, so the master port bounds throughput at
    ``groups * t1 / master_round`` -- reported per row as ``bottleneck``.

    Storage columns (R3): ``sys_weight_bytes`` is the total weight store
    across groups (G copies), ``sys_store_bytes`` the total per-chip store
    across the whole machine including per-group activations/KV.  With a
    ``store_budget`` (bytes), rows also carry ``store_ok``.
    """
    link = link or LinkModel()
    t1 = sum(seg.est_cycles for seg in program.segments)
    x_bytes = program.memmap["x_i8"].size
    logits_bytes = program.memmap["acc_logits"].size
    w_bytes = weight_bytes(program)
    cache: dict[int, MultiChipPlan] = {}

    def plan_for(chips: int) -> MultiChipPlan:
        if chips not in cache:
            cache[chips] = partition_program(program, chips, link)
        return cache[chips]

    rows = []
    for n in chip_counts:
        for groups in sorted({g for g in (1, 2, 4, 8) if n % g == 0 and g <= n}):
            per = n // groups
            plan = plan_for(per)
            period = plan.period()
            master_round = groups * (link.transfer(x_bytes)
                                     + link.transfer(logits_bytes))
            bound = max(period, master_round)
            speedup = groups * t1 / bound
            sys_store = groups * sum(c.store_used for c in plan.chips)
            row = {
                "n_chips": n, "groups": groups, "per_pipeline": per,
                "period": period, "latency": plan.latency(),
                "master_round": master_round,
                "bottleneck": "master" if master_round > period else "pipeline",
                "speedup": round(speedup, 3),
                "efficiency": round(speedup / n, 3),
                "max_stage": max(c.stage_cycles for c in plan.chips),
                "store_used_max": max(c.store_used for c in plan.chips),
                "sys_weight_bytes": groups * w_bytes,
                "sys_store_bytes": sys_store,
            }
            if store_budget is not None:
                row["store_ok"] = sys_store <= store_budget
            rows.append(row)
    return {"t1_cycles": t1, "weight_bytes": w_bytes, "rows": rows}


def link_sensitivity(program: compiler.Program,
                     chip_counts: tuple[int, ...] = (1, 2, 4, 8),
                     overheads: tuple[int, ...] = (64, 256, 1024, 4096),
                     bandwidths: tuple[int, ...] = (1, 4)) -> dict:
    """R1: how much of the speedup claim survives slower/narrower links.

    Sweeps the two LinkModel assumptions (per-link overhead cycles and
    bytes-per-cycle) through scalability_table and reports which layouts
    flip to master-bound.  Analytic flip point at G groups of single-chip
    pipelines: ``G * (2*overhead + 64 + 512) > T1``.
    """
    rows = []
    for ov in overheads:
        for bpc in bandwidths:
            table = scalability_table(program, chip_counts, LinkModel(ov, bpc))
            for r in table["rows"]:
                rows.append({"overhead_cycles": ov, "bytes_per_cycle": bpc, **r})
    return {"t1_cycles": sum(s.est_cycles for s in program.segments),
            "rows": rows}


def master_bind_overhead(program: compiler.Program, groups: int = 8) -> int:
    """Smallest per-link overhead that makes the master port the bottleneck.

    Single-chip-per-group pipelines carry no inter-chip links, so their
    period stays T1; the master binds once
    ``groups * (2*ov + |x_i8| + |acc_logits|) > T1``.
    """
    x_bytes = program.memmap["x_i8"].size
    logits_bytes = program.memmap["acc_logits"].size
    t1 = sum(seg.est_cycles for seg in program.segments)
    return (t1 // groups - x_bytes - logits_bytes + 1) // 2 + 1
