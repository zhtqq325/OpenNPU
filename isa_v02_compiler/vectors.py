"""Emit RTL test vectors for compiled segments (spec/vector_format.json layout).

One directory per case, exactly as the RTL testbench expects:

    mem.hex     16384 lines, one 8-digit 32-bit little-endian word (address 0 first)
    desc.hex       16 lines, one 32-digit 128-bit descriptor (MSB hex digit first)
    pkt.hex         8 lines, one 128-digit 512-bit packet (MSB hex digit first)
    expect.hex      N lines, the golden words of every ``region=`` in order
    meta.txt        key=value (name, pkt_count, expect_*, max_run, region=)
    desc.txt        free-form dump, never parsed

A case is one compiled *segment*: the 64 KiB image is the pre-state of that
segment inside the full decode step (weights, KV cache and - for the ACCUM
continuation cases - the partial sums written by the previous segment), so the
case can be replayed on the RTL core with a reset between segments.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import compiler, isa, ref_exec
from .isa import DESC_DEPTH, PKT_DEPTH

MEM_WORDS = isa.MEM_BYTES // 4


def case_name(segment: compiler.Segment) -> str:
    """Filesystem-friendly case name derived from the first macro."""
    raw = segment.macros[0].name.replace(".", "_")
    return "".join(ch if ch.isalnum() or ch in "_" else "_" for ch in raw)


def regions_for(segment: compiler.Segment) -> list[tuple[int, int]]:
    """Output regions a segment is allowed to write: (byte base, int32 words)."""
    out: list[tuple[int, int]] = []
    for macro in segment.macros:
        desc = macro.desc
        if desc is None:                            # v0.2 control packet: no writes
            continue
        if isinstance(desc, isa.GemmDescriptor):
            region = (desc.base_c, desc.m * desc.n)  # m rows x n words, contiguous
        else:
            region = (desc.base_o, desc.d)
        if region not in out:
            out.append(region)
    return out


def select_cases(program: compiler.Program, include_all: bool = False) -> list[int]:
    """Curated coverage: first segment of every macro chain, every ACCUM
    continuation, and the last QKV tile (non-zero B offset)."""
    if include_all:
        return [seg.index for seg in program.segments]
    picked: list[int] = []
    seen_first: set[str] = set()
    seen_cont: set[str] = set()
    for seg in program.segments:
        base = seg.macros[0].name.split(".")[0]
        if base not in seen_first:
            picked.append(seg.index)
            seen_first.add(base)
        elif seg.macros[0].chain_pos > 0 and base not in seen_cont:
            picked.append(seg.index)
            seen_cont.add(base)
    last_qkv = [seg.index for seg in program.segments if seg.macros[0].name.startswith("qkv.")]
    if last_qkv and last_qkv[-1] not in picked:
        picked.append(last_qkv[-1])
    return picked


def _fmt_mem(snapshot: bytes) -> str:
    words = np.frombuffer(snapshot, dtype="<u4")
    return "".join(f"{int(w):08x}\n" for w in words)


def _meta(segment: compiler.Segment, result: ref_exec.SegmentResult,
          regions: Sequence[tuple[int, int]]) -> str:
    lines = [
        f"name={case_name(segment)}",
        f"pkt_count={len(segment.packets)}",
        "expect_error=0",
        "expect_error_code=0",
        f"expect_done_mask=0x{result.done_mask:04x}",
        "expect_idle=1",
        f"max_run={max(2000, segment.est_cycles * 3)}",
        "expect_final_fe_state=0",
    ]
    lines += [f"region=0x{base:04x}:{words}" for base, words in regions]
    return "\n".join(lines) + "\n"


def _desc_txt(segment: compiler.Segment) -> str:
    lines = [f"# {case_name(segment)}  segment {segment.index}: {segment.name}",
             f"# packets={len(segment.packets)} est_cycles={segment.est_cycles}"]
    for i, (pkt, macro) in enumerate(zip(segment.packets, segment.macros)):
        desc = macro.desc
        if desc is None:
            body = f"OP{int(pkt.opcode)} (v0.2 control payload)"
        elif isinstance(desc, isa.GemmDescriptor):
            body = (f"GEMM a=0x{desc.base_a:04x} b=0x{desc.base_b:04x} c=0x{desc.base_c:04x} "
                    f"m={desc.m} n={desc.n} k={desc.k} sa={desc.stride_a} "
                    f"sb={desc.stride_b} sc={desc.stride_c}")
        else:
            body = (f"ATTN q=0x{desc.base_q:04x} k=0x{desc.base_k:04x} v=0x{desc.base_v:04x} "
                    f"o=0x{desc.base_o:04x} d={desc.d} s={desc.s} sk={desc.stride_k} "
                    f"sv={desc.stride_v}")
        lines.append(f"pkt[{i}] {macro.name}: {body} accum={int(pkt.accum)} "
                     f"dep=0x{pkt.dep_mask:04x} token={pkt.comp_token}")
    return "\n".join(lines) + "\n"


def emit_case(program: compiler.Program, index: int, snapshot: bytes, out_root: Path) -> Path:
    segment = program.segments[index]
    mem = ref_exec.Memory()
    mem.restore(snapshot)
    result = ref_exec.execute_segment(mem, segment.descriptors, segment.packets)
    if result.halted or result.blocked:
        raise RuntimeError(
            f"{segment.name}: segment does not complete cleanly "
            f"(error={isa.err_name(result.error_code)}, blocked={result.blocked})")

    regions = regions_for(segment)
    expect: list[int] = []
    for base, words in regions:
        expect.extend(mem.read_words(base, words))

    case_dir = out_root / case_name(segment)
    case_dir.mkdir(parents=True, exist_ok=True)
    case_dir.joinpath("mem.hex").write_text(_fmt_mem(snapshot))
    case_dir.joinpath("desc.hex").write_text(
        "".join(f"{d}\n" for d in segment.desc_hex() + ["0" * 32] * (DESC_DEPTH - len(segment))))
    case_dir.joinpath("pkt.hex").write_text(
        "".join(p + "\n" for p in segment.packet_hex() + ["0" * 128] * (PKT_DEPTH - len(segment))))
    case_dir.joinpath("expect.hex").write_text("".join(f"{w:08x}\n" for w in expect))
    case_dir.joinpath("meta.txt").write_text(_meta(segment, result, regions))
    case_dir.joinpath("desc.txt").write_text(_desc_txt(segment))
    return case_dir


def emit(program: compiler.Program, snapshots: dict[int, bytes], out_dir: Path,
         indices: Iterable[int] | None = None) -> list[Path]:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    indices = list(indices if indices is not None else select_cases(program))
    written = []
    for index in indices:
        if index not in snapshots:
            raise KeyError(f"no memory snapshot for segment {index}; "
                           f"pass snapshot_segments={{...}} to run_plan")
        written.append(emit_case(program, index, snapshots[index], out_root))
    (out_root / "index.txt").write_text(
        "".join(f"{case_name(program.segments[i])}\tsegment={i}\t{program.segments[i].name}\n"
                for i in indices))
    return written


# ---------------------------------------------------------------------------
# Format validation (mirrors spec/vector_format.json)
# ---------------------------------------------------------------------------
def validate_case(case_dir: Path) -> list[str]:
    case_dir = Path(case_dir)
    problems: list[str] = []
    for name in ("mem.hex", "desc.hex", "pkt.hex", "expect.hex", "meta.txt"):
        if not (case_dir / name).is_file():
            problems.append(f"{name}: missing")
    if problems:
        return problems

    mem = (case_dir / "mem.hex").read_text().split()
    if len(mem) != MEM_WORDS:
        problems.append(f"mem.hex: {len(mem)} lines, expected {MEM_WORDS}")
    for line in mem[:4] + mem[-4:]:
        if len(line) != 8:
            problems.append(f"mem.hex: word {line!r} is not 8 hex digits")
            break

    desc = (case_dir / "desc.hex").read_text().split()
    if len(desc) != DESC_DEPTH:
        problems.append(f"desc.hex: {len(desc)} lines, expected {DESC_DEPTH}")
    for line in desc:
        if len(line) != 32:
            problems.append(f"desc.hex: descriptor {line!r} is not 32 hex digits")
            break

    pkt = (case_dir / "pkt.hex").read_text().split()
    if len(pkt) != PKT_DEPTH:
        problems.append(f"pkt.hex: {len(pkt)} lines, expected {PKT_DEPTH}")
    for line in pkt:
        if len(line) != isa.PKT_BYTES * 2:
            problems.append(f"pkt.hex: packet {line[:16]}... is not {isa.PKT_BYTES * 2} digits")
            break

    meta = {}
    regions = []
    for line in (case_dir / "meta.txt").read_text().splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition("=")
        if key == "region":
            base, words = value.split(":")
            regions.append((int(base, 16), int(words)))
        else:
            meta[key] = value
    for key in ("name", "pkt_count", "expect_done_mask", "region"):
        if key == "region":
            if not regions:
                problems.append("meta.txt: no region= entry")
        elif key not in meta:
            problems.append(f"meta.txt: missing {key}")

    expect = (case_dir / "expect.hex").read_text().split()
    want = sum(words for _base, words in regions)
    if len(expect) != want:
        problems.append(f"expect.hex: {len(expect)} words, regions declare {want}")
    for line in expect:
        if len(line) != 8:
            problems.append(f"expect.hex: word {line!r} is not 8 hex digits")
            break
    if int(meta.get("pkt_count", "0")) > PKT_DEPTH:
        problems.append(f"pkt_count={meta['pkt_count']} exceeds the queue depth {PKT_DEPTH}")

    # every expected region must lie inside the store and be word aligned
    for base, words in regions:
        if base % 4 or base + 4 * words > isa.MEM_BYTES:
            problems.append(f"region 0x{base:04x}:{words} is out of range or misaligned")
    return problems
