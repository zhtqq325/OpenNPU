"""Command line entry point: ``python -m isa_v01_compiler <command>``.

    check     spec/codec self-check only
    build     compile the decode step, execute it, write program.bin + manifest
    vectors   write RTL test vectors for the compiled segments
    all       check + build + vectors (the default)

Everything is written under ``--out`` and nothing outside this package is
touched; the compiler never modifies isa_v01_rtl/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import compiler, isa, tiny_decoder, vectors


def cmd_check(_args: argparse.Namespace) -> int:
    isa.self_check()
    built = tiny_decoder.prepare()
    problems = compiler.validate_program(built.program)
    for problem in problems:
        print(f"  program: {problem}")
    print(f"isa codec self-check: OK ({len(isa.GAPS)} documented capability gaps)")
    print(f"program validation: {'OK' if not problems else 'FAILED'}")
    return 0 if not problems else 1


def _print_report(report: dict) -> None:
    stats = report["stats"]
    print(f"  packets           {stats['packets']} "
          f"(gemm {stats['gemm_packets']}, attn {stats['attn_packets']})")
    print(f"  segments          {stats['segments']} (max {stats['max_packets_per_segment']} packets)")
    print(f"  packet stream     {stats['packet_bytes']} B")
    print(f"  store used        {stats['store_used_bytes']} / {isa.MEM_BYTES} B")
    print(f"  est. cycles       {stats['est_cycles']} per token")
    temp = report["temperature"]
    print(f"  temperature       mismatch factor {temp['mismatch_factor']:.6f} "
          f"(1.0 = matches 1/sqrt(D) softmax)")
    clip = report["clipping"]
    print(f"  clipped operands  q={clip['q']:.3%} k={clip['k']:.3%} v={clip['v']:.3%} "
          f"kv={clip['kv_cache']:.3%}")
    print("  error vs float golden (logits):")
    for key, value in report["errors"].items():
        print(f"    {key:36s} max={value['max_abs']:.4f} rel_rms={value['relative_rms']:.4f} "
              f"cos={value['cosine']:.5f} top1={value['top1_match']}")
    out = report["outputs"]
    print(f"  argmax            golden={out['golden_top1']} hw={out['hw_top1']} "
          f"golden_top5={out['golden_top5']} hw_top5={out['hw_top5']}")


def _build(args: argparse.Namespace) -> tuple[dict, Path]:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = tiny_decoder.evaluate(seed=args.seed, policy=args.policy)
    program = result["program"]
    written = compiler.write_artifacts(program, out)
    (out / "report.json").write_text(json.dumps(result["report"], indent=1) + "\n")
    print(f"[build] {written['program']}")
    print(f"[build] {written['manifest']}")
    print(f"[build] {written['descriptors']}/ ({len(program.segments)} tables)")
    _print_report(result["report"])
    return result, out


def cmd_build(args: argparse.Namespace) -> int:
    isa.self_check()
    _build(args)
    return 0


def cmd_vectors(args: argparse.Namespace) -> int:
    isa.self_check()
    built = tiny_decoder.prepare(seed=args.seed, policy=args.policy)
    indices = vectors.select_cases(built.program, include_all=args.all)
    position = len(built.tokens) - 1
    mem = tiny_decoder.load_image(
        built.model, built.quant, built.layout,
        *tiny_decoder.quantized_prefill(built.model, built.quant, built.tokens[:-1]),
        tiny_decoder.quantize(built.model.embed[built.tokens[-1]], built.quant.s_x),
        position=position)
    run = tiny_decoder.run_plan(built.program, mem, snapshot_segments=indices)
    if run.faulted:
        print("program faulted; cannot emit vectors", file=sys.stderr)
        return 1

    out = Path(args.out)
    cases = vectors.emit(built.program, run.snapshots, out, indices)
    problems = 0
    for case in cases:
        issues = vectors.validate_case(case)
        if issues:
            problems += len(issues)
            print(f"  INVALID {case.name}: {issues}")
    print(f"[vectors] {len(cases)} case(s) under {out}  "
          f"({'OK' if not problems else 'FAILED'})")
    for case, index in zip(cases, indices):
        seg = built.program.segments[index]
        print(f"    {case.name:22s} packets={len(seg)} "
              f"descs={len(seg.descriptors)} est_cycles={seg.est_cycles}")
    return 0 if not problems else 1


def cmd_all(args: argparse.Namespace) -> int:
    isa.self_check()
    _build(args)
    ns = argparse.Namespace(**vars(args))
    ns.out = str(Path(args.out) / "vectors")
    return cmd_vectors(ns)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="isa_v01_compiler", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="all",
                        choices=("check", "build", "vectors", "all"))
    parser.add_argument("--out", default="build", help="output directory (default: build)")
    parser.add_argument("--seed", type=int, default=20240101, help="model/weight seed")
    parser.add_argument("--policy", default="balanced",
                        choices=("balanced", "kv-calibrated"),
                        help="attention operand scale policy")
    parser.add_argument("--all", action="store_true",
                        help="vectors: emit every segment, not the curated subset")
    args = parser.parse_args(argv)
    handler = {"check": cmd_check, "build": cmd_build,
               "vectors": cmd_vectors, "all": cmd_all}[args.command]
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
