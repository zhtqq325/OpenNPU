"""Command line entry point: ``python -m isa_v02_compiler <command>``.

    check     spec/codec self-check only
    build     compile the decode step, execute it, write program.bin + manifest
    vectors   write RTL test vectors for the compiled segments
    v02       compile + run the two GQA / int8-KV configurations
    all       check + build + vectors + v02 (the default)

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
    problems = compiler.validate_program(tiny_decoder.prepare().program)
    for problem in problems:
        print(f"  program: {problem}")
    v02_problems: list[str] = []
    for name in tiny_decoder.GQA_CONFIGS:
        built = tiny_decoder.prepare_v2(name)
        v02_problems.extend(f"{name}: {p}" for p in
                            compiler.validate_program(built.program))
        code = built.program.header.check()
        if code != isa.Err.NONE:
            v02_problems.append(f"{name}: page not admissible ({isa.err_name(code)})")
    for problem in v02_problems:
        print(f"  v02 program: {problem}")
    print(f"isa codec self-check: OK ({len(isa.GAPS)} v0.1 + "
          f"{len(isa.GAPS_V02)} v0.2 documented capability gaps)")
    print(f"program validation: {'OK' if not problems else 'FAILED'}")
    print(f"v0.2 programs: {'OK' if not v02_problems else 'FAILED'} "
          f"(caps 0x{isa.CAPS2_MODEL:08x}: {', '.join(isa.caps2_names(isa.CAPS2_MODEL))})")
    return 0 if not problems and not v02_problems else 1


def _print_report(report: dict) -> None:
    stats = report["stats"]
    batch = int(report["config"].get("batch", 1))
    print(f"  packets           {stats['packets']} "
          f"(gemm {stats['gemm_packets']}, attn {stats['attn_packets']})")
    print(f"  segments          {stats['segments']} (max {stats['max_packets_per_segment']} packets)")
    print(f"  packet stream     {stats['packet_bytes']} B")
    print(f"  store used        {stats['store_used_bytes']} / {isa.MEM_BYTES} B")
    per_token = stats["est_cycles"] / batch
    label = f"per token (batch {batch})" if batch > 1 else "per token"
    print(f"  est. cycles       {stats['est_cycles']} total, "
          f"{per_token:.0f} {label}")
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
    if batch > 1:
        for row in out["per_row"]:
            print(f"  row {row['row']} argmax     golden={row['golden_top1']} "
                  f"hw={row['hw_top1']} golden_top5={row['golden_top5']} "
                  f"hw_top5={row['hw_top5']}")
        print(f"  top1 all rows     {out['top1_match_all']}")
    else:
        print(f"  argmax            golden={out['golden_top1']} hw={out['hw_top1']} "
              f"golden_top5={out['golden_top5']} hw_top5={out['hw_top5']}")


def _build(args: argparse.Namespace) -> tuple[dict, Path]:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = tiny_decoder.evaluate(seed=args.seed, policy=args.policy,
                                   batch=args.batch)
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
    built = tiny_decoder.prepare(seed=args.seed, policy=args.policy,
                                 batch=args.batch)
    indices = vectors.select_cases(built.program, include_all=args.all)
    mem = tiny_decoder.build_image(built.layout, built.quant, built.model,
                                   built.tokens)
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
    code = cmd_vectors(ns)
    if code:
        return code
    ns.out = str(Path(args.out) / "v02")
    return cmd_v02(ns)


def _print_v02(report: dict) -> None:
    cfg = report["config"]
    stats = report["stats"]
    print(f"  {cfg['name']}: {cfg['heads']}q/{cfg['kv_heads']}kv heads "
          f"(q_per_kv {cfg['q_per_kv']}), D={cfg['head_dim']}, "
          f"kv stride {cfg['token_stride']} B")
    print(f"  packets {stats['packets']} (gemm {stats['gemm_packets']}, "
          f"attn {stats['attn_packets']}, ctrl {stats['control_packets']}), "
          f"segments {stats['segments']}, store {stats['store_used_bytes']} B")
    temp = report["temperature"]
    print(f"  temperature mismatch factor {temp['mismatch_factor']:.9f} "
          f"(k_scale bf16 {temp['k_scale_bf16']:.8f})")
    for key in ("logits_vs_golden", "attn_vs_golden"):
        err = report["errors"][key]
        print(f"  {key:20s} max={err['max_abs']:.4f} rel_rms={err['relative_rms']:.4f} "
              f"cos={err['cosine']:.6f} top1={err['top1_match']}")
    out = report["outputs"]
    print(f"  argmax golden={out['golden_top1']} hw={out['hw_top1']}")


def cmd_v02(args: argparse.Namespace) -> int:
    isa.self_check()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in tiny_decoder.GQA_CONFIGS:
        result = tiny_decoder.evaluate_v2(name, seed=args.seed)
        program = result["program"]
        sub = out / name
        written = compiler.write_artifacts(program, sub)
        (sub / "report.json").write_text(json.dumps(result["report"], indent=1) + "\n")
        report[name] = result["report"]
        print(f"[v02] {name}: {written['program']}")
        _print_v02(result["report"])
    (out / "v02_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="isa_v02_compiler", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="all",
                        choices=("check", "build", "vectors", "v02", "all"))
    parser.add_argument("--out", default="build", help="output directory (default: build)")
    parser.add_argument("--seed", type=int, default=20240101, help="model/weight seed")
    parser.add_argument("--policy", default="balanced",
                        choices=("balanced", "kv-calibrated"),
                        help="attention operand scale policy")
    parser.add_argument("--batch", type=int, default=1,
                        help="build/vectors: stack B independent decode rows "
                             "(m-row GEMMs, batch=8 fits the 64 KiB store)")
    parser.add_argument("--all", action="store_true",
                        help="vectors: emit every segment, not the curated subset")
    args = parser.parse_args(argv)
    handler = {"check": cmd_check, "build": cmd_build, "vectors": cmd_vectors,
               "v02": cmd_v02, "all": cmd_all}[args.command]
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
