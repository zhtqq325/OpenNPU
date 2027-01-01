"""Command line entry point: ``python -m isa_v02_compiler <command>``.

    check     spec/codec self-check only
    build     compile the decode step, execute it, write program.bin + manifest
    vectors   write RTL test vectors for the compiled segments
    v02       compile + run the two GQA / int8-KV configurations
    multichip master-slave scale-out: partition, bit-exact run, scaling table
    all       check + build + vectors + v02 (the default)

Everything is written under ``--out`` and nothing outside this package is
touched; the compiler never modifies isa_v01_rtl/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import compiler, isa, tiny_decoder, vectors, multichip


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


def cmd_multichip(args: argparse.Namespace) -> int:
    isa.self_check()
    built = tiny_decoder.prepare(seed=args.seed, policy=args.policy)
    initial = multichip.initial_image(built)
    table = multichip.scalability_table(built.program, tuple(args.chips))

    # bit-exactness at the reference width: every buffer the multi-chip run
    # writes must match the single-chip golden byte for byte
    golden, _ = built.run()
    plan = multichip.partition_program(built.program, args.verify)
    run = multichip.run_multichip(plan, initial)
    diverged = []
    buffers = sorted({name for chip in plan.chips
                      for name in plan.chip_writes[chip.chip_id]})
    for name in buffers:
        buf = built.program.memmap[name]
        if run.distributed_bytes(name) != golden.read_bytes(buf.addr, buf.size):
            diverged.append(name)
    problems = plan.validate()
    ok = run.ok and not diverged and not problems

    flip = multichip.master_bind_overhead(built.program, groups=max(args.chips))
    report = {"t1_cycles": table["t1_cycles"], "rows": table["rows"],
              "weight_bytes": table["weight_bytes"],
              "master_bind_overhead": flip,
              "sensitivity": multichip.link_sensitivity(
                  built.program, tuple(args.chips),
                  overheads=(64, 256, 1024, 4096))["rows"],
              "verify": {"n_chips": args.verify, "buffers": len(buffers),
                         "diverged": diverged, "problems": problems,
                         "fault": run.message, "ok": ok}}
    out = Path(args.out) / "multichip"
    out.mkdir(parents=True, exist_ok=True)
    (out / "multichip.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"[multichip] t1={table['t1_cycles']} cyc; verify n={args.verify}: "
          f"{len(buffers)} buffers bit-exact, {len(plan.chips)} slaves, "
          f"{sum(len(c.links_out) for c in plan.chips)} links "
          f"({'OK' if ok else 'FAILED'})")
    for row in table["rows"]:
        print(f"  N={row['n_chips']} G={row['groups']} "
              f"period={row['period']:6d} latency={row['latency']:6d} "
              f"speedup={row['speedup']:5.3f}x eff={row['efficiency']:.3f} "
              f"store={row['sys_store_bytes']:7d}B "
              f"({'master' if row['bottleneck'] == 'master' else 'pipe'})")
    # R1/R3 evidence: how the claim holds under slower links, and what the
    # G-group replication costs in total store
    slow = multichip.scalability_table(
        built.program, (max(args.chips),), multichip.LinkModel(256, 1))
    slow_row = [r for r in slow["rows"] if r["groups"] == 1][0]
    print(f"[multichip] R1 link sensitivity: 4x slower links -> N={slow_row['n_chips']} "
          f"G=1 speedup {slow_row['speedup']:.3f}x; master binds above "
          f"overhead={flip} cyc/link")
    print(f"[multichip] R3 replication: weights={table['weight_bytes']}B/group, "
          f"G=8 total store="
          f"{[r for r in table['rows'] if r['groups'] == min(8, max(args.chips))][0]['sys_store_bytes']}B")
    print(f"[multichip] {out / 'multichip.json'}")
    return 0 if ok else 1


def _chip_counts(text: str) -> tuple[int, ...]:
    counts = tuple(sorted({int(part) for part in text.split(",") if part.strip()}))
    if not counts or any(n < 1 for n in counts):
        raise argparse.ArgumentTypeError(f"bad chip counts: {text}")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="isa_v02_compiler", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="all",
                        choices=("check", "build", "vectors", "v02",
                                 "multichip", "all"))
    parser.add_argument("--out", default="build", help="output directory (default: build)")
    parser.add_argument("--seed", type=int, default=20240101, help="model/weight seed")
    parser.add_argument("--policy", default="balanced",
                        choices=("balanced", "kv-calibrated"),
                        help="attention operand scale policy")
    parser.add_argument("--all", action="store_true",
                        help="vectors: emit every segment, not the curated subset")
    parser.add_argument("--chips", default="1,2,4,8", type=_chip_counts,
                        help="multichip: comma-separated slave counts to tabulate")
    parser.add_argument("--verify", type=int, default=4,
                        help="multichip: slave count for the bit-exact run")
    args = parser.parse_args(argv)
    handler = {"check": cmd_check, "build": cmd_build, "vectors": cmd_vectors,
               "v02": cmd_v02, "multichip": cmd_multichip, "all": cmd_all}[args.command]
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
