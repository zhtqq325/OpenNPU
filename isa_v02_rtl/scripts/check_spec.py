#!/usr/bin/env python3
"""Validate spec/isa_v01.json against the RTL.

The spec is meant to be the machine-readable contract for compiler-side tasks,
so it must not drift from the hardware. Every entry that carries an "rtl" name is
compared with the value parsed out of rtl/isa_v01_pkg.sv, every field's lsb/msb
is checked against its RTL constant, and the softmax LUT in the spec is compared
entry by entry with rtl/luts/isa_v01_exp_lut.svh.

Exit status 0 means the spec and the RTL agree.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "rtl" / "isa_v01_pkg.sv"
LUT = ROOT / "rtl" / "luts" / "isa_v01_exp_lut.svh"
SPEC = ROOT / "spec" / "isa_v01.json"

_LITERAL = re.compile(r"^(\d+)'([hdb])([0-9a-fA-F_]+)$")


def eval_sv(expr: str, env: dict) -> int:
    """Evaluate the small subset of SystemVerilog constant expressions we use."""
    e = expr.strip()
    lit = _LITERAL.match(e)
    if lit:
        return int(lit.group(3).replace("_", ""), {"h": 16, "d": 10, "b": 2}[lit.group(2)])

    def substitute(match):
        name = match.group(0)
        if name not in env:
            raise KeyError(name)
        return str(env[name])

    expanded = re.sub(r"[A-Za-z_]\w*", substitute, e)
    if not re.fullmatch(r"[0-9+\-*/()<> ]+", expanded):
        raise ValueError(f"unsupported expression: {expr!r}")
    return int(eval(expanded))  # noqa: S307 - digits and operators only


def parse_pkg(text: str) -> dict:
    env: dict = {}
    pattern = re.compile(
        r"localparam\s+(?:\[[^\]]*\]\s+)?(?:integer\s+)?([A-Za-z_]\w*)\s*=\s*([^;]+);")
    for name, expr in pattern.findall(text):
        try:
            env[name] = eval_sv(expr, env)
        except (KeyError, ValueError):
            # forward references and commented-out constructs are not needed here
            continue
    return env


def parse_lut(text: str) -> list:
    entries = {}
    for idx, val in re.findall(r"6'd(\d+):\s*isa_v01_exp_lut\s*=\s*32'd(\d+);", text):
        entries[int(idx)] = int(val)
    return [entries[i] for i in sorted(entries)]


class Checker:
    def __init__(self, env: dict):
        self.env = env
        self.errors: list[str] = []
        self.count = 0

    def compare(self, where: str, name: str, value) -> None:
        self.count += 1
        if name not in self.env:
            self.errors.append(f"{where}: RTL constant {name!r} not found")
            return
        if self.env[name] != value:
            self.errors.append(
                f"{where}: spec {name}={value} but RTL has {self.env[name]}")

    def walk(self, node, path: str = "") -> None:
        if isinstance(node, dict):
            if "rtl" in node and isinstance(node["rtl"], str):
                self.compare(path or node["rtl"], node["rtl"], node.get("value"))
            if "rtl_lsb" in node and isinstance(node["rtl_lsb"], str):
                self.compare(f"{path}.lsb", node["rtl_lsb"], node["lsb"])
                if node["msb"] != node["lsb"] + node["width"] - 1:
                    self.errors.append(f"{path}: msb != lsb + width - 1")
            for key, value in node.items():
                if key in ("rtl", "rtl_lsb", "value", "lut"):
                    continue
                self.walk(value, f"{path}.{key}" if path else key)
        elif isinstance(node, list):
            for i, value in enumerate(node):
                self.walk(value, f"{path}[{i}]")

    def fields(self, container: str, fields: list, total_bits: int) -> None:
        """Field tables must tile the word without overlapping."""
        covered: dict[int, str] = {}
        for f in fields:
            name = f"{container}.{f['name']}"
            if f["msb"] >= total_bits or f["lsb"] < 0:
                self.errors.append(f"{name}: field outside the {total_bits}-bit word")
            for bit in range(f["lsb"], f["msb"] + 1):
                if bit in covered:
                    self.errors.append(f"{name}: bit {bit} overlaps {covered[bit]}")
                covered[bit] = f["name"]
        self.count += 1


def main() -> int:
    env = parse_pkg(PKG.read_text())
    lut = parse_lut(LUT.read_text())
    spec = json.loads(SPEC.read_text())

    ck = Checker(env)
    ck.walk(spec)

    if spec["attention"]["lut"] != lut:
        ck.errors.append("spec attention.lut does not match rtl/luts/isa_v01_exp_lut.svh")
    ck.count += 1

    if len(lut) != env["EXP_LUT_DEPTH"]:
        ck.errors.append(
            f"LUT has {len(lut)} entries but EXP_LUT_DEPTH is {env['EXP_LUT_DEPTH']}")

    packet = spec["packet"]
    ck.fields("packet", packet["fields"], packet["bytes"] * 8)
    ck.fields("descriptor.common", spec["descriptor"]["common_fields"],
              spec["descriptor"]["bits"])
    ck.fields("descriptor.gemm", spec["descriptor"]["gemm_fields"],
              spec["descriptor"]["bits"])
    ck.fields("descriptor.attn", spec["descriptor"]["attn_fields"],
              spec["descriptor"]["bits"])

    if ck.errors:
        print(f"spec check FAILED ({len(ck.errors)} problem(s)):")
        for err in ck.errors:
            print(f"  - {err}")
        return 1

    print(f"spec check OK: {ck.count} entries agree with rtl/isa_v01_pkg.sv "
          f"and the {len(lut)}-entry exp LUT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
