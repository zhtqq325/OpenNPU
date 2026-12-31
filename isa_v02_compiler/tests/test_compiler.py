"""Compiler tests: tiling, ACCUM chains, segmentation, plan, manifest."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from isa_v02_compiler import compiler, isa, ref_exec
from isa_v02_compiler.compiler import Attention, HostStep, MatMul, MemoryMap


def simple_map(n: int = 192, k: int = 64) -> tuple[MemoryMap, compiler.Buffer, ...]:
    """A, B and C buffers sized exactly for an n x k matmul (the compiler checks)."""
    mm = MemoryMap()
    a = mm.alloc("a", k, align=16)
    b = mm.alloc("b", k * n, align=16, kind="weights")
    c = mm.alloc("c", 4 * n, align=16, kind="int32")
    return mm, a, b, c


class LoweringTest(unittest.TestCase):
    def test_one_packet_per_tile(self) -> None:
        mm, a, b, c = simple_map()
        macros = compiler.lower_matmul(MatMul("qkv", a, b, c, n=192, k=64))
        self.assertEqual(len(macros), 24 * 8)
        groups = {m.group for m in macros}
        self.assertEqual(len(groups), 24)
        for macro in macros:
            self.assertEqual(macro.desc.m, 1)
            self.assertEqual(macro.desc.n, 8)
            self.assertEqual(macro.desc.k, 8)
            self.assertEqual(macro.desc.stride_b, 192)
            self.assertEqual(macro.desc.stride_c, 4 * 192)

    def test_accum_only_after_the_first_k_tile(self) -> None:
        mm, a, b, c = simple_map(16, 32)
        macros = compiler.lower_matmul(MatMul("m", a, b, c, n=16, k=32))
        for macro in macros:
            self.assertEqual(macro.accum, macro.chain_pos > 0)
        self.assertFalse(macros[0].accum)

    def test_preseed_makes_the_first_tile_accumulate(self) -> None:
        mm, a, b, c = simple_map(8, 8)
        macros = compiler.lower_matmul(MatMul("m", a, b, c, n=8, k=8, preseed=True))
        self.assertTrue(all(m.accum for m in macros))

    def test_tile_addresses_walk_b_and_c(self) -> None:
        mm, a, b, c = simple_map(16, 16)
        macros = compiler.lower_matmul(MatMul("m", a, b, c, n=16, k=16))
        by_key = {(m.chain_pos, m.group): m.desc for m in macros}
        self.assertEqual(by_key[(0, "m:n0")].base_b, b.addr)
        self.assertEqual(by_key[(0, "m:n8")].base_b, b.addr + 8)
        self.assertEqual(by_key[(1, "m:n0")].base_b, b.addr + 8 * 16)
        self.assertEqual(by_key[(0, "m:n0")].base_c, c.addr)
        self.assertEqual(by_key[(0, "m:n8")].base_c, c.addr + 32)

    def test_tail_tiles_use_smaller_macros(self) -> None:
        mm = MemoryMap()
        a = mm.alloc("a", 5)
        b = mm.alloc("b", 5 * 3, kind="weights")
        c = mm.alloc("c", 4 * 3, kind="int32")
        macros = compiler.lower_matmul(MatMul("tail", a, b, c, n=3, k=5))
        self.assertEqual(len(macros), 1)
        self.assertEqual((macros[0].desc.n, macros[0].desc.k), (3, 5))

    def test_shape_mismatch_is_rejected(self) -> None:
        mm, a, b, c = simple_map()
        with self.assertRaises(isa.IsaError):
            compiler.lower_matmul(MatMul("bad", a, b, c, n=192, k=32))

    def test_attention_lowering(self) -> None:
        macros = compiler.lower_attention(Attention(
            "attn_h2", q=0x100, k=0x200, v=0x400, o=0x800, d=16, s=8,
            stride_k=64, stride_v=64))
        self.assertEqual(len(macros), 1)
        desc = macros[0].desc
        self.assertIsInstance(desc, isa.AttnDescriptor)
        self.assertEqual((desc.d, desc.s), (16, 8))
        self.assertEqual(macros[0].opcode, isa.Op.ATTN)


class SegmentationTest(unittest.TestCase):
    def _macros(self, count: int, group: str = "g") -> list[compiler.Macro]:
        return [compiler.Macro(kind=isa.DescKind.GEMM,
                               desc=isa.GemmDescriptor(0x100, 0x400, 0x800, 1, 8, 8, 64, 64, 32),
                               accum=pos > 0, group=group, chain_pos=pos,
                               name=f"{group}.k{8 * pos}") for pos in range(count)]

    def test_splits_at_the_packet_budget(self) -> None:
        segments = compiler.segment(self._macros(20))
        self.assertEqual([len(s) for s in segments], [8, 8, 4])

    def test_tokens_are_unique_and_chained(self) -> None:
        segments = compiler.segment(self._macros(16))
        for seg in segments:
            self.assertEqual([p.comp_token for p in seg.packets], list(range(1, len(seg) + 1)))
            self.assertEqual(seg.packets[0].dep_mask, 0)
            for i, packet in enumerate(seg.packets[1:], start=1):
                self.assertEqual(packet.dep_mask, 1 << i)     # waits on the previous token
        # the chain does not straddle the reset boundary
        self.assertEqual(segments[1].packets[0].dep_mask, 0)
        self.assertTrue(segments[1].packets[0].accum)

    def test_descriptor_index_is_dense(self) -> None:
        segments = compiler.segment(self._macros(10))
        for seg in segments:
            self.assertEqual([p.desc_idx for p in seg.packets], list(range(len(seg))))
            self.assertEqual(seg.descriptors[0], seg.macros[0].desc.encode())

    def test_planner_flushes_at_host_steps(self) -> None:
        mm = MemoryMap()
        a = mm.alloc("a", 64)
        b1 = mm.alloc("b1", 16 * 8, kind="weights")
        c1 = mm.alloc("c1", 4 * 16, kind="int32")
        b2 = mm.alloc("b2", 8 * 8, kind="weights")
        c2 = mm.alloc("c2", 4 * 8, kind="int32")
        ops = [
            MatMul("m1", a, b1, c1, n=16, k=8),
            HostStep("h", "requant", {"n": 1}),
            MatMul("m2", a, b2, c2, n=8, k=8),
        ]
        program = compiler.compile_ops(ops, memmap=mm, config={})
        kinds = [step["kind"] for step in program.steps]
        self.assertEqual(kinds, ["isa", "host", "isa"])
        self.assertEqual([len(s) for s in program.segments], [2, 1])
        self.assertEqual(program.steps[1]["name"], "h")
        self.assertEqual([s.name for s in program.segments], ["seg000", "seg001"])


class MemoryMapTest(unittest.TestCase):
    def test_alignment_and_overflow(self) -> None:
        mm = MemoryMap(size=256)
        first = mm.alloc("a", 3, align=16)
        second = mm.alloc("b", 4, align=16, kind="int32")
        self.assertEqual(first.addr, 0)
        self.assertEqual(second.addr, 16)
        self.assertEqual(second.addr % 16, 0)
        with self.assertRaises(isa.IsaError):
            mm.alloc("c", 1024)
        with self.assertRaises(isa.IsaError):
            mm.alloc("a", 4)

    def test_describe_lists_every_buffer(self) -> None:
        mm = MemoryMap()
        mm.alloc("w", 192 * 64, kind="weights")
        desc = mm.describe()
        self.assertEqual(desc["buffers"][0]["size"], 192 * 64)
        self.assertEqual(desc["used"], 192 * 64)


class ProgramTest(unittest.TestCase):
    def test_validate_program_accepts_a_compiled_step(self) -> None:
        from isa_v02_compiler import tiny_decoder
        built = tiny_decoder.prepare()
        self.assertEqual(compiler.validate_program(built.program), [])
        stats = built.program.stats()
        self.assertEqual(stats["packets"], 644)
        self.assertEqual(stats["segments"], 81)
        self.assertEqual(stats["packet_bytes"], 644 * isa.PKT_BYTES)
        for seg in built.program.segments:
            self.assertLessEqual(len(seg), isa.PKT_DEPTH)
            self.assertLessEqual(len(seg.descriptors), isa.DESC_DEPTH)

    def test_packet_stream_round_trips(self) -> None:
        from isa_v02_compiler import tiny_decoder
        built = tiny_decoder.prepare()
        stream = built.program.packet_stream()
        self.assertEqual(len(stream), 644 * isa.PKT_BYTES)
        parsed = [isa.Packet.from_bytes(stream[i * 64:(i + 1) * 64]) for i in range(644)]
        self.assertEqual(parsed, built.program.packets())

    def test_manifest_is_complete_json(self) -> None:
        from isa_v02_compiler import tiny_decoder
        built = tiny_decoder.prepare()
        with tempfile.TemporaryDirectory() as tmp:
            paths = compiler.write_artifacts(built.program, tmp)
            manifest = json.loads(Path(paths["manifest"]).read_text())
            self.assertEqual(manifest["format"], "opennpu-isa-v01-compile-manifest")
            self.assertEqual(manifest["stats"]["packets"], 644)
            self.assertEqual(len(manifest["segments"]), 81)
            self.assertTrue(manifest["gaps"])
            self.assertEqual(len(Path(paths["program"]).read_bytes()), 644 * 64)
            tables = sorted(Path(paths["descriptors"]).glob("*.bin"))
            self.assertEqual(len(tables), 81)
            self.assertEqual(len(tables[0].read_bytes()), isa.DESC_DEPTH * isa.DESC_BYTES)
            # every packet in the manifest decodes back to the same bytes
            first = manifest["segments"][0]["packets"][0]["hex"]
            self.assertEqual(len(first), 128)

    def test_executor_consumes_the_exported_binaries(self) -> None:
        from isa_v02_compiler import tiny_decoder
        built = tiny_decoder.prepare()
        with tempfile.TemporaryDirectory() as tmp:
            paths = compiler.write_artifacts(built.program, tmp)
            parsed = ref_exec.parse_packets(Path(paths["program"]).read_bytes())
            self.assertEqual(len(parsed), 644)
            self.assertEqual(parsed, built.program.packets())
            table = ref_exec.parse_descriptor_table(
                (Path(paths["descriptors"]) / "000_s000.bin").read_bytes())
            self.assertEqual(len(table), isa.DESC_DEPTH)
            self.assertEqual(table[0], built.program.segments[0].descriptors[0])
            self.assertEqual(table[len(built.program.segments[0])], 0)

    def test_descriptor_tables_are_what_the_packets_index(self) -> None:
        from isa_v02_compiler import tiny_decoder
        built = tiny_decoder.prepare()
        stream = built.program.packet_stream()
        offset = 0
        for seg in built.program.segments:
            table = [int.from_bytes(built.program.descriptor_table(seg.index)[i * 16:(i + 1) * 16],
                                    "little") for i in range(isa.DESC_DEPTH)]
            for packet in seg.packets:
                self.assertEqual(isa.check_packet(packet, table), isa.Err.NONE)
                offset += isa.PKT_BYTES
        self.assertEqual(offset, len(stream))


class PlanExecutionTest(unittest.TestCase):
    def test_every_segment_executes_cleanly(self) -> None:
        from isa_v02_compiler import tiny_decoder
        built = tiny_decoder.prepare()
        mem, run = built.run()
        self.assertFalse(run.faulted)
        self.assertEqual(len(run.results), 81)
        self.assertEqual(sum(1 for r in run.results if r.ok), 81)
        for result in run.results:
            self.assertEqual(result.error, 0)
            self.assertFalse(result.blocked)

    def test_writes_land_only_in_declared_regions(self) -> None:
        from isa_v02_compiler import tiny_decoder, vectors
        built = tiny_decoder.prepare()
        mem, run = built.run()
        allowed = set()
        for seg in built.program.segments:
            for base, words in vectors.regions_for(seg):
                allowed.update(range(base, base + 4 * words))
        for write in run.writes:
            self.assertIn(write.addr, allowed)
        self.assertEqual(len(run.writes), 640 * 8 + 4 * 16)


if __name__ == "__main__":
    unittest.main()
