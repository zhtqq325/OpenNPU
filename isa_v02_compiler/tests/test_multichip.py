"""Multi-chip master-slave tests: partition, links, bit-exactness, scaling."""
from __future__ import annotations

import dataclasses
import unittest

from isa_v02_compiler import isa, multichip, ref_exec, tiny_decoder

ACTIVATIONS = ("x1_i8", "acc_qkv", "qkv_i8", "o_i32", "o_i8", "x2_i8",
               "acc_up", "h_i8", "acc_down", "x3_i8", "acc_logits")


class MultichipTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = tiny_decoder.prepare()
        cls.initial = multichip.initial_image(cls.built)
        cls.t1 = sum(s.est_cycles for s in cls.built.program.segments)

    def _plan(self, n: int) -> multichip.MultiChipPlan:
        return multichip.partition_program(self.built.program, n)

    def _segments(self, plan: multichip.MultiChipPlan):
        return [seg for chip in plan.chips for kind, seg in chip.steps if kind == "isa"]

    def test_partition_preserves_packet_stream(self):
        """Every packet, in order, on exactly one chip -- v0.2 stream untouched."""
        want = [p.to_hex() for p in self.built.program.packets()]
        for n in (1, 2, 4, 8):
            with self.subTest(n=n):
                plan = self._plan(n)
                got = [p.to_hex() for seg in self._segments(plan) for p in seg.packets]
                self.assertEqual(got, want)

    def test_single_chip_plan_is_bit_identical(self):
        """N=1 keeps the original addresses, so descriptors match byte for byte."""
        plan = self._plan(1)
        self.assertEqual([d for seg in self._segments(plan) for d in seg.descriptors],
                         [d for seg in self.built.program.segments for d in seg.descriptors])
        self.assertEqual(plan.chips[0].store_used, self.built.program.memmap.used)

    def test_partition_fits_and_validates(self):
        for n in (1, 2, 4, 8):
            with self.subTest(n=n):
                plan = self._plan(n)
                self.assertEqual(plan.validate(), [])
                for chip in plan.chips:
                    self.assertLessEqual(chip.store_used, isa.MEM_BYTES)
                    for kind, seg in chip.steps:
                        if kind == "isa":
                            self.assertLessEqual(len(seg), isa.PKT_DEPTH)
                            self.assertLessEqual(len(seg.descriptors), isa.DESC_DEPTH)
                self.assertEqual(sum(c.stage_cycles for c in plan.chips), self.t1)

    def test_links_flow_forward_and_cover_reads(self):
        plan = self._plan(8)
        links = [lk for chip in plan.chips for lk in chip.links_out]
        self.assertTrue(links)
        for lk in links:
            self.assertLess(lk.src_chip, lk.dst_chip)
            buf = self.built.program.memmap[lk.buffer]
            self.assertGreaterEqual(lk.offset, 0)
            self.assertLessEqual(lk.offset + lk.nbytes, buf.size)
            # the payload is exactly the producer-writes / consumer-reads
            # intersection -- no byte is shipped that nobody reads
            ws, we = plan.chip_writes[lk.src_chip][lk.buffer]
            rs, re = plan.chip_reads[lk.dst_chip][lk.buffer]
            lo, hi = max(ws, rs), min(we, re)
            self.assertEqual((lk.offset, lk.nbytes),
                             (lo - buf.addr, hi - lo))
        self.assertEqual(plan.validate(), [])
        # every cross-chip byte is a decode activation, not a weight stream
        weights = {"w_qkv", "w_o", "w1", "w2", "wv"}
        self.assertFalse([lk for lk in links if lk.buffer in weights])

    def test_multichip_bit_exact(self):
        """N chips == 1 chip: every activation buffer matches bit for bit.

        Wide buffers are distributed (column slices across slaves), so the
        comparison reads each chip's written slice and requires the union of
        the slices to cover the whole buffer.
        """
        golden, run1 = self.built.run()
        memmap = self.built.program.memmap
        for n in (2, 4, 8):
            with self.subTest(n=n):
                plan = self._plan(n)
                run = multichip.run_multichip(plan, self.initial)
                self.assertFalse(run.faulted, run.message)
                for name in ACTIVATIONS:
                    buf = memmap[name]
                    self.assertEqual(run.distributed_bytes(name),
                                     golden.read_bytes(buf.addr, buf.size),
                                     f"{name} diverged at n={n}")
                    covered = sorted((off, off + nb) for _, off, nb
                                     in run.written_ranges(name))
                    merged: list[list[int]] = []
                    for lo, hi in covered:
                        if merged and lo <= merged[-1][1]:
                            merged[-1][1] = max(merged[-1][1], hi)
                        else:
                            merged.append([lo, hi])
                    self.assertEqual(merged, [[0, buf.size]],
                                     f"{name} has unwritten bytes at n={n}")
                self.assertEqual(len(run.results), len(self.built.program.segments))

    def test_v03_route_field_keeps_slave_semantics(self):
        """A packet carrying an imm0 route byte executes exactly like a v0.2 one."""
        seg = self.built.program.segments[0]
        mem_a = ref_exec.Memory()
        mem_a.restore(self.initial.snapshot())
        mem_b = ref_exec.Memory()
        mem_b.restore(self.initial.snapshot())
        plain = ref_exec.execute_segment(mem_a, seg.descriptors, seg.packets, mode=1)
        routed = [dataclasses.replace(p, imm0=multichip.route_byte(2)) for p in seg.packets]
        marked = ref_exec.execute_segment(mem_b, seg.descriptors, routed, mode=1)
        self.assertEqual([w.as_tuple() for w in plain.writes],
                         [w.as_tuple() for w in marked.writes])
        self.assertEqual(plain.cycles, marked.cycles)
        self.assertEqual(multichip.route_byte(0), 1)
        self.assertEqual(multichip.route_byte(253), 254)
        with self.assertRaises(isa.IsaError):
            multichip.route_byte(254)

    def test_scalability_model(self):
        """Speedup rises monotonically, saturates below N; groups trade latency."""
        table = multichip.scalability_table(self.built.program, (1, 2, 4, 8))
        rows = {(r["n_chips"], r["groups"]): r for r in table["rows"]}
        self.assertEqual(table["t1_cycles"], self.t1)
        self.assertEqual(rows[(1, 1)]["speedup"], 1.0)
        deep = [rows[(n, 1)]["speedup"] for n in (1, 2, 4, 8)]
        self.assertEqual(deep, sorted(deep))
        self.assertLess(deep[-1], 8.0)                    # pipeline saturation
        # minimax cut: the deepest pipeline stays within 6% of the ideal
        # stage (greedy cuts measured 7392 against the 6758 optimum here)
        self.assertLessEqual(rows[(8, 1)]["max_stage"], 6800)
        for (n, g), r in rows.items():
            self.assertLessEqual(r["efficiency"], 1.0 + 1e-9, (n, g))
            self.assertGreater(r["latency"], 0)
            self.assertGreater(r["master_round"], 0)
            # the master port never binds at the default link model
            self.assertEqual(r["bottleneck"], "pipeline", (n, g))
        # pure data parallel: G groups of 1 chip, perfect throughput scaling
        self.assertEqual(rows[(8, 8)]["speedup"], 8.0)
        # and its latency stays the single-chip latency (no pipeline depth)
        self.assertEqual(rows[(8, 8)]["latency"], self.t1)
        # more groups never lowers throughput at equal chip count
        self.assertLess(rows[(8, 1)]["speedup"], rows[(8, 2)]["speedup"])
        self.assertLess(rows[(8, 2)]["speedup"], rows[(8, 4)]["speedup"])


if __name__ == "__main__":
    unittest.main()
