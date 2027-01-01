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
        weights = {"w_qkv_t", "w_o_t", "w1_t", "w2_t", "wv_t"}
        self.assertFalse([lk for lk in links if lk.buffer in weights])
        # the filter is only meaningful if it names real buffers
        named = {b.name for b in self.built.program.memmap.buffers}
        for name in weights:
            self.assertIn(name, named)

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

    def test_store_replication_columns(self):
        """R3: the table prices weight replication and total store."""
        table = multichip.scalability_table(self.built.program, (1, 2, 4, 8))
        self.assertEqual(table["weight_bytes"], 40960)   # toy weight set
        rows = {(r["n_chips"], r["groups"]): r for r in table["rows"]}
        for (n, g), r in rows.items():
            per_plan = self._plan(r["per_pipeline"])
            self.assertEqual(r["sys_weight_bytes"], g * 40960)
            self.assertEqual(r["sys_store_bytes"],
                             g * sum(c.store_used for c in per_plan.chips))
        # weights and per-group KV replicate with G: the per-group image
        # shrinks (deep pipelines split activations over more chips) but
        # the machine total grows -- that is the R3 price
        self.assertLess(rows[(8, 8)]["sys_store_bytes"] // 8,
                        rows[(8, 1)]["sys_store_bytes"])
        self.assertGreater(rows[(8, 8)]["sys_store_bytes"],
                           rows[(8, 1)]["sys_store_bytes"])
        # a total-store budget flags the replication, never the pipeline
        tight = multichip.scalability_table(self.built.program, (8,),
                                            store_budget=200000)
        by_g = {r["groups"]: r for r in tight["rows"]}
        self.assertTrue(by_g[1]["store_ok"])
        self.assertFalse(by_g[8]["store_ok"])

    def test_link_sensitivity(self):
        """R1: conclusions survive slower links; the master bind point is
        where the doc says it is."""
        sweep = multichip.link_sensitivity(self.built.program, (8,))
        by = {(r["overhead_cycles"], r["bytes_per_cycle"], r["groups"]): r
              for r in sweep["rows"]}
        # 4x slower links: deep pipeline still > 5x (egress is 4 links x ov)
        self.assertGreater(by[(256, 1, 1)]["speedup"], 5.5)
        # even 64x slower links leave the 8-group layout at full speed
        self.assertEqual(by[(4096, 1, 8)]["bottleneck"], "master")
        self.assertGreater(by[(4096, 1, 8)]["speedup"], 5.0)
        # bandwidth matters less than overhead: payloads are 64-352 B, so
        # 4x the bandwidth buys back only the payload cycles, never the
        # per-link overhead
        self.assertGreaterEqual(by[(256, 4, 1)]["speedup"],
                                by[(256, 1, 1)]["speedup"])
        self.assertLess(by[(256, 4, 1)]["period"], by[(256, 1, 1)]["period"])
        # analytic flip point matches the sweep
        flip = multichip.master_bind_overhead(self.built.program, groups=8)
        self.assertEqual(flip, 2929)
        at_flip = multichip.LinkModel(flip, 1)
        over = multichip.scalability_table(self.built.program, (8,), at_flip)
        row8 = [r for r in over["rows"] if r["groups"] == 8][0]
        self.assertEqual(row8["bottleneck"], "master")
        under = multichip.LinkModel(flip - 1, 1)
        rowu = [r for r in multichip.scalability_table(
            self.built.program, (8,), under)["rows"] if r["groups"] == 8][0]
        self.assertEqual(rowu["bottleneck"], "pipeline")

    def test_balanced_groups_scales(self):
        """R5: the O(n log n) path matches the DP exactly on random inputs
        and finishes large step lists."""
        import random
        rng = random.Random(20270101)
        for trial in range(40):
            n = rng.randint(2, 60)
            k = rng.randint(1, min(8, n))
            cycles = [rng.randint(1, 500) for _ in range(n)]
            cutset = {i for i in range(1, n) if rng.random() < 0.5}
            if len(cutset) < k - 1:
                continue
            with self.subTest(trial=trial, n=n, k=k):
                dp = multichip._dp_groups(n, k, cycles, cutset)
                fast = multichip._bisect_groups(n, k, cycles, cutset)
                self.assertEqual(sum(len(g) for g in dp), n)
                self.assertEqual(sum(len(g) for g in fast), n)
                self.assertEqual(max(sum(cycles[i] for i in g) for g in dp),
                                 max(sum(cycles[i] for i in g) for g in fast))
                # both cuts land only on allowed boundaries
                for groups in (dp, fast):
                    pos = 0
                    for g in groups[:-1]:
                        pos += len(g)
                        self.assertIn(pos, cutset)
        # large step list: the DP path would be O(n^2 k) -- the bisect path
        # is what partition_program uses beyond DP_STEP_LIMIT
        n = 20000
        cycles = [100] * n
        cutset = set(range(1, n))
        fast = multichip._bisect_groups(n, 8, cycles, cutset)
        self.assertEqual(len(fast), 8)
        self.assertEqual(max(sum(cycles[i] for i in g) for g in fast), 250000)
        self.assertEqual([g[0] for g in fast],
                         [i * 2500 for i in range(8)])


if __name__ == "__main__":
    unittest.main()
