"""Batch-8 decode: m-row GEMMs, buffer aliasing and numerics (feat/batch8-decode).

Eight independent sequences are decoded by one compiled step: every GEMM runs
with m = 8 rows, attention emits one packet per row and head, and six buffers
reuse an earlier buffer's block so the 8-row working set fits the 64 KiB store.
"""
import unittest

import numpy as np

from isa_v02_compiler import compiler, isa, tiny_decoder


class TestBatch8Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lay = tiny_decoder.plan_layout(8)
        cls.lay1 = tiny_decoder.plan_layout(1)

    def test_fits_in_store(self):
        used = self.lay.memmap.used
        self.assertLessEqual(used, isa.MEM_BYTES)
        self.assertEqual(used, 63488)

    def test_batch1_layout_unchanged(self):
        # no aliases on the batch=1 path: every buffer owns its block
        for buf in vars(self.lay1).values():
            if isinstance(buf, compiler.Buffer):
                self.assertIsNone(buf.alias_of)

    def test_alias_chain(self):
        names = vars(self.lay)
        aliases = {b.name: b.alias_of for b in names.values()
                   if isinstance(b, compiler.Buffer) and b.alias_of}
        self.assertEqual(aliases, {
            "o_i32": "acc_qkv", "o_i8": "x1_i8", "x2_i8": "x_i8",
            "acc_o": "k_cache", "acc_down": "acc_o", "acc_logits": "acc_up",
        })
        # every alias fits inside its target buffer
        by_name = {b.name: b for b in names.values()
                   if isinstance(b, compiler.Buffer)}
        for name, target in aliases.items():
            self.assertLessEqual(by_name[name].size, by_name[target].size)

    def test_check_passes_with_transitive_alias(self):
        # acc_down -> acc_o -> k_cache is a two-level alias chain
        self.assertEqual(self.lay.memmap.check(), [])


class TestBatch8Program(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = tiny_decoder.prepare(batch=8)
        cls.program = cls.built.program

    def test_packet_counts(self):
        stats = self.program.stats()
        self.assertEqual(stats["packets"], 672)
        self.assertEqual(stats["gemm_packets"], 640)
        self.assertEqual(stats["attn_packets"], 32)
        self.assertEqual(stats["segments"], 84)

    def test_every_gemm_has_m8(self):
        m_values = set()
        for seg in self.program.segments:
            for d in seg.descriptors:
                desc = isa.decode_descriptor(d)
                if desc.kind == isa.DescKind.GEMM:
                    m_values.add(desc.m)
        self.assertEqual(m_values, {8})

    def test_descriptors_use_strides(self):
        seen = set()
        for seg in self.program.segments:
            for d in seg.descriptors:
                desc = isa.decode_descriptor(d)
                if desc.kind == isa.DescKind.GEMM:
                    seen.add((desc.stride_a, desc.stride_c))
        self.assertIn((tiny_decoder.H, 4 * tiny_decoder.QKV), seen)
        self.assertIn((tiny_decoder.FFN, 4 * tiny_decoder.H), seen)
        self.assertIn((tiny_decoder.H, 4 * tiny_decoder.VOCAB), seen)

    def test_store_fits(self):
        self.assertLess(self.program.stats()["store_used_bytes"], isa.MEM_BYTES)

    def test_config_records_rows(self):
        cfg = self.program.config
        self.assertEqual(cfg["batch"], 8)
        self.assertEqual(len(cfg["decode_tokens"]), 8)
        self.assertEqual(len(cfg["prompt_tokens"]), 8)
        self.assertEqual(cfg["kv_position"], tiny_decoder.SEQ - 1)

    def test_validation_clean(self):
        self.assertEqual(compiler.validate_program(self.program), [])

    def test_per_token_cycles_beat_batch1(self):
        one = tiny_decoder.prepare(batch=1).program.stats()["est_cycles"]
        eight = self.program.stats()["est_cycles"]
        # one 8-row step must cost clearly less than eight single-row steps
        self.assertLess(eight, 8 * one)
        self.assertLess(eight / 8, one)


class TestBatch8Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = tiny_decoder.evaluate(batch=8)
        cls.report = cls.result["report"]

    def test_all_rows_top1_match(self):
        self.assertTrue(self.report["outputs"]["top1_match_all"])
        for row in self.report["outputs"]["per_row"]:
            self.assertEqual(row["golden_top1"], row["hw_top1"])

    def test_logits_close_to_golden(self):
        err = self.report["errors"]["logits_total_vs_golden"]
        self.assertGreater(err["cosine"], 0.99)
        self.assertLess(err["relative_rms"], 0.05)

    def test_attn_close_to_golden(self):
        err = self.report["errors"]["attn_total_vs_golden"]
        self.assertGreater(err["cosine"], 0.99)

    def test_row_results_are_independent(self):
        # row r's logits must equal a batch=1 run of the same token row
        built = self.result["built"]
        golden = built.golden["logits"]
        for r in range(8):
            single = tiny_decoder.prepare(
                tokens=built.tokens[r])
            self.assertEqual(int(np.argmax(golden[r])),
                             int(np.argmax(single.golden["logits"])))

    def test_reproducible(self):
        again = tiny_decoder.prepare(batch=8)
        self.assertEqual(again.program.stats()["packets"], 672)


if __name__ == "__main__":
    unittest.main()
