"""End-to-end tests: quantised decode step vs float golden, and RTL vectors."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from isa_v01_compiler import compiler, isa, ref_exec, tiny_decoder, vectors


@dataclass
class Replay:
    result: ref_exec.SegmentResult
    words: list[int]
    regions: list[tuple[int, int]]


def replay_case(case_dir: Path) -> Replay:
    """Replay an emitted case through the executor's own loader."""
    run = ref_exec.execute_case(case_dir)
    return Replay(result=run.result, words=run.region_words(), regions=run.regions)


class DecoderConfigTest(unittest.TestCase):
    def test_requested_dimensions(self) -> None:
        cfg = tiny_decoder.CONFIG
        self.assertEqual((cfg["hidden"], cfg["heads"], cfg["head_dim"]), (64, 4, 16))
        self.assertEqual((cfg["ffn"], cfg["vocab"], cfg["seq"], cfg["batch"]), (128, 128, 8, 1))
        self.assertEqual(tiny_decoder.QKV, 192)

    def test_weights_are_deterministic_and_shaped(self) -> None:
        a = tiny_decoder.build_model(7)
        b = tiny_decoder.build_model(7)
        for name in ("embed", "w_qkv", "w_o", "w1", "w2", "w_vocab"):
            self.assertTrue(np.array_equal(getattr(a, name), getattr(b, name)))
        self.assertEqual(a.w_qkv.shape, (192, 64))
        self.assertEqual(a.w_o.shape, (64, 64))
        self.assertEqual(a.w1.shape, (128, 64))
        self.assertEqual(a.w2.shape, (64, 128))
        self.assertEqual(a.w_vocab.shape, (128, 64))
        self.assertFalse(np.array_equal(tiny_decoder.build_model(8).w_o, a.w_o))


class QuantisationTest(unittest.TestCase):
    def test_attention_scale_satisfies_the_isa_temperature(self) -> None:
        s = tiny_decoder.attention_scale("balanced", kv_peak=1.0)
        product = s * s
        self.assertAlmostEqual(product, np.sqrt(tiny_decoder.D) / 8192.0, places=15)

    def test_symmetric_quantiser_bounds(self) -> None:
        x = np.array([-10.0, -0.4, 0.0, 0.4, 10.0])
        q = tiny_decoder.quantize(x, 10.0 / 127)
        self.assertEqual(q[0], -127)
        self.assertEqual(q[-1], 127)
        self.assertEqual(q[2], 0)
        self.assertTrue(np.all(np.abs(q.astype(int)) <= 127))

    def test_per_channel_weight_scales(self) -> None:
        w = np.array([[1.0, -1.0], [0.1, 0.1], [0.0, 0.0]])
        q, scales = tiny_decoder.quantize_weights(w)
        self.assertEqual(q[0, 0], 127)
        self.assertEqual(q[1, 0], 127)
        self.assertEqual(scales[2], 1e-12 / 127)
        self.assertTrue(np.all(np.abs(q.astype(int)) <= 127))

    def test_kv_prefill_shape(self) -> None:
        model = tiny_decoder.build_model(1)
        tokens = [1, 2, 3, 4, 5, 6, 7, 8]
        quant = tiny_decoder.calibrate(model, tokens, "balanced")
        kq, vq = tiny_decoder.quantized_prefill(model, quant, tokens[:-1])
        self.assertEqual(kq.shape, (7, 64))
        self.assertEqual(vq.shape, (7, 64))
        self.assertEqual(kq.dtype, np.int8)


class EndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = tiny_decoder.evaluate(seed=20240101)
        cls.report = cls.result["report"]

    def test_program_shape(self) -> None:
        stats = self.report["stats"]
        self.assertEqual(stats["packets"], 644)
        self.assertEqual(stats["gemm_packets"], 640)
        self.assertEqual(stats["attn_packets"], 4)
        self.assertEqual(stats["segments"], 81)
        self.assertLessEqual(stats["max_packets_per_segment"], isa.PKT_DEPTH)
        self.assertLess(stats["store_used_bytes"], isa.MEM_BYTES)

    def test_decode_step_matches_float_golden(self) -> None:
        err = self.report["errors"]["logits_total_vs_golden"]
        self.assertGreater(err["cosine"], 0.99)
        self.assertLess(err["relative_rms"], 0.10)
        self.assertTrue(err["top1_match"])
        self.assertEqual(self.report["outputs"]["golden_top5"],
                         self.report["outputs"]["hw_top5"])

    def test_attention_matches_float_attention(self) -> None:
        err = self.report["errors"]["attn_total_vs_golden"]
        self.assertGreater(err["cosine"], 0.98)
        self.assertLess(err["relative_rms"], 0.15)

    def test_temperature_alignment_removes_the_model_gap(self) -> None:
        temp = self.report["temperature"]
        self.assertAlmostEqual(temp["mismatch_factor"], 1.0, places=9)
        gap = self.report["errors"]["logits_temperature_gap"]
        self.assertLess(gap["relative_rms"], 1e-9)

    def test_lut_error_is_smaller_than_the_total_error(self) -> None:
        lut = self.report["errors"]["attn_lut_vs_float_same_temp"]
        total = self.report["errors"]["attn_total_vs_golden"]
        self.assertLess(lut["relative_rms"], total["relative_rms"] + 0.02)

    def test_operand_clipping_is_bounded(self) -> None:
        clip = self.report["clipping"]
        for key in ("q", "k", "v"):
            self.assertLess(clip[key], 0.05, f"{key} clipping too high")
        self.assertLess(clip["kv_cache"], 0.05)

    def test_stream_is_deterministic(self) -> None:
        again = tiny_decoder.prepare(seed=20240101)
        self.assertEqual(again.program.packet_stream(),
                         self.result["program"].packet_stream())

    def test_every_segment_is_a_valid_rtl_run(self) -> None:
        program = self.result["program"]
        for seg in program.segments:
            self.assertLessEqual(len(seg) + 0, isa.PKT_DEPTH)
            self.assertLessEqual(len(seg.descriptors), isa.DESC_DEPTH)
            self.assertEqual(len(set(seg.tokens)), len(seg.tokens))
            table = [int.from_bytes(program.descriptor_table(seg.index)[i * 16:(i + 1) * 16],
                                    "little") for i in range(isa.DESC_DEPTH)]
            for packet in seg.packets:
                self.assertEqual(isa.check_packet(packet, table), isa.Err.NONE)


class HostStepTest(unittest.TestCase):
    def test_pack_low_bytes_rejects_out_of_range(self) -> None:
        mem = ref_exec.Memory()
        mem.write_u32(0x100, 200)
        step = {"op": "pack_low_bytes", "n": 1,
                "src": {"addr": 0x100, "dtype": "int32", "scale": 1.0},
                "dst": {"addr": 0x200, "scale": 1.0}}
        with self.assertRaises(tiny_decoder.HostStepError):
            tiny_decoder.apply_host_step(mem, step)

    def test_pack_low_bytes_is_exact_for_int8_range(self) -> None:
        mem = ref_exec.Memory()
        for i, value in enumerate((-128, -1, 0, 1, 127)):
            mem.write_u32(0x100 + 4 * i, value & 0xFFFF_FFFF)
        step = {"op": "pack_low_bytes", "n": 5,
                "src": {"addr": 0x100, "dtype": "int32", "scale": 1.0},
                "dst": {"addr": 0x200, "scale": 1.0}}
        tiny_decoder.apply_host_step(mem, step)
        self.assertEqual(mem.read_bytes(0x200, 5),
                         bytes([128, 255, 0, 1, 127]))

    def test_preseed_writes_accumulator_domain(self) -> None:
        mem = ref_exec.Memory()
        mem.load_bytes(0x100, bytes([127, 0x80]))          # int8 127 and -128
        step = {"op": "preseed", "n": 2,
                "dst": {"addr": 0x200, "dtype": "int32", "scales": [0.5, 0.25]},
                "values": {"addr": 0x100, "dtype": "int8", "scale": 1.0}}
        tiny_decoder.apply_host_step(mem, step)
        self.assertEqual(mem.read_i32(0x200), 254)
        self.assertEqual(mem.read_i32(0x204), -512)

    def test_layernorm_step_round_trip(self) -> None:
        mem = ref_exec.Memory()
        n = 8
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        mem.load_bytes(0x100, tiny_decoder.quantize(x, 0.1).tobytes())
        step = {"op": "layernorm", "n": n,
                "src": {"addr": 0x100, "dtype": "int8", "scale": 0.1},
                "dst": {"addr": 0x200, "scale": 0.05},
                "gamma": [1.0] * n, "beta": [0.0] * n, "eps": 1e-5}
        tiny_decoder.apply_host_step(mem, step)
        out = np.frombuffer(mem.read_bytes(0x200, n), dtype=np.int8).astype(float) * 0.05
        self.assertAlmostEqual(float(out.mean()), 0.0, places=1)
        self.assertAlmostEqual(float(out.std()), 1.0, places=1)


class VectorEmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.built = tiny_decoder.prepare()
        cls.indices = vectors.select_cases(cls.built.program)
        position = len(cls.built.tokens) - 1
        cls.mem = tiny_decoder.load_image(
            cls.built.model, cls.built.quant, cls.built.layout,
            *tiny_decoder.quantized_prefill(cls.built.model, cls.built.quant,
                                            cls.built.tokens[:-1]),
            tiny_decoder.quantize(cls.built.model.embed[cls.built.tokens[-1]],
                                  cls.built.quant.s_x),
            position=position)
        cls.plan = tiny_decoder.run_plan(cls.built.program, cls.mem,
                                        snapshot_segments=cls.indices)

    def test_selection_covers_every_macro_class(self) -> None:
        names = [vectors.case_name(self.built.program.segments[i]) for i in self.indices]
        for prefix in ("qkv_", "attn_", "o_proj_", "ffn_up_", "ffn_down_", "logits_"):
            self.assertTrue(any(n.startswith(prefix) for n in names), prefix)
        # the ACCUM continuation of the K = 128 FFN-down chain is included
        self.assertTrue(any("ffn_down_n0_k64" in n for n in names))
        self.assertEqual(len(names), len(set(names)))

    def test_cases_pass_format_validation_and_match_the_full_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases = vectors.emit(self.built.program, self.plan.snapshots, Path(tmp),
                                 self.indices)
            self.assertEqual(len(cases), len(self.indices))
            for case, index in zip(cases, self.indices):
                with self.subTest(case=case.name):
                    self.assertEqual(vectors.validate_case(case), [])
                    segment = self.built.program.segments[index]
                    self.assertTrue(vectors.regions_for(segment))
                    expect = [int(x, 16) for x in (case / "expect.hex").read_text().split()]
                    # replay the emitted files exactly like the RTL testbench does
                    replay = replay_case(case)
                    self.assertEqual(replay.words, expect)
                    self.assertEqual(replay.result.done_mask,
                                     sum(1 << t for t in segment.tokens))
                    # a segment that continues an ACCUM chain is overwritten later in
                    # the program, so only the final tile must also match the image
                    if segment is self.built.program.segments[-1]:
                        got: list[int] = []
                        for base, words in vectors.regions_for(segment):
                            got.extend(self.mem.read_words(base, words))
                        self.assertEqual(got, expect)

    def test_meta_matches_the_segment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for index in self.indices:
                case = vectors.emit_case(self.built.program, index,
                                         self.plan.snapshots[index], Path(tmp))
                meta = {}
                for line in (case / "meta.txt").read_text().splitlines():
                    key, _, value = line.partition("=")
                    meta[key] = value
                segment = self.built.program.segments[index]
                self.assertEqual(int(meta["pkt_count"]), len(segment))
                self.assertEqual(int(meta["expect_idle"]), 1)
                self.assertEqual(int(meta["expect_error"]), 0)
                self.assertEqual(int(meta["expect_done_mask"], 16),
                                 sum(1 << t for t in segment.tokens))

    def test_zero_padding_follows_the_vector_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            case = vectors.emit_case(self.built.program, self.indices[0],
                                     self.plan.snapshots[self.indices[0]], Path(tmp))
            desc = (case / "desc.hex").read_text().split()
            pkt = (case / "pkt.hex").read_text().split()
            self.assertEqual(len(desc), isa.DESC_DEPTH)
            self.assertEqual(len(pkt), isa.PKT_DEPTH)
            used = len(self.built.program.segments[self.indices[0]])
            for line in desc[used:]:
                self.assertEqual(line, "0" * 32)
            for line in pkt:
                self.assertEqual(len(line), 128)


if __name__ == "__main__":
    unittest.main()
