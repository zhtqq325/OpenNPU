"""v0.3 tests: host-step closure (OP3 VPU micro-ops) and the all-ISA layer.

The v0.1/v0.2 suites in this package are the inherited ones and must keep
passing unchanged; everything new lives here.
"""
from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np

from isa_v03_compiler import compiler, isa, ref_exec, tiny_decoder


def i8(values) -> bytes:
    return bytes((int(v) & 0xFF) for v in values)


def load_i8(mem: ref_exec.Memory, addr: int, n: int) -> list[int]:
    return [mem.read_i8(addr + i) for i in range(n)]


def load_f32(values) -> bytes:
    return np.asarray(values, dtype="<f4").tobytes()


def haz(value: float) -> int:
    """Independent round-half-away-from-zero, the ISA's only rounding rule."""
    magnitude = math.floor(abs(value) + 0.5)
    return int(magnitude) if value >= 0 else -int(magnitude)


def quantise(values, scale: float) -> list[int]:
    return [max(-128, min(127, haz(v / scale))) for v in values]


class VpuMicroOpTest(unittest.TestCase):
    """Each micro-op against an independent numpy formulation."""

    def test_lnorm_matches_numpy(self) -> None:
        x = [10, -20, 30, 5, -7, 3, 0, 12]
        gamma = [90, -40, 100, 20, -10, 127, 5, -60]
        beta = [10, -20, 5, 0, 30, -5, 12, -3]
        s_x, s_g, s_b, s_y = 0.05, 0.01, 0.002, 0.03
        mem = ref_exec.Memory()
        mem.load_bytes(0x100, i8(x))
        mem.load_bytes(0x200, i8(gamma) + i8(beta))
        rec = isa.VpuRecord(isa.VpuMicro.LNORM,
                            isa.VpuDescriptor(src=0x100, aux=0x200, dst=0x300, count=8),
                            s_src=s_x, s_aux=s_g, s_beta=s_b, s_dst=s_y, eps=1e-5)
        ref_exec.vpu_exec(mem, rec)
        xf = np.array(x) * s_x
        y = ((xf - xf.mean()) / np.sqrt(((xf - xf.mean()) ** 2).mean() + 1e-5)
             * np.array(gamma) * s_g + np.array(beta) * s_b)
        self.assertEqual(load_i8(mem, 0x300, 8), quantise(y, s_y))

    def test_rmsnorm_is_the_no_mean_variant(self) -> None:
        x = [40, -30, 25, 12, -18, 60, -5, 9]
        s_x, s_y = 0.02, 0.02
        mem = ref_exec.Memory()
        mem.load_bytes(0x100, i8(x))
        mem.load_bytes(0x180, i8([127] * 8))          # gamma == 1.0 on a 1/127 grid
        rec = isa.VpuRecord(isa.VpuMicro.LNORM,
                            isa.VpuDescriptor(src=0x100, aux=0x180, dst=0x200, count=8),
                            s_src=s_x, s_aux=1.0 / 127.0, s_dst=s_y, eps=1e-6,
                            misc=isa.MISC_LNORM_RMS | isa.MISC_LNORM_NO_BETA)
        self.assertEqual(int(rec.faults()), 0)
        ref_exec.vpu_exec(mem, rec)
        xf = np.array(x) * s_x
        y = xf / np.sqrt((xf ** 2).mean() + 1e-6)
        self.assertEqual(load_i8(mem, 0x200, 8), quantise(y, s_y))

    def test_rope_quarter_turn_and_identity(self) -> None:
        mem = ref_exec.Memory()
        src = [10, 3, -20, 7, 8, -6, 1, 2]
        mem.load_bytes(0x100, i8(src))
        # position 0 of a real table is (cos, sin) = (1, 0): the identity
        cfg = tiny_decoder.GQA2
        table = tiny_decoder.rope_table(cfg)
        mem.load_bytes(0x300, table[0].astype("<u4").tobytes())
        rec = isa.VpuRecord(isa.VpuMicro.ROPE,
                            isa.VpuDescriptor(src=0x100, aux=0x300, dst=0x100, count=8),
                            misc=(cfg.head_dim // 2) << isa.MISC_ROPE_PAIRS_SHIFT)
        ref_exec.vpu_exec(mem, rec)
        self.assertEqual(load_i8(mem, 0x100, 8), src)

        # a hand-built 90 degree table must map (a, b) -> (-b, a)
        mem.load_bytes(0x400, np.asarray([0 | (32767 << 16)] * 4, dtype="<u4").tobytes())
        rec90 = dataclasses.replace(rec, desc=isa.VpuDescriptor(src=0x100, aux=0x400,
                                                               dst=0x100, count=8))
        mem.load_bytes(0x100, i8(src))
        ref_exec.vpu_exec(mem, rec90)
        expected = []
        for a, b in zip(src[0::2], src[1::2]):
            expected += [-b, a]
        self.assertEqual(load_i8(mem, 0x100, 8), expected)

    def test_requant_with_relu_and_residual(self) -> None:
        mem = ref_exec.Memory()
        src = [1000, -2000, 250, -1, 40, -40, 7, -7]
        scales = [0.001, 0.002, 0.01, 0.05, 0.0025, 0.0025, 0.003, 0.003]
        addend = [5, -5, 10, -10, 1, -1, 3, -3]
        mem.load_bytes(0x100, b"".join(int(v).to_bytes(4, "little", signed=True) for v in src))
        mem.load_bytes(0x200, load_f32(scales))
        mem.load_bytes(0x300, i8(addend))
        rec = isa.VpuRecord(
            isa.VpuMicro.REQUANT,
            isa.VpuDescriptor(src=0x100, aux=0x200, dst=0x400, count=8),
            s_aux=0.01, s_dst=0.02, misc=(0x300 & isa.MISC_ADDR_MASK) | isa.MISC_REQUANT_RELU)
        self.assertEqual(int(rec.faults()), 0)
        ref_exec.vpu_exec(mem, rec)
        expected = [max(-128, min(127, haz(max(v * sc + a * 0.01, 0.0) / 0.02)))
                    for v, sc, a in zip(src, scales, addend)]
        self.assertEqual(load_i8(mem, 0x400, 8), expected)

    def test_requant_per_channel_dst(self) -> None:
        mem = ref_exec.Memory()
        mem.load_bytes(0x100, b"".join(int(v).to_bytes(4, "little", signed=True)
                                       for v in (100, 100, 100, 100)))
        mem.load_bytes(0x200, load_f32([0.01, 0.01, 0.01, 0.01]
                                       + [0.005, 0.01, 0.02, 0.05]))
        rec = isa.VpuRecord(
            isa.VpuMicro.REQUANT,
            isa.VpuDescriptor(src=0x100, aux=0x200, dst=0x300, count=4),
            s_dst=1.0, misc=isa.MISC_REQUANT_PER_CHANNEL_DST)
        ref_exec.vpu_exec(mem, rec)
        self.assertEqual(load_i8(mem, 0x300, 4), [127, 100, 50, 20])

    def test_add_rescales_both_inputs(self) -> None:
        mem = ref_exec.Memory()
        mem.load_bytes(0x100, i8([100, -50, 12, -7]))
        mem.load_bytes(0x110, i8([10, 20, -6, 3]))
        rec = isa.VpuRecord(isa.VpuMicro.ADD,
                            isa.VpuDescriptor(src=0x100, aux=0x110, dst=0x200, count=4),
                            s_src=0.02, s_aux=0.1, s_dst=0.05)
        ref_exec.vpu_exec(mem, rec)
        expected = [max(-128, min(127, haz((a * 0.02 + b * 0.1) / 0.05)))
                    for a, b in zip([100, -50, 12, -7], [10, 20, -6, 3])]
        self.assertEqual(load_i8(mem, 0x200, 4), expected)

    def test_argmax_uses_the_scale_table_and_breaks_ties_low(self) -> None:
        mem = ref_exec.Memory()
        src = [10, 20, 5, 20]
        mem.load_bytes(0x100, b"".join(int(v).to_bytes(4, "little", signed=True) for v in src))
        mem.load_bytes(0x200, load_f32([0.1, 0.01, 1.0, 0.01]))
        rec = isa.VpuRecord(isa.VpuMicro.ARGMAX,
                            isa.VpuDescriptor(src=0x100, aux=0x200, dst=0x300, count=4, elem=4))
        self.assertEqual(int(rec.faults()), 0)
        ref_exec.vpu_exec(mem, rec)
        self.assertEqual(mem.read_u32(0x300), 2)          # 5*1.0 is the largest
        mem.load_bytes(0x200, load_f32([1.0, 0.001, 1.0, 0.001]))
        ref_exec.vpu_exec(mem, rec)
        self.assertEqual(mem.read_u32(0x300), 0)          # tie (10 == 10) -> lowest

    def test_copy_and_gather(self) -> None:
        mem = ref_exec.Memory()
        mem.load_bytes(0x100, i8([7, 8, 9, 10, 11, 12]))
        mem.write_u32(0x180, 2)
        gath = isa.VpuRecord(
            isa.VpuMicro.GATHER,
            isa.VpuDescriptor(src=0x100, aux=0, dst=0x200, count=2, stride_src=2),
            misc=(0x180 << isa.MISC_IDX_ADDR_SHIFT))
        self.assertEqual(int(gath.faults()), 0)
        ref_exec.vpu_exec(mem, gath)
        self.assertEqual(load_i8(mem, 0x200, 2), [11, 12])   # row 2 of 2-byte rows
        copy = isa.VpuRecord(isa.VpuMicro.COPY,
                             isa.VpuDescriptor(src=0x100, aux=0, dst=0x300, count=6))
        ref_exec.vpu_exec(mem, copy)
        self.assertEqual(load_i8(mem, 0x300, 6), [7, 8, 9, 10, 11, 12])

    def test_cycle_model_is_defined_for_every_micro_op(self) -> None:
        for micro in isa.VpuMicro:
            rec = isa.VpuRecord(micro, isa.VpuDescriptor(src=0, aux=0, dst=0, count=8))
            self.assertGreater(ref_exec.estimate_vpu_cycles(rec), 0)


class VpuEncodingTest(unittest.TestCase):
    def test_packet_and_descriptor_round_trip(self) -> None:
        rec = isa.VpuRecord(isa.VpuMicro.REQUANT,
                            isa.VpuDescriptor(src=0x100, aux=0x200, dst=0x300,
                                              count=128, elem=4),
                            s_src=0.02, s_aux=0.03, s_beta=0.004, s_dst=0.05,
                            eps=1e-5, misc=0x1234)
        packet = rec.to_packet(desc_idx=2, comp_token=3)
        self.assertEqual(packet.opcode, isa.Op.VPU)
        self.assertEqual(packet.imm0, int(isa.VpuMicro.REQUANT))
        self.assertEqual(isa.VpuRecord.from_packet(packet, rec.desc.encode()), rec)
        self.assertEqual(isa.Packet.from_bytes(packet.to_bytes()), packet)
        self.assertEqual(isa.VpuDescriptor.from_raw(rec.desc.encode()), rec.desc)

    def test_f32_params_are_what_the_mirror_sees(self) -> None:
        rec = isa.VpuRecord(isa.VpuMicro.COPY, isa.VpuDescriptor(count=8), s_src=0.1)
        self.assertNotEqual(rec.s_src, 0.1)                # rounded to binary32
        self.assertAlmostEqual(rec.s_src, 0.1, places=7)
        self.assertEqual(isa.VpuRecord(isa.VpuMicro.COPY, isa.VpuDescriptor(count=8),
                                       s_src=rec.s_src), rec)

    def test_reserved_payload_words_are_rejected(self) -> None:
        rec = isa.VpuRecord(isa.VpuMicro.COPY, isa.VpuDescriptor(count=4))
        packet = rec.to_packet()
        words = list(packet.payload)
        for index in (0, 7, 12):
            bad = list(words)
            bad[index] = 1
            with self.assertRaises(isa.IsaError):
                isa.VpuRecord.from_packet(isa.Packet.from_words(isa.Op.VPU, bad,
                                                                imm0=int(rec.micro)),
                                          rec.desc.encode())

    def test_kind_and_bounds_are_checked(self) -> None:
        rec = isa.VpuRecord(isa.VpuMicro.COPY,
                            isa.VpuDescriptor(src=0x100, aux=0, dst=isa.MEM_BYTES - 4,
                                              count=8))
        self.assertEqual(int(rec.faults()), int(isa.Err.DESC_OOB))
        attn_desc = isa.AttnDescriptor(0x100, 0x200, 0x300, 0x400, 8, 4, 8, 8).encode()
        packet = rec.to_packet(desc_idx=0)
        self.assertEqual(int(isa.check_packet(packet, [attn_desc],
                                              mode=isa.ISA_LEVEL_V03)),
                         int(isa.Err.DESC_KIND))
        good = isa.VpuDescriptor(src=0x100, aux=0, dst=0x200, count=8).encode()
        self.assertEqual(int(isa.check_packet(packet, [good], mode=isa.ISA_LEVEL_V03)),
                         int(isa.Err.NONE))

    def test_op3_needs_level_three(self) -> None:
        rec = isa.VpuRecord(isa.VpuMicro.COPY,
                            isa.VpuDescriptor(src=0x100, aux=0, dst=0x200, count=8))
        table = [rec.desc.encode()]
        self.assertEqual(int(isa.check_packet(rec.to_packet(), table)), int(isa.Err.OPCODE))
        self.assertEqual(int(isa.check_packet(rec.to_packet(), table,
                                              mode=isa.ISA_LEVEL_V02)),
                         int(isa.Err.OPCODE))
        self.assertEqual(int(isa.check_packet(rec.to_packet(), table,
                                              mode=isa.ISA_LEVEL_V03)),
                         int(isa.Err.NONE))

    def test_lnorm_needs_a_beta_scale(self) -> None:
        rec = isa.VpuRecord(isa.VpuMicro.LNORM,
                            isa.VpuDescriptor(src=0x100, aux=0x200, dst=0x300, count=4),
                            s_beta=0.0)
        with self.assertRaises(isa.IsaError):
            rec.faults()


class V03CapabilityTest(unittest.TestCase):
    def test_page_needs_vpu_caps(self) -> None:
        header = isa.MirrorHeader(isa_level=isa.ISA_LEVEL_V03,
                                  required_caps=isa.CAPS2_V03_IMAGE)
        self.assertEqual(header.check(), isa.Err.NONE)
        self.assertEqual(header.check(caps2=isa.CAPS2_MODEL_V02),
                         isa.Err.UNSUPPORTED_CAP)
        self.assertEqual(header.check(caps2=0, isa_level=isa.ISA_LEVEL_V01),
                         isa.Err.UNSUPPORTED_CAP)
        # a v0.1 page is still fine on a v0.3 device
        self.assertEqual(isa.MirrorHeader().check(), isa.Err.NONE)

    def test_v02_image_still_runs_on_a_v03_device(self) -> None:
        built = tiny_decoder.prepare_v2("gqa2")
        mem, run = built.run()
        self.assertFalse(run.faulted)
        self.assertGreater(len(run.host_trace), 0)          # v0.2 still uses host steps
        self.assertEqual(built.program.header.isa_level, isa.ISA_LEVEL_V02)

    def test_unsupported_page_writes_nothing(self) -> None:
        built = tiny_decoder.prepare_v3("gqa2")
        mem = tiny_decoder.load_image_v3(built.cfg, built.model, built.quant,
                                         built.layout, built.tokens)
        before = mem.snapshot()
        run = tiny_decoder.run_plan(built.programs[0], mem, caps2=isa.CAPS2_MODEL_V02)
        self.assertTrue(run.faulted)
        self.assertFalse(run.admitted)
        self.assertEqual(run.error_code, int(isa.Err.UNSUPPORTED_CAP))
        self.assertEqual(run.results, [])
        self.assertEqual(mem.snapshot(), before)


class V03LayerTest(unittest.TestCase):
    """The whole layer, eight pages, zero host steps."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.results = {name: tiny_decoder.evaluate_v3(name)
                       for name in ("gqa2", "gqa8")}

    def test_no_host_steps_anywhere(self) -> None:
        for name, result in self.results.items():
            built = result["built"]
            with self.subTest(config=name):
                self.assertEqual(built.host_steps, 0)
                for program in result["programs"]:
                    self.assertEqual([s["kind"] for s in program.steps],
                                     ["isa"] * len(program.steps))
                self.assertEqual(result["report"]["runtime"]["host_steps"], 0)

    def test_one_page_per_position(self) -> None:
        for name, result in self.results.items():
            built = result["built"]
            with self.subTest(config=name):
                self.assertEqual(len(result["programs"]), len(built.tokens))
                self.assertEqual([p.header.page_id for p in result["programs"]],
                                 list(range(len(built.tokens))))
                self.assertEqual([p.header.isa_level for p in result["programs"]],
                                 [isa.ISA_LEVEL_V03] * len(built.tokens))

    def test_every_packet_is_legal(self) -> None:
        for name, result in self.results.items():
            for program in result["programs"]:
                for seg in program.segments:
                    with self.subTest(config=name, segment=seg.name):
                        self.assertLessEqual(len(seg), isa.PKT_DEPTH)
                        table = [int.from_bytes(
                            program.descriptor_table(seg.index)[i * 16:(i + 1) * 16],
                            "little") for i in range(isa.DESC_DEPTH)]
                        for packet in seg.packets:
                            self.assertEqual(
                                isa.check_packet(packet, table, mode=isa.ISA_LEVEL_V03),
                                isa.Err.NONE)

    def test_vpu_ops_per_page(self) -> None:
        for name, result in self.results.items():
            cfg = tiny_decoder.GQA_CONFIGS[name]
            expected = 13 + 2 * cfg.kv_heads        # 13 fixed ops + per-KV-head requants
            for program in result["programs"]:
                with self.subTest(config=name, page=program.header.page_id):
                    self.assertEqual(program.stats()["vpu_packets"], expected)

    def test_rollout_covers_the_prompt(self) -> None:
        for name, result in self.results.items():
            runtime = result["report"]["runtime"]
            with self.subTest(config=name):
                self.assertEqual(runtime["pages"], len(result["built"].tokens))
                self.assertGreater(runtime["cycles"], 0)
                self.assertGreater(runtime["vpu_ops"], 0)
                # the KV cache is fully populated after the rollout
                self.assertEqual(result["report"]["rollout"][-1]["position"],
                                 len(result["built"].tokens) - 1)

    def test_logits_match_the_float_golden(self) -> None:
        for name, result in self.results.items():
            err = result["report"]["errors"]["logits_vs_golden"]
            outputs = result["report"]["outputs"]
            with self.subTest(config=name):
                self.assertGreater(err["cosine"], 0.99)
                self.assertLess(err["relative_rms"], 0.15)
                self.assertTrue(err["top1_match"])
                self.assertEqual(outputs["next_token_word"], outputs["hw_top1"])
                shared = set(outputs["golden_top5"]) & set(outputs["hw_top5"])
                self.assertGreaterEqual(len(shared), 4)

    def test_attention_matches_the_float_golden(self) -> None:
        for name, result in self.results.items():
            err = result["report"]["errors"]["attn_vs_golden"]
            with self.subTest(config=name):
                self.assertGreater(err["cosine"], 0.98)
                self.assertLess(err["relative_rms"], 0.25)

    def test_error_grows_through_the_layer(self) -> None:
        for name, result in self.results.items():
            stages = result["report"]["errors"]["stages_vs_golden"]
            with self.subTest(config=name):
                for key in ("x1", "y1", "x2", "ffn_hidden", "y2", "x3"):
                    self.assertIn(key, stages)
                    self.assertLess(stages[key]["relative_rms"], 0.2, key)

    def test_temperature_is_unchanged(self) -> None:
        for name, result in self.results.items():
            with self.subTest(config=name):
                self.assertAlmostEqual(
                    result["report"]["temperature"]["mismatch_factor"], 1.0, places=12)

    def test_capabilities_are_declared_and_gated(self) -> None:
        for name, result in self.results.items():
            report = result["report"]
            with self.subTest(config=name):
                self.assertEqual(int(report["page_header"]["required_caps"], 16),
                                 isa.CAPS2_V03_IMAGE)
                self.assertEqual(report["capability_check"]["v03_device"], "NONE")
                self.assertEqual(report["capability_check"]["v02_device"],
                                 "UNSUPPORTED_CAP")
                self.assertEqual(report["capability_check"]["v01_device"],
                                 "UNSUPPORTED_CAP")

    def test_store_fits_and_stream_is_deterministic(self) -> None:
        for name, result in self.results.items():
            with self.subTest(config=name):
                self.assertLess(result["report"]["stats"]["store_used_bytes"], isa.MEM_BYTES)
        again = tiny_decoder.prepare_v3("gqa8")
        self.assertEqual(again.programs[-1].packet_stream(),
                         self.results["gqa8"]["programs"][-1].packet_stream())

    def test_kv_cache_holds_every_position(self) -> None:
        built = self.results["gqa2"]["built"]
        mem, runs = self.results["gqa2"]["built"].run()
        cfg = built.cfg
        for pos in range(len(built.tokens)):
            row = load_i8(mem, built.layout.kv_cache.addr + pos * cfg.token_stride,
                          cfg.token_stride)
            self.assertTrue(any(v != 0 for v in row), f"position {pos} not cached")
        self.assertEqual(len(runs), len(built.tokens))

    def test_argmax_write_is_inside_the_image(self) -> None:
        built = self.results["gqa2"]["built"]
        mem, _ = built.run()
        self.assertLess(mem.read_u32(built.layout.next_token.addr),
                        built.cfg.vocab)


if __name__ == "__main__":
    unittest.main()
