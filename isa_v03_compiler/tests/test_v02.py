"""v0.2 tests: GQA head mapping, int8 KV, new descriptors and capability gating.

The v0.1 suite (test_isa / test_ref_exec / test_compiler / test_tiny_decoder) is
untouched on purpose: everything here is additive, and the last class re-runs a
v0.1 image through the v0.2-aware executor to prove it is bit-identical.
"""
from __future__ import annotations

import dataclasses
import unittest

import numpy as np

from isa_v03_compiler import compiler, isa, ref_exec, tiny_decoder


class V02CodecTest(unittest.TestCase):
    def test_packet_payload_round_trip(self) -> None:
        words = [0] + list(range(1, 14))
        packet = isa.Packet.from_words(isa.Op.KV_META, words, comp_token=3)
        self.assertEqual(packet.payload, tuple((w & 0xFFFFFFFF) for w in words))
        self.assertEqual(isa.Packet.from_bytes(packet.to_bytes()), packet)
        self.assertEqual(isa.Packet.from_hex(packet.to_hex()), packet)
        self.assertEqual(len(packet.to_bytes()), isa.PKT_BYTES)

    def test_v01_packet_keeps_an_empty_payload_tail(self) -> None:
        packet = isa.Packet(opcode=isa.Op.GEMM, desc_idx=1, comp_token=1)
        self.assertEqual(packet.ext, ())
        self.assertEqual(packet.to_bytes()[16:], bytes(isa.PKT_BYTES - 16))
        decoded = isa.Packet.from_bytes(packet.to_bytes())
        self.assertEqual(decoded, packet)

    def test_kv_meta_round_trip(self) -> None:
        meta = isa.KvMeta(meta_id=1, kv_base=0x2000, token_stride=64, head_stride=16,
                          kv_heads=2, q_per_kv=2, seq_len=8,
                          k_scale=isa.to_bf16(0.022), v_scale=isa.to_bf16(0.019),
                          k_zp=-3, v_zp=5, layer_id=2)
        words = meta.words()
        self.assertEqual(words[0], 0)                     # not the opcode
        self.assertEqual(words[6], 2 | 2 << 8)            # Hkv | q_per_kv << 8
        self.assertEqual(words[11], 1 | 2 << 8)           # meta_id | layer_id << 8
        self.assertEqual(isa.KvMeta.from_packet(meta.to_packet()), meta)
        self.assertEqual(isa.KvMeta.from_words(words), meta)

    def test_kv_meta_addresses_are_token_major(self) -> None:
        meta = isa.KvMeta(meta_id=1, kv_base=0x1000, token_stride=64, head_stride=16,
                          kv_heads=2, q_per_kv=4, seq_len=8,
                          k_scale=0.02, v_scale=0.02)
        for pos in range(8):
            for head in range(2):
                k, v = meta.address(pos, head)
                self.assertEqual(k, 0x1000 + pos * 64 + head * 16)
                self.assertEqual(v, k + 32)               # V block after all K heads
        with self.assertRaises(isa.IsaError):
            meta.address(8, 0)
        with self.assertRaises(isa.IsaError):
            meta.address(0, 2)

    def test_kv_meta_validation(self) -> None:
        base = dict(meta_id=1, kv_base=0, token_stride=64, head_stride=16,
                    kv_heads=2, q_per_kv=2, seq_len=8, k_scale=isa.to_bf16(0.02),
                    v_scale=isa.to_bf16(0.02))
        for bad in ({"meta_id": 128}, {"q_per_kv": 0}, {"kv_heads": 0},
                    {"token_stride": 16}, {"seq_len": 0}, {"k_scale": 0.0},
                    {"k_scale": 0.0220000001}, {"seg_shift": 32}, {"k_zp": 200},
                    {"kv_base": 1 << 40}):
            with self.subTest(field=bad), self.assertRaises(isa.IsaError):
                isa.KvMeta(**{**base, **bad}).validate()
        # token_stride must fit K and V of every head
        isa.KvMeta(**{**base, "token_stride": 32}).validate()

    def test_mask_of_kv_meta_is_rejected(self) -> None:
        good = isa.KvMeta(meta_id=1, kv_base=0, token_stride=64, head_stride=16,
                          kv_heads=2, q_per_kv=2, seq_len=8,
                          k_scale=isa.to_bf16(0.02), v_scale=isa.to_bf16(0.02)).words()
        for index in (0, 13):
            words = list(good)
            words[index] = 7
            with self.assertRaises(isa.IsaError):
                isa.KvMeta.from_words(words)
        words = list(good)
        words[1] = 0x8                     # reserved flag bit
        with self.assertRaises(isa.IsaError):
            isa.KvMeta.from_words(words)

    def test_token_slots_round_trip_and_limits(self) -> None:
        slots = isa.TokenSlots(slot_count=8, table_addr=0x100, step_id=12,
                               clear_done=True)
        self.assertEqual(isa.TokenSlots.from_packet(slots.to_packet()), slots)
        self.assertEqual(slots.words()[4], 32)            # fixed slot stride
        for bad in ({"slot_count": 0}, {"slot_count": 33}, {"slot_stride": 16}):
            with self.subTest(field=bad), self.assertRaises(isa.IsaError):
                isa.TokenSlots(**{**{"slot_count": 1, "table_addr": 0x100,
                                     "step_id": 1}, **bad}).validate()
        fits = isa.TokenSlots(slot_count=32, table_addr=isa.MEM_BYTES - 32 * 32, step_id=1)
        self.assertEqual(fits.faults(), isa.Err.NONE)
        self.assertEqual(isa.TokenSlots(slot_count=32, table_addr=isa.MEM_BYTES - 16,
                                        step_id=1).faults(), isa.Err.DESC_OOB)

    def test_slice_map_round_trip(self) -> None:
        smap = isa.SliceMap(slice_count=4, slice_id=2, work_base=16, work_count=8,
                            rows_per_slice=2, weight_multicast=True)
        self.assertEqual(isa.SliceMap.from_packet(smap.to_packet()), smap)
        with self.assertRaises(isa.IsaError):
            isa.SliceMap(slice_count=4, slice_id=4, work_base=0, work_count=1).validate()

    def test_extended_flags_reject_reserved_bits(self) -> None:
        flags = isa.attn_v2_flags(3)
        self.assertEqual(isa.FLAG2_KV_META_ID.get(flags), 3)
        self.assertTrue(isa.FLAG2_KV_INT8.get(flags))
        with self.assertRaises(isa.IsaError):
            isa.attn_v2_flags(128)
        table = [isa.AttnDescriptor(0x100, 0x200, 0x300, 0x400, 8, 4, 8, 8).encode()]
        packet = isa.Packet.from_words(isa.Op.ATTN, [1 << 27, 0] + [0] * 12)
        self.assertEqual(int(isa.check_packet(packet, table, mode=isa.ISA_LEVEL_V02)),
                         int(isa.Err.KV_META))

    def test_bf16_scale_round_trip_is_what_the_mirror_sees(self) -> None:
        value = 0.0221
        rounded = isa.to_bf16(value)
        self.assertNotEqual(rounded, value)
        self.assertAlmostEqual(rounded, value, places=4)
        self.assertEqual(isa.to_bf16(rounded), rounded)
        self.assertEqual(isa.bf16_bits_to_f32(isa.f32_to_bf16_bits(1.0)), 1.0)

    def test_spec_parity_still_holds(self) -> None:
        self.assertEqual(isa.verify_against_spec(), [])
        self.assertEqual(isa.check_packet(isa.Packet(opcode=isa.Op.NOP), []), isa.Err.NONE)


class CapabilityTest(unittest.TestCase):
    def test_v01_image_is_admitted_on_a_v02_device(self) -> None:
        header = isa.MirrorHeader()
        self.assertEqual(header.check(), isa.Err.NONE)
        self.assertEqual(header.check(caps2=0, isa_level=isa.ISA_LEVEL_V01), isa.Err.NONE)

    def test_v02_image_needs_level_and_caps(self) -> None:
        image = isa.MirrorHeader(isa_level=isa.ISA_LEVEL_V02,
                                 required_caps=isa.CAPS2_GQA_IMAGE)
        self.assertEqual(image.check(), isa.Err.NONE)
        self.assertEqual(image.check(isa_level=isa.ISA_LEVEL_V01), isa.Err.UNSUPPORTED_CAP)
        self.assertEqual(image.check(caps2=isa.CAPS2_GQA_IMAGE & ~isa.CAPS2_KV_INT8),
                         isa.Err.UNSUPPORTED_CAP)
        # our model does not implement the M=1/2 PE datapath
        self.assertEqual(isa.MirrorHeader(isa_level=isa.ISA_LEVEL_V02,
                                          required_caps=isa.CAPS2_M2_128).check(),
                         isa.Err.UNSUPPORTED_CAP)

    def test_rejected_page_runs_nothing(self) -> None:
        built = tiny_decoder.prepare_v2("gqa2")
        mem = _gqa_mem(built)
        before = mem.snapshot()
        rejected = dataclasses.replace(built.program.header,
                                       required_caps=isa.CAPS2_GQA_IMAGE | isa.CAPS2_M2_128)
        built.program.header = rejected
        run = tiny_decoder.run_plan(built.program, mem)
        self.assertTrue(run.faulted)
        self.assertFalse(run.admitted)
        self.assertEqual(run.error_code, int(isa.Err.UNSUPPORTED_CAP))
        self.assertEqual(run.results, [])
        self.assertEqual(run.host_trace, [])
        self.assertEqual(mem.snapshot(), before)

    def test_unknown_opcode_on_a_v01_core(self) -> None:
        meta = isa.KvMeta(meta_id=1, kv_base=0, token_stride=64, head_stride=16,
                          kv_heads=2, q_per_kv=2, seq_len=8, k_scale=0.02, v_scale=0.02)
        packet = meta.to_packet()
        self.assertEqual(int(isa.check_packet(packet, [0] * 16)),
                         int(isa.Err.OPCODE))
        self.assertEqual(int(isa.check_packet(packet, [0] * 16, mode=isa.ISA_LEVEL_V02)),
                         int(isa.Err.NONE))


class GqaAddressTest(unittest.TestCase):
    """q_head -> kv_head traces for the two requested ratios."""

    def _view(self, kv_heads: int, q_per_kv: int, d: int, kv_base: int = 0x800):
        return isa.KvMeta(meta_id=1, kv_base=kv_base, token_stride=2 * kv_heads * d,
                          head_stride=d, kv_heads=kv_heads, q_per_kv=q_per_kv,
                          seq_len=4, k_scale=0.02, v_scale=0.02)

    def _run(self, view: isa.KvMeta, q_head: int, d: int) -> ref_exec.AttnDetailV2:
        mem = ref_exec.Memory()
        q_addr = 0x100
        for i in range(d):
            mem.write_u8(q_addr + i, (i + 1) & 0x7F)
        # distinct, non-zero K/V bytes so a wrong address cannot match by luck
        for pos in range(4):
            for head in range(view.kv_heads):
                k_addr, v_addr = view.address(pos, head)
                for i in range(d):
                    mem.write_u8(k_addr + i, 1 + (pos * 7 + head * 3 + i) % 40)
                    mem.write_u8(v_addr + i, 1 + (pos * 11 + head * 5 + i) % 60)
        desc = isa.AttnDescriptor(base_q=q_addr, base_k=view.address(0, q_head // view.q_per_kv)[0],
                                  base_v=view.address(0, q_head // view.q_per_kv)[1],
                                  base_o=0x400, d=d, s=4,
                                  stride_k=view.token_stride, stride_v=view.token_stride)
        return ref_exec.attn_decode_detail_v2(mem, desc, view, q_head,
                                              q_head // view.q_per_kv)

    def test_2_to_1_mapping(self) -> None:
        view = self._view(kv_heads=2, q_per_kv=2, d=16)
        self.assertEqual([view.kv_head_for(h) for h in range(4)], [0, 0, 1, 1])
        seen = {}
        for q_head in range(4):
            detail = self._run(view, q_head, 16)
            seen[q_head] = (detail.kv_head, detail.base_k, detail.base_v)
        self.assertEqual(seen[0], (0, 0x800, 0x800 + 32))
        self.assertEqual(seen[1], (0, 0x800, 0x800 + 32))
        self.assertEqual(seen[2], (1, 0x800 + 16, 0x800 + 48))
        self.assertEqual(seen[3], (1, 0x800 + 16, 0x800 + 48))
        # successive keys are token_stride apart
        self.assertEqual(view.token_stride, 64)

    def test_8_to_1_mapping(self) -> None:
        view = self._view(kv_heads=1, q_per_kv=8, d=8)
        self.assertEqual(sorted({view.kv_head_for(h) for h in range(8)}), [0])
        for q_head in range(8):
            detail = self._run(view, q_head, 8)
            self.assertEqual((detail.kv_head, detail.base_k, detail.base_v),
                             (0, 0x800, 0x808))
        self.assertEqual(view.token_stride, 16)

    def test_address_disagreement_is_a_fault(self) -> None:
        view = self._view(kv_heads=2, q_per_kv=2, d=16)
        desc = isa.AttnDescriptor(base_q=0x100, base_k=0x800, base_v=0x820,
                                  base_o=0x400, d=16, s=4, stride_k=64, stride_v=64)
        with self.assertRaises(ref_exec.RefExecError):
            ref_exec.attn_decode_detail_v2(ref_exec.Memory(), desc, view, 2, 1)
        bad_stride = isa.AttnDescriptor(base_q=0x100, base_k=0x800, base_v=0x820,
                                        base_o=0x400, d=16, s=4, stride_k=32,
                                        stride_v=32)
        with self.assertRaises(ref_exec.RefExecError):
            ref_exec.attn_decode_detail_v2(ref_exec.Memory(), bad_stride, view, 0, 0)
        with self.assertRaises(ref_exec.RefExecError):
            ref_exec.attn_decode_detail_v2(ref_exec.Memory(), desc, view, 3, 0)

    def test_zero_point_behaviour(self) -> None:
        view = self._view(kv_heads=1, q_per_kv=2, d=8)
        mem = ref_exec.Memory()
        for i in range(8):
            mem.write_u8(0x100 + i, i + 1)
        for pos in range(4):
            k_addr, v_addr = view.address(pos, 0)
            for i in range(8):
                mem.write_u8(k_addr + i, (i * 3 + pos) % 50 + 1)
                mem.write_u8(v_addr + i, (i * 5 + pos * 2) % 70 + 1)
        desc = isa.AttnDescriptor(base_q=0x100, base_k=view.address(0, 0)[0],
                                  base_v=view.address(0, 0)[1], base_o=0x400,
                                  d=8, s=4, stride_k=view.token_stride,
                                  stride_v=view.token_stride)
        plain = ref_exec.attn_decode_detail_v2(mem, desc, view, 0, 0)
        shifted = dataclasses.replace(view, k_zp=9)
        same = ref_exec.attn_decode_detail_v2(mem, desc, shifted, 0, 0)
        self.assertNotEqual(plain.scores, same.scores)      # scores move ...
        self.assertEqual(plain.weights, same.weights)       # ... weights do not
        v_shift = dataclasses.replace(view, v_zp=4)
        moved = ref_exec.attn_decode_detail_v2(mem, desc, v_shift, 0, 0)
        self.assertLess(sum(moved.outputs), sum(plain.outputs))


class GqaDecoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.results = {name: tiny_decoder.evaluate_v2(name)
                       for name in ("gqa2", "gqa8")}

    def test_configs_cover_the_two_ratios(self) -> None:
        self.assertEqual((tiny_decoder.GQA2.q_per_kv, tiny_decoder.GQA2.kv_heads), (2, 2))
        self.assertEqual((tiny_decoder.GQA8.q_per_kv, tiny_decoder.GQA8.kv_heads), (8, 1))
        for cfg in (tiny_decoder.GQA2, tiny_decoder.GQA8):
            self.assertEqual(cfg.heads * cfg.head_dim, cfg.hidden)
            self.assertEqual(cfg.token_stride, 2 * cfg.kv_heads * cfg.head_dim)

    def test_program_shape(self) -> None:
        for name, result in self.results.items():
            stats = result["report"]["stats"]
            with self.subTest(config=name):
                self.assertLessEqual(stats["max_packets_per_segment"], isa.PKT_DEPTH)
                self.assertLess(stats["store_used_bytes"], isa.MEM_BYTES)
                self.assertEqual(stats["control_packets"],
                                 1 + tiny_decoder.GQA_CONFIGS[name].kv_heads)
                self.assertEqual(stats["attn_packets"],
                                 tiny_decoder.GQA_CONFIGS[name].heads)

    def test_logits_match_the_float_golden(self) -> None:
        for name, result in self.results.items():
            err = result["report"]["errors"]["logits_vs_golden"]
            outputs = result["report"]["outputs"]
            with self.subTest(config=name):
                self.assertGreater(err["cosine"], 0.99)
                self.assertLess(err["relative_rms"], 0.08)
                self.assertTrue(err["top1_match"])
                shared = set(outputs["golden_top5"]) & set(outputs["hw_top5"])
                self.assertGreaterEqual(len(shared), 4)

    def test_attention_matches_the_float_attention(self) -> None:
        for name, result in self.results.items():
            err = result["report"]["errors"]["attn_vs_golden"]
            with self.subTest(config=name):
                self.assertGreater(err["cosine"], 0.98)
                self.assertLess(err["relative_rms"], 0.12)

    def test_temperature_is_exact_after_bf16_rounding(self) -> None:
        for name, result in self.results.items():
            temp = result["report"]["temperature"]
            with self.subTest(config=name):
                self.assertAlmostEqual(temp["mismatch_factor"], 1.0, places=12)
                self.assertNotEqual(temp["k_scale_bf16"], temp["target_product"] ** 0.5)

    def test_operand_clipping_is_bounded(self) -> None:
        for name, result in self.results.items():
            clip = result["report"]["clipping"]
            with self.subTest(config=name):
                for key in ("q", "k", "v"):
                    self.assertLess(clip[key], 0.08, f"{key} clipping too high")

    def test_kv_image_is_token_major_and_quantised_per_head(self) -> None:
        built = self.results["gqa2"]["built"]
        cfg = built.cfg
        kv = tiny_decoder.gqa_quantized_kv(cfg, built.model, built.quant,
                                           built.tokens[:-1])
        self.assertEqual(kv.shape, (len(built.tokens) - 1, cfg.token_stride))
        self.assertEqual(kv.dtype, np.int8)
        self.assertTrue(np.all(np.abs(kv.astype(int)) <= 127))
        self.assertNotEqual(float(built.quant.v_scale[0]), float(built.quant.v_scale[1]))

    def test_control_packets_precede_attention(self) -> None:
        program = self.results["gqa2"]["program"]
        kinds = [int(p.opcode) for p in program.packets()]
        first_attn = kinds.index(int(isa.Op.ATTN))
        self.assertIn(int(isa.Op.KV_META), kinds[:first_attn])
        self.assertIn(int(isa.Op.TOKEN_SLOTS), kinds[:first_attn])
        self.assertEqual(kinds.count(int(isa.Op.KV_META)), 2)

    def test_every_segment_is_a_valid_v02_run(self) -> None:
        for name, result in self.results.items():
            program = result["program"]
            for seg in program.segments:
                with self.subTest(config=name, segment=seg.name):
                    self.assertLessEqual(len(seg), isa.PKT_DEPTH)
                    self.assertLessEqual(len(seg.descriptors), isa.DESC_DEPTH)
                    table = [int.from_bytes(
                        program.descriptor_table(seg.index)[i * 16:(i + 1) * 16], "little")
                        for i in range(isa.DESC_DEPTH)]
                    for packet in seg.packets:
                        self.assertEqual(
                            isa.check_packet(packet, table, mode=isa.ISA_LEVEL_V02),
                            isa.Err.NONE)

    def test_stream_is_deterministic(self) -> None:
        again = tiny_decoder.prepare_v2("gqa8")
        self.assertEqual(again.program.packet_stream(),
                         self.results["gqa8"]["program"].packet_stream())

    def test_manifest_declares_the_page_capabilities(self) -> None:
        import json

        manifest = json.loads(self.results["gqa2"]["program"].manifest_text())
        self.assertEqual(manifest["format"], "opennpu-isa-v02-compile-manifest")
        self.assertEqual(manifest["isa_version"], "0.2")
        header = manifest["page_header"]
        self.assertEqual(int(header["isa_level"], 16), isa.ISA_LEVEL_V02)
        self.assertEqual(int(header["required_caps"], 16), isa.CAPS2_GQA_IMAGE)
        ids = {gap["id"] for gap in manifest["gaps"]}
        self.assertIn("no-m1-m2-datapath", ids)
        self.assertIn("kv-scale-bf16", ids)


class V01ReplayTest(unittest.TestCase):
    """The v0.1 image must replay bit-identically on the v0.2 executor."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.built = tiny_decoder.prepare()

    def test_v01_program_has_no_v02_artifacts(self) -> None:
        program = self.built.program
        self.assertFalse(program.is_v2)
        self.assertEqual(program.header.required_caps, 0)
        for packet in program.packets():
            self.assertEqual(packet.ext, ())
        stats = program.stats()
        self.assertEqual((stats["packets"], stats["segments"]), (644, 81))
        self.assertEqual(stats["control_packets"], 0)
        self.assertEqual(len(program.packet_stream()), 644 * isa.PKT_BYTES)

    def test_v01_image_replays_identically_on_a_v02_device(self) -> None:
        mem_v1 = _fresh_mem(self.built)
        run_v1 = tiny_decoder.run_plan(self.built.program, mem_v1,
                                       isa_level=isa.ISA_LEVEL_V01, caps2=0)
        mem_v2 = _fresh_mem(self.built)
        run_v2 = tiny_decoder.run_plan(self.built.program, mem_v2)   # v0.2 device
        for run in (run_v1, run_v2):
            self.assertFalse(run.faulted, run.message)
            self.assertTrue(run.admitted)
        self.assertEqual(bytes(mem_v1.data), bytes(mem_v2.data))
        self.assertEqual([r.done_mask for r in run_v1.results],
                         [r.done_mask for r in run_v2.results])
        mem_default, _ = self.built.run()
        self.assertEqual(bytes(mem_default.data), bytes(mem_v2.data))

    def test_v01_packets_are_rejected_in_v02_payload_space(self) -> None:
        # a v0.1 ATTN packet has no extended flags, so it is executed as v0.1 even
        # when the executor is told it speaks v0.2
        program = self.built.program
        attn = [p for p in program.packets() if p.opcode == isa.Op.ATTN]
        self.assertTrue(attn)
        for packet in attn:
            self.assertEqual(packet.imm1, 0)
            self.assertEqual(int(isa.check_packet(packet, [0] * 16,
                                                  mode=isa.ISA_LEVEL_V02)),
                             int(isa.Err.DESC_INVALID))


def _gqa_mem(built: tiny_decoder.BuiltGqaStep) -> ref_exec.Memory:
    cfg = built.cfg
    kv = tiny_decoder.gqa_quantized_kv(cfg, built.model, built.quant, built.tokens[:-1])
    x_i8 = tiny_decoder.quantize(built.model.embed[built.tokens[-1]], built.quant.s_x)
    return tiny_decoder.load_gqa_image(cfg, built.model, built.quant, built.layout, kv, x_i8)


def _fresh_mem(built: tiny_decoder.BuiltStep) -> ref_exec.Memory:
    position = len(built.tokens) - 1
    kvk, kvv = tiny_decoder.quantized_prefill(built.model, built.quant,
                                              built.tokens[:-1])
    x_i8 = tiny_decoder.quantize(built.model.embed[built.tokens[-1]], built.quant.s_x)
    return tiny_decoder.load_image(built.model, built.quant, built.layout, kvk, kvv,
                                   x_i8, position)


if __name__ == "__main__":
    unittest.main()
