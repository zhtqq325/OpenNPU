"""Codec tests: field layout vs the spec, round-trip, validation, LUT."""
from __future__ import annotations

import unittest

from isa_v01_compiler import isa


class SpecParityTest(unittest.TestCase):
    def test_module_matches_spec_json(self) -> None:
        problems = isa.verify_against_spec()
        self.assertEqual(problems, [], "codec drifted from spec/isa_v01.json")

    def test_packet_fields_tile_the_word(self) -> None:
        covered = 0
        for field in isa.PACKET_FIELDS:
            span = ((1 << field.width) - 1) << field.lsb
            self.assertEqual(covered & span, 0, f"{field.name} overlaps")
            covered |= span
        self.assertEqual(covered, (1 << isa.PKT_BITS) - 1)

    def test_descriptor_fields_tile_126_bits(self) -> None:
        for fields in (isa.GEMM_FIELDS + isa.DESC_COMMON_FIELDS,
                       isa.ATTN_FIELDS + isa.DESC_COMMON_FIELDS):
            covered = 0
            for field in fields:
                span = ((1 << field.width) - 1) << field.lsb
                self.assertEqual(covered & span, 0, f"{field.name} overlaps")
                covered |= span
            self.assertEqual(covered, (1 << (isa.DESC_BITS - 2)) - 1)

    def test_exp_lut_formula(self) -> None:
        spec = isa.load_spec()
        self.assertEqual(list(isa.EXP_LUT), spec["attention"]["lut"])
        self.assertEqual(isa.EXP_LUT[0], 1 << isa.LUT_FRAC)
        self.assertEqual(len(isa.EXP_LUT), isa.LUT_DEPTH)
        self.assertTrue(all(a > b for a, b in zip(isa.EXP_LUT, isa.EXP_LUT[1:])))


class PacketCodecTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        packet = isa.Packet(opcode=isa.Op.ATTN, flags=0, desc_idx=15,
                            dep_mask=0x8003, comp_token=7, imm0=0x5A,
                            imm1=0x0123456789ABCDEF)
        raw = packet.encode()
        self.assertEqual(isa.Packet.decode(raw), packet)
        self.assertEqual(isa.Packet.from_bytes(packet.to_bytes()), packet)
        self.assertEqual(isa.Packet.from_hex(packet.to_hex()), packet)
        self.assertEqual(len(packet.to_bytes()), isa.PKT_BYTES)

    def test_accum_flag_is_bit_zero_of_byte_one(self) -> None:
        packet = isa.Packet(opcode=isa.Op.GEMM, flags=isa.FLAG_ACCUM)
        data = packet.to_bytes()
        self.assertEqual(data[1] & 1, 1)
        self.assertTrue(packet.accum)
        self.assertEqual(isa.Packet(opcode=isa.Op.GEMM, flags=0).accum, False)

    def test_reserved_bytes_are_zero(self) -> None:
        packet = isa.Packet(opcode=isa.Op.GEMM, desc_idx=1, comp_token=1)
        self.assertEqual(packet.to_bytes()[16:], bytes(isa.PKT_BYTES - 16))

    def test_flags_reserved_bits_rejected(self) -> None:
        with self.assertRaises(isa.IsaError):
            isa.Packet(opcode=isa.Op.GEMM, flags=0x02).encode()

    def test_field_widths_enforced(self) -> None:
        with self.assertRaises(isa.IsaError):
            isa.Packet(opcode=isa.Op.GEMM, desc_idx=256).encode()
        with self.assertRaises(isa.IsaError):
            isa.Packet(opcode=isa.Op.GEMM, dep_mask=1 << 16).encode()

    def test_hex_parsing_rejects_short_input(self) -> None:
        with self.assertRaises(isa.IsaError):
            isa.Packet.from_hex("00")


class DescriptorCodecTest(unittest.TestCase):
    def test_gemm_round_trip_and_layout(self) -> None:
        desc = isa.GemmDescriptor(base_a=0x0100, base_b=0x2040, base_c=0x1000,
                                  m=8, n=8, k=8, stride_a=8, stride_b=192, stride_c=768)
        raw = desc.encode()
        self.assertEqual(isa.GemmDescriptor.decode(raw), desc)
        self.assertEqual(raw & 0xFFFF, 0x0100)                  # base_a at bits 0..15
        self.assertEqual((raw >> 120) & 0x3, isa.DTYPE_INT8_INT32)
        self.assertEqual((raw >> 122) & 1, 1)                   # valid
        self.assertEqual((raw >> 123) & 1, 0)                   # kind = GEMM
        self.assertEqual((raw >> 124) & 0x3, isa.STAGE_FUSED)
        self.assertEqual(raw >> 126, 0)                         # top two bits reserved

    def test_attn_round_trip_and_layout(self) -> None:
        desc = isa.AttnDescriptor(base_q=0x2000, base_k=0x2100, base_v=0x2200,
                                  base_o=0x3000, d=16, s=8, stride_k=64, stride_v=64)
        raw = desc.encode()
        self.assertEqual(isa.AttnDescriptor.decode(raw), desc)
        self.assertEqual(int(isa.DESC_KIND.get(raw)), int(isa.DescKind.ATTN))
        self.assertEqual(isa.DESC_ATTN_RESERVED.get(raw), 0)

    def test_kind_selects_layout(self) -> None:
        gemm = isa.GemmDescriptor(0, 0, 0, 1, 8, 8, 8, 192, 32)
        attn = isa.AttnDescriptor(0, 0, 0, 0, 16, 8, 64, 64)
        self.assertIsInstance(isa.decode_descriptor(gemm.encode()), isa.GemmDescriptor)
        self.assertIsInstance(isa.decode_descriptor(attn.encode()), isa.AttnDescriptor)

    def test_limits(self) -> None:
        with self.assertRaises(isa.IsaError):
            isa.GemmDescriptor(0, 0, 0, 9, 8, 8, 8, 8, 32).encode()
        with self.assertRaises(isa.IsaError):
            isa.GemmDescriptor(0, 0, 0, 0, 8, 8, 8, 8, 32).encode()
        with self.assertRaises(isa.IsaError):
            isa.AttnDescriptor(0, 0, 0, 0, 17, 8, 64, 64).encode()
        with self.assertRaises(isa.IsaError):
            isa.AttnDescriptor(0, 0, 0, 0, 16, 17, 64, 64).encode()
        with self.assertRaises(isa.IsaError):
            # split-KV is not implemented
            isa.AttnDescriptor(0, 0, 0, 0, 16, 8, 64, 64, stage=1).encode()

    def test_alignment_is_a_compile_time_requirement(self) -> None:
        with self.assertRaises(isa.IsaError):
            isa.GemmDescriptor(0, 0, 0x1002, 1, 8, 8, 8, 8, 32).encode()
        with self.assertRaises(isa.IsaError):
            isa.AttnDescriptor(0, 0, 0, 0x2002, 16, 8, 64, 64).encode()

    def test_extents_match_the_rtl_formula(self) -> None:
        desc = isa.GemmDescriptor(0x100, 0x200, 0x300, 8, 8, 8, 32, 64, 256)
        self.assertEqual(desc.extents(), (7 * 32 + 8, 7 * 64 + 8, 7 * 256 + 32))
        attn = isa.AttnDescriptor(0, 0, 0, 0, 16, 8, 64, 64)
        self.assertEqual(attn.extents(), (16, 7 * 64 + 16, 7 * 64 + 16, 64))


class FrontEndCheckTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gemm = isa.GemmDescriptor(0x100, 0x400, 0x800, 8, 8, 8, 8, 8, 32)
        self.table = [self.gemm.encode()] + [0] * 15

    def code(self, **kwargs) -> int:
        packet = isa.Packet(**{"opcode": isa.Op.GEMM, "comp_token": 1, **kwargs})
        return int(isa.check_packet(packet, self.table))

    def test_accepts_a_valid_packet(self) -> None:
        self.assertEqual(self.code(), int(isa.Err.NONE))

    def test_check_order(self) -> None:
        self.assertEqual(self.code(opcode=9), int(isa.Err.OPCODE))
        self.assertEqual(self.code(desc_idx=16), int(isa.Err.DESC_INDEX))
        self.assertEqual(self.code(comp_token=16), int(isa.Err.TOKEN))
        self.assertEqual(self.code(desc_idx=1), int(isa.Err.DESC_INVALID))

    def test_nop_is_consumed_without_a_descriptor(self) -> None:
        self.assertEqual(self.code(opcode=isa.Op.NOP, desc_idx=99),
                         int(isa.Err.NONE))

    def test_kind_must_match_opcode(self) -> None:
        packet = isa.Packet(opcode=isa.Op.ATTN, desc_idx=0, comp_token=1)
        self.assertEqual(int(isa.check_packet(packet, self.table)), int(isa.Err.DESC_KIND))

    def test_dtype_and_stage(self) -> None:
        raw = isa.GemmDescriptor(0x100, 0x400, 0x800, 8, 8, 8, 8, 8, 32).encode()
        packet = isa.Packet(opcode=isa.Op.GEMM, desc_idx=0, comp_token=1)
        self.assertEqual(int(isa.check_packet(packet, [isa.DESC_DTYPE.put(raw, 1)])),
                         int(isa.Err.DTYPE))
        attn_raw = isa.AttnDescriptor(0x100, 0x200, 0x300, 0x800, 8, 8, 8, 8).encode()
        attn = isa.Packet(opcode=isa.Op.ATTN, desc_idx=0, comp_token=1)
        self.assertEqual(int(isa.check_packet(attn, [isa.DESC_STAGE.put(attn_raw, 2)])),
                         int(isa.Err.STAGE))

    def test_bounds(self) -> None:
        table = [isa.GemmDescriptor(0x100, 0x400, 0xFF10, 8, 8, 8, 8, 8, 32).encode()]
        packet = isa.Packet(opcode=isa.Op.GEMM, desc_idx=0, comp_token=1)
        self.assertEqual(int(isa.check_packet(packet, table)), int(isa.Err.DESC_OOB))
        table = [isa.DESC_ATTN_BASE_O.put(
            isa.AttnDescriptor(0x100, 0x200, 0x300, 0x800, 16, 8, 8, 8).encode(), 0xFFD0)]
        attn = isa.Packet(opcode=isa.Op.ATTN, desc_idx=0, comp_token=1)
        self.assertEqual(int(isa.check_packet(attn, table)), int(isa.Err.DESC_OOB))


class GapDocumentationTest(unittest.TestCase):
    def test_every_gap_is_complete(self) -> None:
        ids = set()
        for gap in isa.GAPS:
            self.assertTrue({"id", "spec", "impact", "workaround"} <= set(gap))
            self.assertNotIn(gap["id"], ids)
            ids.add(gap["id"])
        self.assertIn("fixed-attention-temperature", ids)
        self.assertIn("single-tile-gemm", ids)


if __name__ == "__main__":
    unittest.main()
