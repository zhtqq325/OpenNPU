"""Reference executor tests: macro numerics, scoreboard, faults, RTL parity."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

from isa_v03_compiler import isa, ref_exec


# -- independent golden models, written from spec/isa_v01.json --------------
def numpy_gemm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.astype(np.int32) @ b.astype(np.int32)


def fixed_point_attn(q, k, v, lut=isa.EXP_LUT):
    """Independent transcription of spec.attention.algorithm (not our executor)."""
    s_dim, d_dim = k.shape
    scores = [int(sum(int(q[d]) * int(k[s][d]) for d in range(d_dim))) for s in range(s_dim)]
    top = max(scores)
    weights = [lut[min(isa.LUT_DEPTH - 1, (top - sc) >> isa.EXP_SHIFT)] for sc in scores]
    total = sum(weights)
    out = []
    for d in range(d_dim):
        acc = int(sum(weights[s] * int(v[s][d]) for s in range(s_dim)))
        mag = abs(acc)
        qv = (mag + total // 2) // total
        out.append(qv if acc >= 0 else -qv)
    return out, scores, weights, total


class GemmTest(unittest.TestCase):
    def _run(self, a, b, accum=False, base_c=0x800, stride_c=None):
        mem = ref_exec.Memory()
        m, k = a.shape
        n = b.shape[1]
        stride_c = stride_c or 4 * n
        mem.load_bytes(0x100, a.astype(np.int8).tobytes())
        mem.load_bytes(0x400, b.astype(np.int8).tobytes())
        if accum:
            pre = np.arange(m * n, dtype=np.int32).reshape(m, n) * 7 - 100
            for i in range(m):
                for j in range(n):
                    mem.write_u32(base_c + i * stride_c + 4 * j, int(pre[i, j]))
        desc = isa.GemmDescriptor(0x100, 0x400, base_c, m, n, k,
                                  stride_a=k, stride_b=n, stride_c=stride_c)
        writes = ref_exec.gemm_tile(mem, desc, accum)
        out = np.array([mem.read_i32(base_c + i * stride_c + 4 * j)
                        for i in range(m) for j in range(n)], dtype=np.int32)
        return out.reshape(m, n), writes, (pre if accum else None)

    def test_8x8x8_matches_numpy(self) -> None:
        rng = np.random.default_rng(1)
        a = rng.integers(-128, 128, (8, 8), dtype=np.int16).astype(np.int8)
        b = rng.integers(-128, 128, (8, 8), dtype=np.int16).astype(np.int8)
        out, writes, _ = self._run(a, b)
        self.assertTrue(np.array_equal(out, numpy_gemm(a, b)))
        self.assertEqual(len(writes), 64)

    def test_accum_adds_to_existing_c(self) -> None:
        rng = np.random.default_rng(2)
        a = rng.integers(-8, 8, (4, 4), dtype=np.int16).astype(np.int8)
        b = rng.integers(-8, 8, (4, 4), dtype=np.int16).astype(np.int8)
        out, _, pre = self._run(a, b, accum=True)
        self.assertTrue(np.array_equal(out, numpy_gemm(a, b) + pre))

    def test_gemv_shape_and_tail_tiles(self) -> None:
        rng = np.random.default_rng(3)
        a = rng.integers(-128, 128, (1, 5), dtype=np.int16).astype(np.int8)
        b = rng.integers(-128, 128, (5, 3), dtype=np.int16).astype(np.int8)
        out, _, _ = self._run(a, b)
        self.assertTrue(np.array_equal(out, numpy_gemm(a, b)))

    def test_negative_values_survive(self) -> None:
        a = np.full((1, 8), -128, dtype=np.int8)
        b = np.full((8, 8), -128, dtype=np.int8)
        out, _, _ = self._run(a, b)
        self.assertTrue(np.all(out == 8 * 16384))


class AttentionTest(unittest.TestCase):
    def _run(self, q, k, v, stride=None):
        s_dim, d_dim = k.shape
        stride = stride or d_dim
        mem = ref_exec.Memory()
        mem.load_bytes(0x100, q.astype(np.int8).tobytes())
        for s in range(s_dim):
            mem.load_bytes(0x200 + s * stride, k[s].astype(np.int8).tobytes())
            mem.load_bytes(0x400 + s * stride, v[s].astype(np.int8).tobytes())
        desc = isa.AttnDescriptor(0x100, 0x200, 0x400, 0x800, d_dim, s_dim, stride, stride)
        detail = ref_exec.attn_decode_detail(mem, desc)
        ref_exec.attn_decode(mem, desc)
        words = mem.read_words(0x800, d_dim)
        return words, detail

    def test_matches_independent_golden(self) -> None:
        rng = np.random.default_rng(4)
        q = rng.integers(-128, 128, 16, dtype=np.int16).astype(np.int8)
        k = rng.integers(-128, 128, (8, 16), dtype=np.int16).astype(np.int8)
        v = rng.integers(-128, 128, (8, 16), dtype=np.int16).astype(np.int8)
        words, detail = self._run(q, k, v, stride=24)
        golden, scores, weights, total = fixed_point_attn(q, k, v)
        self.assertEqual([w - (1 << 32) if w & 0x8000_0000 else w for w in words], golden)
        self.assertEqual(detail.scores, scores)
        self.assertEqual(detail.weights, weights)
        self.assertEqual(detail.total, total)

    def test_s1_returns_v0_exactly(self) -> None:
        rng = np.random.default_rng(5)
        q = rng.integers(-128, 128, 8, dtype=np.int16).astype(np.int8)
        k = rng.integers(-128, 128, (1, 8), dtype=np.int16).astype(np.int8)
        v = rng.integers(-128, 128, (1, 8), dtype=np.int16).astype(np.int8)
        words, detail = self._run(q, k, v)
        self.assertEqual(detail.total, isa.EXP_LUT[0])
        self.assertEqual(words, [int(x) & 0xFFFF_FFFF for x in v[0]])

    def test_weights_are_capped_at_the_last_lut_entry(self) -> None:
        q = np.full(16, 127, dtype=np.int8)
        k = np.zeros((8, 16), dtype=np.int8)
        v = np.zeros((8, 16), dtype=np.int8)
        k[0] = 127                         # score[0] = 16*127*127, others 0
        _, detail = self._run(q, k, v)
        self.assertEqual(detail.scores[0], 16 * 127 * 127)
        self.assertEqual(detail.weights[0], isa.EXP_LUT[0])
        self.assertEqual(set(detail.weights[1:]), {isa.EXP_LUT[-1]})


class ScoreboardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.desc = isa.GemmDescriptor(0x100, 0x400, 0x800, 8, 8, 8, 8, 8, 32)
        self.table = [self.desc.encode()]
        self.mem = ref_exec.Memory()
        rng = np.random.default_rng(6)
        self.mem.load_bytes(0x100, rng.integers(-128, 128, 64, dtype=np.int16).astype(np.int8).tobytes())
        self.mem.load_bytes(0x400, rng.integers(-128, 128, 64, dtype=np.int16).astype(np.int8).tobytes())

    def test_dependency_chain_executes_in_order(self) -> None:
        packets = [isa.Packet(opcode=isa.Op.GEMM, desc_idx=0, comp_token=t + 1,
                              dep_mask=0 if t == 0 else 1 << t) for t in range(8)]
        result = ref_exec.execute_segment(self.mem, self.table, packets)
        self.assertTrue(result.ok)
        self.assertEqual(result.done_mask, 0x01FE)
        self.assertEqual(result.retired, list(range(1, 9)))

    def test_unsatisfied_dependency_blocks_forever(self) -> None:
        packets = [isa.Packet(opcode=isa.Op.GEMM, desc_idx=0, dep_mask=1 << 7, comp_token=3)]
        result = ref_exec.execute_segment(self.mem, self.table, packets)
        self.assertTrue(result.blocked)
        self.assertFalse(result.idle)
        self.assertEqual(result.final_fe_state, ref_exec.FE_WAIT_DEP)
        self.assertEqual(result.writes, [])
        self.assertEqual(result.pending, 1)

    def test_shared_token_is_not_rearmed(self) -> None:
        # packet 2 waits on token 1; packet 1 retires token 1, so 2 may issue
        packets = [isa.Packet(opcode=isa.Op.GEMM, desc_idx=0, comp_token=1),
                   isa.Packet(opcode=isa.Op.GEMM, desc_idx=0, comp_token=2, dep_mask=1 << 1)]
        result = ref_exec.execute_segment(self.mem, self.table, packets)
        self.assertTrue(result.ok)

    def test_nop_publishes_no_token(self) -> None:
        packets = [isa.Packet(opcode=isa.Op.NOP, comp_token=1)]
        result = ref_exec.execute_segment(self.mem, self.table, packets)
        self.assertEqual(result.done_mask, 0)
        self.assertTrue(result.idle)

    def test_fault_retires_the_token_and_halts(self) -> None:
        table = self.table + [0] * 15
        packets = [isa.Packet(opcode=isa.Op.GEMM, desc_idx=0, comp_token=5),
                   isa.Packet(opcode=isa.Op.GEMM, desc_idx=1, comp_token=6)]
        result = ref_exec.execute_segment(self.mem, table, packets)
        self.assertTrue(result.halted)
        # token 5 retires normally, token 6 is the fault's error-retirement
        self.assertEqual(result.done_mask, (1 << 5) | (1 << 6))
        self.assertEqual(int(result.error_code), int(isa.Err.DESC_INVALID))
        self.assertEqual(result.final_fe_state, ref_exec.FE_HALT)
        self.assertTrue(result.idle)

    def test_token_error_retires_nothing(self) -> None:
        packets = [isa.Packet(opcode=isa.Op.GEMM, desc_idx=0, comp_token=16)]
        result = ref_exec.execute_segment(self.mem, self.table, packets)
        self.assertEqual(int(result.error_code), int(isa.Err.TOKEN))
        self.assertEqual(result.done_mask, 0)


class RtlVectorParityTest(unittest.TestCase):
    """Replay the RTL slice's own vectors through ref_exec (bit-exact check).

    Skipped when the RTL prototype's generated vectors are not present; set
    ISA_V01_RTL_VECTORS to point at another copy.
    """

    @staticmethod
    def _root() -> Path | None:
        env = os.environ.get("ISA_V01_RTL_VECTORS")
        candidates = [Path(env)] if env else []
        candidates += [
            Path(__file__).resolve().parents[2] / "isa_v03_rtl" / "vectors",
            Path(__file__).resolve().parents[2] / "isa_v02_rtl" / "vectors",
            Path(__file__).resolve().parents[2] / "isa_v01_rtl" / "vectors",
        ]
        for candidate in candidates:
            if (candidate / "gemm_8x8x8" / "meta.txt").is_file():
                return candidate
        return None

    def test_all_rtl_cases_reproduce(self) -> None:
        root = self._root()
        if root is None:
            self.skipTest("RTL slice vectors not available")
        for case in sorted(p for p in root.iterdir() if p.is_dir()):
            with self.subTest(case=case.name):
                self._check(case)

    def _check(self, case: Path) -> None:
        meta: dict = {"regions": [], "forbid": []}
        for line in (case / "meta.txt").read_text().splitlines():
            if not line.strip():
                continue
            key, _, value = line.partition("=")
            if key == "region":
                base, words = value.split(":")
                meta["regions"].append((int(base, 16), int(words)))
            elif key == "forbid_region":
                base, words = value.split(":")
                meta["forbid"].append((int(base, 16), int(words)))
            else:
                meta[key] = value

        mem = ref_exec.Memory()
        words = [int(x, 16) for x in (case / "mem.hex").read_text().split()]
        mem.load_bytes(0, b"".join(w.to_bytes(4, "little") for w in words))
        descs = [int(x, 16) for x in (case / "desc.hex").read_text().split()]
        packets = [isa.Packet.from_hex(x) for x in (case / "pkt.hex").read_text().split()]
        packets = packets[:int(meta["pkt_count"])]
        expect = [int(x, 16) for x in (case / "expect.hex").read_text().split()]

        result = ref_exec.execute_segment(mem, descs, packets)
        self.assertEqual(result.error, int(meta.get("expect_error", 0)))
        if result.error:
            self.assertEqual(result.error_code, int(meta.get("expect_error_code", 0)))
        self.assertEqual(result.done_mask, int(meta["expect_done_mask"], 16))
        self.assertEqual(result.idle, bool(int(meta.get("expect_idle", 1))))
        if "expect_final_fe_state" in meta:
            self.assertEqual(result.final_fe_state, int(meta["expect_final_fe_state"]))
        got: list[int] = []
        for base, count in meta["regions"]:
            got.extend(mem.read_words(base, count))
        self.assertEqual(got, expect)
        for base, count in meta["forbid"]:
            self.assertEqual(mem.read_bytes(base, 4 * count), bytes(4 * count))


class CycleModelTest(unittest.TestCase):
    """The v0.2 MAC pipeline timing, pinned to the measured anchors."""

    def gemm(self, m: int, n: int, k: int, accum: bool = False) -> int:
        desc = isa.GemmDescriptor(0, 0, 0, m, n, k, n, n, 4 * n)
        return ref_exec.estimate_gemm_cycles(desc, accum)

    def test_8x8x8_matches_the_measured_522(self) -> None:
        self.assertEqual(self.gemm(8, 8, 8), 522)
        self.assertEqual(self.gemm(8, 8, 8, accum=True), 524)

    def test_one_mac_per_cycle_plus_fill(self) -> None:
        # every tile costs m*n*k MAC cycles + k fill + 2 control
        for m, n, k in ((1, 8, 8), (8, 8, 1), (1, 8, 4), (8, 8, 7)):
            with self.subTest(shape=(m, n, k)):
                self.assertEqual(self.gemm(m, n, k), m * n * k + k + 2)
        self.assertEqual(self.gemm(1, 8, 8), 74)

    def test_accum_only_adds_the_c_readback(self) -> None:
        for shape in ((8, 8, 8), (1, 8, 8), (8, 8, 3)):
            with self.subTest(shape=shape):
                self.assertEqual(self.gemm(*shape, accum=True) - self.gemm(*shape),
                                 ref_exec.GEMM_ACCUM_READBACK)

    def test_steady_state_rate_is_near_one_mac_per_cycle(self) -> None:
        mac = 8 * 8 * 8
        self.assertGreater(mac / self.gemm(8, 8, 8), 0.98)

    def test_attention_timing_is_unchanged(self) -> None:
        # the fused decode ATTN macro did not change in v0.2
        self.assertEqual(ref_exec.estimate_attn_cycles(8, 8), 299)
        self.assertEqual(ref_exec.estimate_attn_cycles(8, 16), 571)
        self.assertEqual(ref_exec.estimate_attn_cycles(1, 8), 61)

    def test_control_packets_are_a_fixed_issue_cost(self) -> None:
        self.assertEqual(ref_exec.estimate_control_cycles(), 8)
        self.assertEqual(ref_exec.estimate_packet_cycles(isa.Packet(opcode=isa.Op.NOP), None),
                         ref_exec.estimate_control_cycles())


if __name__ == "__main__":
    unittest.main()
