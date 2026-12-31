#!/usr/bin/env python3
"""ISA v0.1 / 7B decode 的 roofline 与 cycle 模型（纯标准库，无第三方依赖）。

模型分四层：
  1. 工作量层：按 7B decoder 配置展开每 token 的 FLOPs、权重/KV/激活字节数；
  2. 机器层：FPGA 切片 / 同 ISA 换 HBM / 外部数字基线 三档机器；
  3. ISA 层：包数、描述符字节、控制周期、token 记分牌 stall；
  4. 结论层：tokens/s、TTFT、TPOT、带宽利用率、KV 容量、SRAM working set、敏感性。

数据来源约定：
  - 来自仓库的常量在下方注释标明文件路径，可逐条复核；
  - 用户提供的 RTL 小 tile 实测只作为“每次调用的固定开销锚点”，不当作吞吐外推；
  - 其它数字一律进 ASSUMPTIONS，并标注是否不确定（U）。

用法：
    python3 validation/perf_model.py
    python3 validation/perf_model.py --out-dir validation --json validation/results.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. 可溯源硬件常量
# ---------------------------------------------------------------------------
SHELL_HZ = 139_986_007                      # python/opennpu/isa/profile.py: SHELL_HZ
MATRIX_HZ = 2 * SHELL_HZ                    # python/opennpu/isa/profile.py: MATRIX_HZ
INT8_PEAK_MAC_PER_CYC = 1024                # 256 DSP x 2 MAC/DSP(INT8) x 2 matrix-cyc/shell-cyc
BF16_PEAK_MAC_PER_CYC = 512                 # docs/architecture.md: Mode0 512 MAC/shell-cyc BF16
FPGA_DDR_BYTES_PER_CYC = 96                 # docs/architecture.md: 6-port aggregate 96 B/shell-cyc
FPGA_DDR_GBPS = FPGA_DDR_BYTES_PER_CYC * SHELL_HZ / 1e9          # = 13.44 GB/s
SRAM_READ_BYTES_PER_CYC = 256               # rtl/memory/opennpu_scratchpad.sv: 16 read ports x 128 bit
SRAM_WRITE_BYTES_PER_CYC = 512              # rtl/memory/opennpu_scratchpad.sv: 32 write ports x 128 bit
SRAM_READ_GBPS = SRAM_READ_BYTES_PER_CYC * SHELL_HZ / 1e9         # = 35.84 GB/s
SRAM_WRITE_GBPS = SRAM_WRITE_BYTES_PER_CYC * SHELL_HZ / 1e9       # = 71.71 GB/s
WEIGHT_SRAM_BYTES = 2 * 8192 * 64           # 2 x 512 KiB（W0/W1）
TENSOR_SRAM_BYTES = 2 * 10240 * 64          # 2 x 640 KiB（X0/X1）
SRAM_TOTAL_BYTES = WEIGHT_SRAM_BYTES + TENSOR_SRAM_BYTES          # 2.25 MiB
PACKET_BYTES = 64                           # contract.py: 8B ctl + 56B payload
PAGE_HEADER_BYTES = 128                     # isa/task_table.py: 每页 128B header
MICROLOOP_2D_BYTES = 32                     # ir/microloop.py: OP33 两个 16B beat
TILES_PER_MACRO_MAX = 256 * 256             # OP33 outer/inner count 各 <= 256
MAC_PER_TILE = 4096                         # 16x16x16 或 4x64x16，都是 4096 MAC/tile

# 用户提供的 RTL 实测（不是仓库 receipt）。GEMV/ATTN 形状未给全，见 U1/U2。
MEASURED_ANCHORS = (
    dict(key="gemm", label="GEMM 8x8x8", macs=8 * 8 * 8, cycles=1096,
         note="用户提供 RTL 实测；512 MAC", shape_assumed=False),
    dict(key="gemv", label="GEMV 8x8", macs=1 * 8 * 8, cycles=144,
         note="用户提供 RTL 实测；形状按 M=1,N=8,K=8 解读（U1）", shape_assumed=True),
    dict(key="attn", label="fused decode ATTN D8/S8", macs=2 * 8 * 8, cycles=299,
         note="用户提供 RTL 实测；QK^T+AV=128 MAC，另含 8x8 softmax", shape_assumed=False),
)

# 仓库内真实硅上 receipt（用于校准带宽效率与做小模型回测）
RECEIPTS = (
    dict(key="qwen3_0p6b", label="Qwen3-0.6B W4（silicon_7bin_decode.json）",
         weight_bytes=247_726_080, total_cycles=4_158_644, layers=28,
         reported_tok_s=33.66, reported_gbps=8.339,
         source="benchmarks/receipts/silicon_7bin_decode.json"),
    dict(key="decode_block", label="q4_0 decode block d=256（fixture）",
         weight_bytes=331_776, dma_bytes=365_568, total_cycles=15_312, layers=1,
         reported_tok_s=None, reported_gbps=None,
         source="runtime/llama_backend/fixtures/q4_0_decode_block_t1/sim_receipt.json"),
)


# ---------------------------------------------------------------------------
# 1. 7B decoder 配置
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Decoder:
    """一层 decoder 的结构参数（不含量化算法）。"""

    name: str
    layers: int
    hidden: int
    q_heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    swiglu: bool = True          # Llama 系 3 个 FFN 矩阵
    tied_lm_head: bool = False

    @property
    def q_dim(self) -> int:
        return self.q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim


LLAMA2_7B = Decoder(
    name="7B-MHA (Llama-2-7B 结构)",
    layers=32, hidden=4096, q_heads=32, kv_heads=32, head_dim=128,
    ffn=11008, vocab=32000,
)
LLAMA2_7B_GQA = replace(LLAMA2_7B, name="7B-GQA8 (kv_heads=8)", kv_heads=8)


def parameter_breakdown(cfg: Decoder) -> dict:
    """按矩阵拆分参数量；linear = 参与 matmul 的参数（不含 embedding 表）。"""
    d, kv, f = cfg.hidden, cfg.kv_dim, cfg.ffn
    per_layer = {
        "q_proj": d * d,
        "k_proj": d * kv,
        "v_proj": d * kv,
        "o_proj": d * d,
        "ffn_gate": d * f,
        "ffn_up": d * f,
        "ffn_down": f * d,
        "norms": 2 * d,
    }
    embed = cfg.vocab * d
    lm_head = 0 if cfg.tied_lm_head else cfg.vocab * d
    layer_total = sum(per_layer.values())
    total = embed + layer_total * cfg.layers + lm_head
    return {
        "embed": embed,
        "lm_head": lm_head,
        "per_layer": per_layer,
        "per_layer_total": layer_total,
        "layers_total": layer_total * cfg.layers,
        "total": total,
        "linear": total - embed,     # 每 token 必须流过的权重
    }


def flops_per_token(cfg: Decoder, seq: int) -> dict:
    """matmul FLOPs + attention FLOPs（QK^T 与 AV 各 2*S*Hq*Dh*L）。"""
    p = parameter_breakdown(cfg)
    linear = 2 * p["linear"]
    attn = 4 * cfg.layers * cfg.q_heads * cfg.head_dim * seq
    return {"linear": linear, "attention": attn, "total": linear + attn}


def activation_bytes_per_token(cfg: Decoder, seq: int, act_bytes: int = 1) -> int:
    """解码期逐层激活与 softmax 中间量，粗略按每元素 1B 计（score/prob 除外）。"""
    d, kv, f = cfg.hidden, cfg.kv_dim, cfg.ffn
    per_layer = (
        2 * d * act_bytes              # residual 读+写
        + (d + 2 * kv) * act_bytes     # QKV 写
        + d * act_bytes                # attn out
        + 2 * f * act_bytes            # FFN 中间
        + 2 * cfg.q_dim * act_bytes    # 两次投影写回
        + seq * cfg.q_heads * 8        # score fp32 写/读 + prob bf16 写/读
    )
    return per_layer * cfg.layers + cfg.vocab * 4 + cfg.hidden * act_bytes


def byte_budget(cfg: Decoder, seq: int, batch: int, kv_bits: int) -> dict:
    """单步（batch 个 token）与单 token 的平均字节预算。"""
    p = parameter_breakdown(cfg)
    weights = p["linear"] * 1                      # int8 权重
    kv_read = 2 * cfg.layers * cfg.kv_dim * seq * batch * kv_bits / 8
    kv_write = 2 * cfg.layers * cfg.kv_dim * batch * kv_bits / 8
    other = batch * activation_bytes_per_token(cfg, seq)
    step = weights + kv_read + kv_write + other
    return {
        "weights_step": weights,
        "weights_per_token": weights / batch,
        "kv_read_step": kv_read,
        "kv_read_per_token": kv_read / batch,
        "kv_write_step": kv_write,
        "kv_write_per_token": kv_write / batch,
        "other_step": other,
        "other_per_token": other / batch,
        "step": step,
        "per_token": step / batch,
    }


def kv_cache_bytes(cfg: Decoder, seq: int, batch: int, kv_bits: int) -> float:
    """KV cache 常驻容量（不含权重）。"""
    return 2 * cfg.layers * cfg.kv_dim * seq * batch * kv_bits / 8


# ---------------------------------------------------------------------------
# 2. 机器与校准
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Machine:
    key: str
    label: str
    peak_gops: float          # int8 GFLOP/s（=2*MAC/s）
    dram_gbps: float
    dram_gib: float
    sram_gbps: float
    bw_eff: float             # 实测/假设的 DRAM 有效带宽系数
    isa_cost: bool = True     # 是否计 OpenNPU 每包控制开销（外部基线置 False）
    note: str = ""


@dataclass(frozen=True)
class Calib:
    pe_eff_decode: float = 0.85
    pe_eff_prefill: float = 0.70
    ctrl_gemm: int = 1096          # 实测 8x8x8 GEMM 周期
    ctrl_attn: int = 299           # 实测 D8/S8 ATTN 周期
    ctrl_gemv: int = 144           # 实测 GEMV 周期
    ctrl_dma: int = 64             # 假设：DMA 描述符 setup（U4）
    ctrl_vpu: int = 299            # 假设：VPU kernel launch 与 ATTN 同量级（U4）
    ctrl_overlap: float = 1.0      # 1.0 = 不重叠（保守上界）
    macro_span: int = 4096         # 每个 tile macro 包的 micro-tile 数（<=65536）
    dma_chunk_bytes: int = 512 * 1024
    vpu_ops_per_layer: int = 12    # norms/rope/softmax/silu/residual 等（U5）
    sb_depth: int = 64             # token scoreboard 项数（U6）
    sb_overlap: float = 0.90       # KV 写->读依赖可被掩盖的比例（U6）


FPGA = Machine(
    key="fpga",
    label="ZCU102 切片 140 MHz",
    peak_gops=INT8_PEAK_MAC_PER_CYC * 2 * SHELL_HZ / 1e9,     # 286.69 GFLOP/s
    dram_gbps=FPGA_DDR_GBPS,
    dram_gib=4.0,
    sram_gbps=SRAM_READ_GBPS,
    bw_eff=8.339 / FPGA_DDR_GBPS,                              # 0.6205，由 0.6B silicon receipt 反解
)
HBM_ISA = Machine(
    key="hbm_isa",
    label="同一 ISA/PE + HBM 3 TB/s",
    peak_gops=FPGA.peak_gops,
    dram_gbps=3000.0,
    dram_gib=80.0,
    sram_gbps=SRAM_READ_GBPS,
    bw_eff=8.339 / FPGA_DDR_GBPS,                              # 仍用同一实测效率，避免双重乐观
)
DC = Machine(
    key="dc",
    label="HBM 级数字基线 1000 TOPS + 3 TB/s（不含 OpenNPU 控制税）",
    peak_gops=1_000_000.0,                                     # 1000 TOPS
    dram_gbps=3000.0,
    dram_gib=80.0,
    sram_gbps=100_000.0,                                       # 100 TB/s 片上带宽（同代假设）
    bw_eff=0.85,
    isa_cost=False,
)
# 用来回答“把 PE/SRAM 一起放大后，ISA 控制开销是否会成为上限”。
SCALED_ISA = Machine(
    key="scaled_isa",
    label="同 ISA + HBM + 4x PE + 4x SRAM",
    peak_gops=FPGA.peak_gops * 4,
    dram_gbps=3000.0,
    dram_gib=80.0,
    sram_gbps=SRAM_READ_GBPS * 4,
    bw_eff=8.339 / FPGA_DDR_GBPS,
)

MACHINES = (FPGA, HBM_ISA, DC)


# ---------------------------------------------------------------------------
# 3. tile 与资源周期
# ---------------------------------------------------------------------------
def _tiles(m: int, n: int, k: int, mt: int, nt: int, kt: int = 16) -> int:
    return math.ceil(m / mt) * math.ceil(n / nt) * math.ceil(k / kt)


def tile_budget(cfg: Decoder, m: int, seq: int, prefill: bool, m_tile: int | None = None) -> dict:
    """按 PE 模式切 tile：decode 缺省 4x64x16；v0.2 可指定 m_tile=1/2/4/8/16。"""
    if prefill:
        mt, nt, kt = 16, 16, 16
    elif m_tile is None:
        mt, nt, kt = 4, 64, 16
    else:
        mt = m_tile
        kt = 16
        if MAC_PER_TILE % (mt * kt):
            raise ValueError(f'm_tile={mt} does not tile 4096 MACs')
        nt = MAC_PER_TILE // (mt * kt)
    d, kv, f, dh, hq = cfg.hidden, cfg.kv_dim, cfg.ffn, cfg.head_dim, cfg.q_heads
    per_layer = {
        "qkv": _tiles(m, d + 2 * kv, d, mt, nt, kt),
        "o_proj": _tiles(m, d, d, mt, nt, kt),
        "ffn_gate_up": _tiles(m, 2 * f, d, mt, nt, kt),
        "ffn_down": _tiles(m, d, f, mt, nt, kt),
    }
    # 每个 decoder layer 都要跑一遍四个投影；lm_head 每 token 只跑一次。
    linear = {k: v * cfg.layers for k, v in per_layer.items()}
    linear["lm_head"] = _tiles(m, cfg.vocab, d, mt, nt, kt)
    attn_layer = hq * (_tiles(m, seq, dh, mt, nt, kt) + _tiles(m, dh, seq, mt, nt, kt))
    attn = attn_layer * cfg.layers
    total = sum(linear.values()) + attn
    per_tile_read = (mt * kt + nt * kt) * 1     # int8 操作数
    per_tile_write = mt * nt * 1
    return {
        "mode": f"{mt}x{nt}x{kt}",
        "mt": mt, "nt": nt, "kt": kt,
        "linear": linear,
        "attention": attn,
        "attention_per_layer": attn_layer,
        "total": total,
        "issued_macs": total * MAC_PER_TILE,
        "sram_read_bytes": total * per_tile_read,
        "sram_write_bytes": total * per_tile_write,
    }


def _cycles_from_bytes(nbytes: float, gbps: float) -> float:
    return nbytes / (gbps * 1e9) * SHELL_HZ


def _cycles_from_macs(macs: float, machine: Machine, eff: float) -> float:
    mac_per_s = machine.peak_gops * 1e9 / 2
    return macs / (mac_per_s * eff) * SHELL_HZ


def isa_overhead(cfg: Decoder, tiles: dict, bytes_: dict, cal: Calib) -> dict:
    """从底部按包数推算控制周期与描述符字节（未做前端 overlap，保守上界）。"""
    span = max(1, min(cal.macro_span, TILES_PER_MACRO_MAX))
    lin_tiles = sum(tiles["linear"].values())
    lin_packets = math.ceil(lin_tiles / span)
    attn_packets = math.ceil(tiles["attention"] / span)
    dma_packets = math.ceil(bytes_["weights_step"] / cal.dma_chunk_bytes)
    kv_packets = math.ceil((bytes_["kv_read_step"] + bytes_["kv_write_step"]) / (cal.dma_chunk_bytes * 5 // 4))
    vpu_packets = cfg.layers * cal.vpu_ops_per_layer
    packets = lin_packets + attn_packets + dma_packets + kv_packets + vpu_packets
    control_cycles = (
        lin_packets * cal.ctrl_gemm
        + attn_packets * cal.ctrl_attn
        + dma_packets * cal.ctrl_dma
        + kv_packets * cal.ctrl_dma
        + vpu_packets * cal.ctrl_vpu
    ) / cal.ctrl_overlap
    # 每层 KV 写 -> 读的 turnaround，扣掉可被掩盖部分
    kv_write_layer = _cycles_from_bytes(2 * cfg.kv_dim * 1, FPGA.dram_gbps)
    sb_stall = cfg.layers * (cal.ctrl_attn + kv_write_layer) * (1 - cal.sb_overlap)
    pages = math.ceil(packets / 256)
    desc_bytes = packets * PACKET_BYTES + pages * PAGE_HEADER_BYTES + (lin_packets + attn_packets) * MICROLOOP_2D_BYTES
    return {
        "macro_span": span,
        "compute_packets": lin_packets + attn_packets,
        "linear_packets": lin_packets,
        "attention_packets": attn_packets,
        "dma_packets": dma_packets + kv_packets,
        "vpu_packets": vpu_packets,
        "packets": packets,
        "descriptor_bytes": desc_bytes,
        "control_cycles": control_cycles,
        "scoreboard_stall_cycles": sb_stall,
    }


def analyze(cfg: Decoder, machine: Machine, cal: Calib, batch: int, seq: int, kv_bits: int) -> dict:
    """单场景：资源竞争模型，TPOT = max(DRAM, PE, SRAM 读, ISA 控制)。"""
    prefill = False
    tiles = tile_budget(cfg, batch, seq, prefill)
    bytes_ = byte_budget(cfg, seq, batch, kv_bits)
    flops = flops_per_token(cfg, seq)
    useful_macs = (parameter_breakdown(cfg)["linear"] + 2 * seq * cfg.q_heads * cfg.head_dim * cfg.layers) * batch

    dram_cycles = _cycles_from_bytes(bytes_["step"], machine.dram_gbps * machine.bw_eff)
    pe_cycles = _cycles_from_macs(tiles["issued_macs"], machine, cal.pe_eff_decode)
    sram_cycles = _cycles_from_bytes(tiles["sram_read_bytes"], machine.sram_gbps)
    isa = isa_overhead(cfg, tiles, bytes_, cal)
    control_cycles = (isa["control_cycles"] + isa["scoreboard_stall_cycles"]) if machine.isa_cost else 0.0

    resources = {
        "dram": dram_cycles,
        "pe": pe_cycles,
        "sram_read": sram_cycles,
        "isa_control": control_cycles,
    }
    binding = max(resources, key=resources.get)
    tpot_cycles = resources[binding]
    tpot_s = tpot_cycles / SHELL_HZ
    step_flops = flops["total"] * batch
    flops_per_s = step_flops / tpot_s
    return {
        "machine": machine.key,
        "machine_label": machine.label,
        "batch": batch,
        "seq": seq,
        "kv_bits": kv_bits,
        "kv_dtype": "int8" if kv_bits == 8 else "fp16",
        "mode": tiles["mode"],
        "tiles_total": tiles["total"],
        "tiles_linear": sum(tiles["linear"].values()),
        "tiles_attention": tiles["attention"],
        "issued_macs_step": tiles["issued_macs"],
        "useful_macs_step": useful_macs,
        "mac_efficiency": useful_macs / tiles["issued_macs"],
        "flops_token": flops["total"],
        "bytes_step": bytes_["step"],
        "bytes_token": bytes_["per_token"],
        "bytes_weights_token": bytes_["weights_per_token"],
        "bytes_kv_read_token": bytes_["kv_read_per_token"],
        "bytes_kv_write_token": bytes_["kv_write_per_token"],
        "bytes_other_token": bytes_["other_per_token"],
        "ai": flops["total"] / bytes_["per_token"],
        "resource_cycles": resources,
        "binding": binding,
        "tpot_s": tpot_s,
        "tok_s": batch / tpot_s,
        "batch_throughput": batch / tpot_s,
        "bw_util": bytes_["step"] / (tpot_s * machine.dram_gbps * 1e9),
        "flops_per_s": flops_per_s,
        "kv_cache_bytes": kv_cache_bytes(cfg, seq, batch, kv_bits),
        "sram_working_set": {
            "total_bytes": SRAM_TOTAL_BYTES,
            "per_layer_weight_bytes": (parameter_breakdown(cfg)["linear"] - parameter_breakdown(cfg)["lm_head"]) / cfg.layers,
            "weight_ratio": ((parameter_breakdown(cfg)["linear"] - parameter_breakdown(cfg)["lm_head"]) / cfg.layers) / WEIGHT_SRAM_BYTES,
            "kv_per_head_token_bytes": 2 * cfg.head_dim * kv_bits / 8,
            "kv_tokens_one_x_bank": TENSOR_SRAM_BYTES / 2 / (2 * cfg.head_dim * kv_bits / 8),
            "tile_operands_bytes": (tiles["mt"] * tiles["kt"] + tiles["nt"] * tiles["kt"]) * 1,
            "tile_output_bytes": tiles["mt"] * tiles["nt"] * 1,
        },
        "isa": isa,
    }


def prefill(cfg: Decoder, machine: Machine, cal: Calib, batch: int, seq: int, kv_bits: int) -> dict:
    """TTFT：prefill S 个 token（16x16 模式），取 compute/DRAM/SRAM/控制 的资源最大者。"""
    tiles = tile_budget(cfg, seq, batch, prefill=True)
    p = parameter_breakdown(cfg)
    flops = 2 * p["linear"] * seq * batch + 4 * cfg.layers * cfg.q_heads * cfg.head_dim * seq * seq * batch
    useful_macs = (p["linear"] * seq + 2 * cfg.layers * cfg.q_heads * cfg.head_dim * seq * seq) * batch
    act = seq * batch * (6 * cfg.hidden + 2 * cfg.ffn) * 1
    kv_write = 2 * cfg.layers * cfg.kv_dim * seq * batch * kv_bits / 8
    total_bytes = p["linear"] * 1 + act + kv_write
    dram_cycles = _cycles_from_bytes(total_bytes, machine.dram_gbps * machine.bw_eff)
    pe_cycles = _cycles_from_macs(tiles["issued_macs"], machine, cal.pe_eff_prefill)
    sram_cycles = _cycles_from_bytes(tiles["sram_read_bytes"], machine.sram_gbps)
    isa = isa_overhead(cfg, tiles, {"weights_step": p["linear"], "kv_read_step": kv_write,
                                    "kv_write_step": 0}, cal)
    control_cycles = isa["control_cycles"] if machine.isa_cost else 0.0
    resources = {"dram": dram_cycles, "pe": pe_cycles, "sram_read": sram_cycles,
                 "isa_control": control_cycles}
    binding = max(resources, key=resources.get)
    ttft_s = resources[binding] / SHELL_HZ
    return {
        "machine": machine.key,
        "batch": batch,
        "seq": seq,
        "flops": flops,
        "useful_macs": useful_macs,
        "issued_macs": tiles["issued_macs"],
        "mac_efficiency": useful_macs / tiles["issued_macs"],
        "bytes": total_bytes,
        "resource_cycles": resources,
        "binding": binding,
        "ttft_s": ttft_s,
        "prefill_tok_s": batch * seq / ttft_s,
    }


def kv_capacity(cfg: Decoder, machine: Machine, seq: int, batch: int) -> dict:
    """两档 KV 精度下的容量核算与板载可容纳的最大 seq。"""
    weights = parameter_breakdown(cfg)["total"]
    out = {"weights_bytes": weights, "dram_gib": machine.dram_gib}
    for kv_bits, key in ((8, "int8"), (16, "fp16")):
        kv = kv_cache_bytes(cfg, seq, batch, kv_bits)
        free = machine.dram_gib * 2 ** 30 - weights
        out[key] = {
            "kv_bytes": kv,
            "total_bytes": weights + kv,
            "fits": weights + kv <= machine.dram_gib * 2 ** 30,
            "max_seq_after_weights": max(0.0, free / (2 * cfg.layers * cfg.kv_dim * batch * kv_bits / 8)),
        }
    return out


# ---------------------------------------------------------------------------
# 4. 敏感性
# ---------------------------------------------------------------------------
def sensitivity(cfg: Decoder, cal: Calib, base_machine: Machine = FPGA) -> list:
    base = analyze(cfg, base_machine, cal, 1, 2048, 8)
    base_hbm = analyze(cfg, HBM_ISA, cal, 1, 2048, 8)
    base_dc = analyze(cfg, DC, cal, 1, 2048, 8)
    rows = []

    def add(label, note, hw=None, mach=None, mach_hbm=None, mach_dc=None, c=cal, b=1, s=2048, kv=8):
        def apply(m):
            return replace(m, **{k: getattr(m, k) * v for k, v in hw.items()}) if hw else m
        r = analyze(cfg, apply(mach or base_machine), c, b, s, kv)
        r_h = analyze(cfg, apply(mach_hbm or HBM_ISA), c, b, s, kv)
        r_d = analyze(cfg, apply(mach_dc or DC), c, b, s, kv)
        rows.append({
            "label": label,
            "note": note,
            "fpga_tok_s": r["tok_s"],
            "fpga_delta": r["tok_s"] / base["tok_s"] - 1,
            "hbm_tok_s": r_h["tok_s"],
            "hbm_delta": r_h["tok_s"] / base_hbm["tok_s"] - 1,
            "dc_tok_s": r_d["tok_s"],
            "dc_delta": r_d["tok_s"] / base_dc["tok_s"] - 1,
            "binding_fpga": r["binding"],
            "binding_dc": r_d["binding"],
        })

    add("基准 b1/S2k/kv8/span4k", "base")
    add("DRAM 带宽 ×2", "26.9 GB/s（假设）", hw={"dram_gbps": 2})
    add("DRAM 带宽 ×4", "53.8 GB/s（假设）", hw={"dram_gbps": 4})
    add("PE 数量 ×2", "512 DSP，超出 XCZU9EG 342 DSP 预算", hw={"peak_gops": 2})
    add("PE 数量 ×4", "1024 DSP，不可实现", hw={"peak_gops": 4})
    add("SRAM 读带宽 ×4", "143 GB/s（假设）", hw={"sram_gbps": 4})
    add("SRAM 读带宽 ×0.5", "17.9 GB/s，看它是否接近临界", hw={"sram_gbps": 0.5})
    add("batch 8", "同 seq，权重按 batch 摊薄", b=8)
    add("seq 8k", "KV 读放大 4x", s=8192)
    add("seq 32k", "KV 读放大 16x", s=32768)
    add("KV fp16", "KV 字节翻倍", kv=16)
    add("macro span 256", "每个包仅 256 tile", c=replace(cal, macro_span=256))
    add("macro span 65536", "OP33 上限", c=replace(cal, macro_span=TILES_PER_MACRO_MAX))
    add("控制 4× 重叠", "前端 4 深 issue（U4）", c=replace(cal, ctrl_overlap=4.0))
    add("PE×4 + SRAM×4", "只放大算力与片上带宽", hw={"peak_gops": 4, "sram_gbps": 4})
    add("PE×4+SRAM×4+span64k+8×重叠", "ISA 控制也一起优化",
        hw={"peak_gops": 4, "sram_gbps": 4},
        c=replace(cal, macro_span=TILES_PER_MACRO_MAX, ctrl_overlap=8.0))
    return rows


# ---------------------------------------------------------------------------
# 4b. v0.2 设计空间：M 数据通路 / SRAM 档 / PE 规模 / ATTN 模式
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MachineV2:
    key: str
    label: str
    clock_hz: float
    dram_gbps: float
    dram_gib: float
    bw_eff: float
    isa_cost: bool = True


FPGA_V2 = MachineV2("fpga", "ZCU102 切片 140 MHz", SHELL_HZ, FPGA_DDR_GBPS, 4.0,
                    8.339 / FPGA_DDR_GBPS)
HBM_ASIC = MachineV2("hbm_asic", "HBM ASIC 1 GHz", 1e9, 3000.0, 80.0, 0.75)
# 1000 TOPS 级基线：用同一 256-DSP 切片换算，1.4 GHz 下约 349 个切片
BASELINE_V2 = MachineV2("baseline", "1000 TOPS + 3 TB/s 基线", 1.4e9, 3000.0, 80.0, 0.85, isa_cost=False)
BASELINE_REPLICAS = 349
MACHINE_V2 = {m.key: m for m in (FPGA_V2, HBM_ASIC, BASELINE_V2)}

E_DRAM_PJ_PER_BIT = 5.0     # 粗估；HBM/DDR 混合量级，±2x（U）
E_SRAM_PJ_PER_BIT = 0.5     # 片上 SRAM 读/写
E_MAC_PJ = 0.1              # int8 MAC，含累加器


def area_index(replicas: int, sram_per_replica_gbps: float) -> float:
    """面积 proxy：1 个 256-DSP 切片 = 1，SRAM 端口按 0.5x 权重折算，归一化到基准切片。"""
    per_slice = 1.0 + 0.5 * (sram_per_replica_gbps / SRAM_READ_GBPS)
    return replicas * per_slice / 1.5


def isa_overhead_v2(cfg: Decoder, tiles: dict, bytes_: dict, cal: Calib, *,
                    m_tile: int, attn: str, span: int, clock_hz: float,
                    kv_dram_gbps: float) -> dict:
    span = max(1, min(span, TILES_PER_MACRO_MAX))
    lin_tiles = sum(tiles["linear"].values())
    lin_packets = math.ceil(lin_tiles / span)
    attn_mult = 3 if attn == "split" else 1          # QK^T / softmax / AV 三次 launch
    attn_packets = math.ceil(tiles["attention"] / span) * attn_mult
    dma_packets = math.ceil(bytes_["weights_step"] / cal.dma_chunk_bytes)
    kv_packets = math.ceil((bytes_["kv_read_step"] + bytes_["kv_write_step"]) / (cal.dma_chunk_bytes * 5 // 4))
    vpu_packets = cfg.layers * cal.vpu_ops_per_layer
    packets = lin_packets + attn_packets + dma_packets + kv_packets + vpu_packets
    ctrl_macro = cal.ctrl_gemv if m_tile == 1 else cal.ctrl_gemm
    control_cycles = (
        lin_packets * ctrl_macro
        + attn_packets * cal.ctrl_attn
        + (dma_packets + kv_packets) * cal.ctrl_dma
        + vpu_packets * cal.ctrl_vpu
    ) / cal.ctrl_overlap
    kv_write_layer = 2 * cfg.kv_dim / (kv_dram_gbps * 1e9) * clock_hz
    sb_stall = cfg.layers * (cal.ctrl_attn + kv_write_layer) * (1 - cal.sb_overlap)
    pages = math.ceil(packets / 256)
    desc_bytes = packets * PACKET_BYTES + pages * PAGE_HEADER_BYTES + (lin_packets + attn_packets) * MICROLOOP_2D_BYTES
    return {
        "macro_span": span,
        "compute_packets": lin_packets + attn_packets,
        "linear_packets": lin_packets,
        "attention_packets": attn_packets,
        "dma_packets": dma_packets + kv_packets,
        "vpu_packets": vpu_packets,
        "packets": packets,
        "descriptor_bytes": desc_bytes,
        "control_cycles": control_cycles,
        "scoreboard_stall_cycles": sb_stall,
    }


def evaluate_v2(cfg: Decoder, machine: MachineV2, cal: Calib, *,
                batch: int, seq: int, kv_bits: int, kv_heads: int, m_tile: int,
                sram_gbps: float, replicas: int = 1, attn: str = "fused",
                span: int = TILES_PER_MACRO_MAX, ctrl_scale: float = 1.0) -> dict:
    """v0.2 单配置评估；sram_gbps 是整芯片总读带宽，replicas 是 256-DSP 切片数。"""
    cfg = cfg if cfg.kv_heads == kv_heads else replace(cfg, kv_heads=kv_heads)
    tiles = tile_budget(cfg, batch, seq, False, m_tile=m_tile)
    bytes_ = byte_budget(cfg, seq, batch, kv_bits)
    split_extra = 0 if attn == "fused" else batch * cfg.layers * cfg.q_heads * seq * (4 + 2)
    sram_read = tiles["sram_read_bytes"] + split_extra
    sram_write = tiles["sram_write_bytes"] + split_extra
    peak_macs = replicas * INT8_PEAK_MAC_PER_CYC
    compute_cycles = tiles["issued_macs"] / (peak_macs * cal.pe_eff_decode)
    dram_cycles = bytes_["step"] / (machine.dram_gbps * 1e9 * machine.bw_eff) * machine.clock_hz
    sram_cycles = sram_read / (sram_gbps * 1e9) * machine.clock_hz
    isa = isa_overhead_v2(cfg, tiles, bytes_, cal, m_tile=m_tile, attn=attn, span=span,
                          clock_hz=machine.clock_hz, kv_dram_gbps=machine.dram_gbps)
    control_cycles = (isa["control_cycles"] + isa["scoreboard_stall_cycles"]) * ctrl_scale \
        if machine.isa_cost else 0.0
    resources = {"dram": dram_cycles, "pe": compute_cycles, "sram_read": sram_cycles,
                 "isa_control": control_cycles}
    binding = max(resources, key=resources.get)
    tpot_s = resources[binding] / machine.clock_hz
    p = parameter_breakdown(cfg)
    useful_macs = (p["linear"] + 2 * seq * cfg.q_heads * cfg.head_dim * cfg.layers) * batch
    energy_pj = (bytes_["step"] * 8 * E_DRAM_PJ_PER_BIT
                 + (sram_read + sram_write) * 8 * E_SRAM_PJ_PER_BIT
                 + tiles["issued_macs"] * E_MAC_PJ)
    kvb = kv_cache_bytes(cfg, seq, batch, kv_bits)
    weights = p["total"]
    return {
        "machine": machine.key,
        "replicas": replicas,
        "batch": batch,
        "seq": seq,
        "kv_bits": kv_bits,
        "kv_dtype": "int8" if kv_bits == 8 else "fp16",
        "kv_heads": kv_heads,
        "attn": attn,
        "m_tile": m_tile,
        "pe_shape": tiles["mode"],
        "sram_gbps": sram_gbps,
        "sram_per_replica": sram_gbps / replicas,
        "span": span,
        "ctrl_scale": ctrl_scale,
        "tiles_total": tiles["total"],
        "issued_macs_step": tiles["issued_macs"],
        "useful_macs_step": useful_macs,
        "mac_efficiency": useful_macs / tiles["issued_macs"],
        "bytes_step": bytes_["step"],
        "bytes_token": bytes_["per_token"],
        "ai": (2 * (p["linear"] + 2 * seq * cfg.q_heads * cfg.head_dim * cfg.layers)) / bytes_["per_token"],
        "resource_cycles": resources,
        "binding": binding,
        "tpot_s": tpot_s,
        "tok_s": batch / tpot_s,
        "pe_util": tiles["issued_macs"] / (peak_macs * machine.clock_hz * tpot_s),
        "pe_util_useful": useful_macs / (peak_macs * machine.clock_hz * tpot_s),
        "bw_util": bytes_["step"] / (tpot_s * machine.dram_gbps * 1e9),
        "energy_token_j": energy_pj / batch / 1e12,
        "energy_token_mj": energy_pj / batch / 1e9,
        "area_index": area_index(replicas, sram_gbps / replicas),
        "kv_bytes": kvb,
        "fits_kv": kvb <= machine.dram_gib * 2 ** 30,
        "weights_resident": weights <= machine.dram_gib * 2 ** 30,
        "isa": isa,
    }


def prefill_v2(cfg: Decoder, machine: MachineV2, cal: Calib, *, batch: int, seq: int,
               kv_bits: int, kv_heads: int, replicas: int, sram_gbps: float,
               span: int = TILES_PER_MACRO_MAX) -> dict:
    cfg = cfg if cfg.kv_heads == kv_heads else replace(cfg, kv_heads=kv_heads)
    tiles = tile_budget(cfg, seq, batch, True)
    p = parameter_breakdown(cfg)
    flops = 2 * p["linear"] * seq * batch + 4 * cfg.layers * cfg.q_heads * cfg.head_dim * seq * seq * batch
    act = seq * batch * (6 * cfg.hidden + 2 * cfg.ffn)
    kv_write = 2 * cfg.layers * cfg.kv_dim * seq * batch * kv_bits / 8
    total_bytes = p["linear"] + act + kv_write
    dram_cycles = total_bytes / (machine.dram_gbps * 1e9 * machine.bw_eff) * machine.clock_hz
    pe_cycles = tiles["issued_macs"] / (replicas * INT8_PEAK_MAC_PER_CYC * cal.pe_eff_prefill)
    sram_cycles = tiles["sram_read_bytes"] / (sram_gbps * 1e9) * machine.clock_hz
    isa = isa_overhead_v2(cfg, tiles, {"weights_step": p["linear"], "kv_read_step": kv_write,
                                       "kv_write_step": 0}, cal, m_tile=16, attn="fused",
                          span=span, clock_hz=machine.clock_hz, kv_dram_gbps=machine.dram_gbps)
    control = isa["control_cycles"] if machine.isa_cost else 0.0
    resources = {"dram": dram_cycles, "pe": pe_cycles, "sram_read": sram_cycles, "isa_control": control}
    binding = max(resources, key=resources.get)
    ttft = resources[binding] / machine.clock_hz
    return {"ttft_s": ttft, "binding": binding, "flops": flops,
            "resource_cycles": resources, "mac_efficiency": (p["linear"] + 2 * cfg.layers
                                                            * cfg.q_heads * cfg.head_dim * seq) * seq * batch
            / tiles["issued_macs"]}


def sweep_v2(cfg: Decoder, cal: Calib) -> list:
    rows = []
    base_cache = {}

    def baseline_tok(b, seq, kv, kvh):
        key = (b, seq, kv, kvh)
        if key not in base_cache:
            base_cache[key] = evaluate_v2(
                cfg, BASELINE_V2, cal, batch=b, seq=seq, kv_bits=kv, kv_heads=kvh,
                m_tile=8, sram_gbps=100_000.0 * BASELINE_REPLICAS,
                replicas=BASELINE_REPLICAS, attn="fused", span=TILES_PER_MACRO_MAX)
        return base_cache[key]["tok_s"]

    rep_map = ((FPGA_V2, (1,)), (HBM_ASIC, (1, 16, 64, 144)))
    for machine, reps in rep_map:
        for rep in reps:
            for m in (1, 2, 4, 8):
                for sram_slice in (SRAM_READ_GBPS, 128.0, 256.0, 512.0):
                    for b in (1, 8, 32):
                        for kvh in (32, 8):
                            for kv in (8, 16):
                                for seq in (2048, 8192):
                                    for attn in ("fused", "split"):
                                        r = evaluate_v2(
                                            cfg, machine, cal, batch=b, seq=seq, kv_bits=kv,
                                            kv_heads=kvh, m_tile=m, sram_gbps=sram_slice * rep,
                                            replicas=rep, attn=attn, span=TILES_PER_MACRO_MAX)
                                        base_tok = baseline_tok(b, seq, kv, kvh)
                                        r["baseline_tok_s"] = base_tok
                                        r["gap"] = base_tok / r["tok_s"]
                                        rows.append(r)
    return rows


def pareto3(rows: list) -> list:
    """三目标（tok/s 最大、energy/token 最小、area 最小）的非支配集。"""
    out = []
    for r in rows:
        dominated = False
        for q in rows:
            if q is r:
                continue
            if (q["tok_s"] >= r["tok_s"] and q["energy_token_j"] <= r["energy_token_j"]
                    and q["area_index"] <= r["area_index"]):
                if (q["tok_s"] > r["tok_s"] or q["energy_token_j"] < r["energy_token_j"]
                        or q["area_index"] < r["area_index"]):
                    dominated = True
                    break
        if not dominated:
            out.append(r)
    return sorted(out, key=lambda x: -x["tok_s"])


def pareto_pool(rows: list) -> list:
    """GQA + fused 已支配 MHA/split；每个 (机器,batch,seq,kv) 组内求非支配，保留全部场景。"""
    pool = [r for r in rows if r["fits_kv"] and r["attn"] == "fused" and r["kv_heads"] == 8]
    groups = {}
    for r in pool:
        key = (r["machine"], r["batch"], r["seq"], r["kv_bits"])
        groups.setdefault(key, []).append(r)
    front = []
    for g in groups.values():
        front.extend(pareto3(g))
    return sorted(front, key=lambda x: -x["tok_s"])


def pick(rows: list, **criteria) -> dict:
    cand = [r for r in rows if all(r.get(k) == v for k, v in criteria.items()) and r["fits_kv"]]
    if not cand:
        raise ValueError(f'no config for {criteria}')
    return max(cand, key=lambda r: r["tok_s"])


# ---------------------------------------------------------------------------
# 5. 纯 Python SVG 图
# ---------------------------------------------------------------------------
def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        ]

    def raw(self, s: str) -> None:
        self.parts.append(s)

    def line(self, x1, y1, x2, y2, stroke="#333", width=1.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.raw(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"{d}/>')

    def rect(self, x, y, w, h, fill, stroke="none", width=1.0, rx=0):
        self.raw(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" rx="{rx}"/>')

    def text(self, x, y, s, size=12, anchor="start", fill="#111", weight="normal", angle=None):
        tr = f' transform="rotate({angle:.1f} {x:.1f} {y:.1f})"' if angle is not None else ""
        self.raw(f'<text x="{x:.1f}" y="{y:.1f}" font-family="DejaVu Sans, Helvetica, Arial, sans-serif" '
                 f'font-size="{size}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}"{tr}>{_esc(s)}</text>')

    def polyline(self, pts, stroke, width=2.0, dash=None, fill="none"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.raw(f'<polyline points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"{d}/>')

    def circle(self, cx, cy, r, fill="#2563eb", stroke="#fff", width=1.5):
        self.raw(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

    def square(self, cx, cy, r, fill="none", stroke="#f59e0b", width=2.0):
        self.raw(f'<rect x="{cx-r:.1f}" y="{cy-r:.1f}" width="{2*r:.1f}" height="{2*r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

    def save(self, path: Path):
        self.parts.append("</svg>")
        path.write_text("\n".join(self.parts), encoding="utf-8")


def _log(v, lo, hi, p0, p1):
    t = (math.log10(max(v, lo)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return p0 + max(0.0, min(1.0, t)) * (p1 - p0)


def chart_roofline(path: Path, scenarios: list) -> None:
    w, h = 940, 600
    left, right, top, bottom = 92, 26, 84, 70
    x0, x1 = left, w - right
    y0, y1 = h - bottom, top
    xlo, xhi = 0.1, 2000.0
    ylo, yhi = 1.0, 1e6
    xs = lambda v: _log(v, xlo, xhi, x0, x1)
    ys = lambda v: _log(v, ylo, yhi, y0, y1)
    s = Svg(w, h)
    s.text(left, 30, "7B decode roofline：算术强度 vs 可达 FLOP/s（log-log）", 17, weight="bold")
    s.text(left, 50, "实测点来自本模型（FPGA 有效带宽 8.34 GB/s）；HBM 档只替换 DRAM，外部基线不计 ISA 控制税", 11, fill="#555")

    for dec in range(-1, 4):
        v = 10.0 ** dec
        if xlo <= v <= xhi:
            s.line(xs(v), y0, xs(v), y1, "#e5e7eb", 1)
            s.text(xs(v), y0 + 18, f"{v:g}", 11, anchor="middle", fill="#666")
    for dec in range(0, 7):
        v = 10.0 ** dec
        s.line(x0, ys(v), x1, ys(v), "#e5e7eb", 1)
        lab = {1e6: "1M", 1e5: "100k", 1e4: "10k", 1e3: "1k"}.get(v, f"{v:g}")
        s.text(x0 - 8, ys(v) + 4, lab, 11, anchor="end", fill="#666")
    s.line(x0, y0, x1, y0, "#111", 1.2)
    s.line(x0, y0, x0, y1, "#111", 1.2)
    s.text((x0 + x1) / 2, h - 26, "算术强度 AI (FLOP/byte)", 13, anchor="middle")
    s.text(20, (y0 + y1) / 2, "可达性能 (GFLOP/s)", 13, anchor="middle", angle=-90)

    roofs = [
        (FPGA.dram_gbps, FPGA.peak_gops, "#2563eb", "FPGA DDR 13.44 GB/s + 286.7 GOPS", None),
        (SRAM_READ_GBPS, FPGA.peak_gops, "#16a34a", "片上 SRAM 读 35.8 GB/s（工作集远小于 7B）", "6 5"),
        (HBM_ISA.dram_gbps, HBM_ISA.peak_gops, "#f59e0b", "HBM 3 TB/s + 同一 286.7 GOPS", None),
        (DC.dram_gbps, DC.peak_gops, "#dc2626", "外部基线 1000 TOPS + 3 TB/s（假设）", "2 4"),
    ]
    for bw, peak, color, label, dash in roofs:
        xr = peak / bw
        pts = [(xs(xlo), ys(bw * xlo)), (xs(min(xr, xhi)), ys(min(peak, bw * xhi)))]
        if xr < xhi:
            pts.append((xs(xhi), ys(peak)))
        s.polyline(pts, color, 2.2, dash)

    # 图例放在左上空白区，避免压住 DC 斜线
    lx, ly = 104, 100
    s.rect(lx - 10, ly - 14, 364, 100, "#ffffff", "#d1d5db", 0.8, 4)
    for i, (_, _, color, label, dash) in enumerate(roofs):
        yy = ly + 4 + i * 19
        s.line(lx, yy, lx + 26, yy, color, 3.0, dash)
        s.text(lx + 33, yy + 4, label, 10.5, fill="#222")
    s.text(lx + 33, ly + 84, "圆形=FPGA   方形=同 ISA+HBM   实心=外部基线", 10, fill="#444")

    shapes = {"fpga": ("#2563eb", "o"), "hbm_isa": ("#f59e0b", "s"), "dc": ("#dc2626", "*")}
    for r in scenarios:
        color, shape = shapes[r["machine"]]
        px, py = xs(r["ai"]), ys(r["flops_per_s"] / 1e9)
        if shape == "o":
            s.circle(px, py, 5.2, color)
        elif shape == "s":
            s.square(px, py, 5.2, "none", color)
        else:
            s.circle(px, py, 4.2, color, "#fff", 1.0)
    # 只给 FPGA 的 4 个点做文字标注，避免遮挡
    for r in scenarios:
        if r["machine"] != "fpga":
            continue
        px, py = xs(r["ai"]), ys(r["flops_per_s"] / 1e9)
        s.text(px + 8, py - 7, f"b{r['batch']}/S{r['seq']//1024}k", 10, fill="#1e40af")
    s.save(path)


def chart_resources(path: Path, rows: list) -> None:
    """四个场景的 DRAM / PE / SRAM读 / 控制 周期对比（log 横轴，单位 ms）。"""
    w, h = 940, 470
    left, right, top, bottom = 210, 34, 76, 62
    x0, x1 = left, w - right
    y0, y1 = h - bottom, top
    tlo, thi = 0.1, 10000.0
    xs = lambda v: _log(v, tlo, thi, x0, x1)
    s = Svg(w, h)
    s.text(20, 30, "单 token 时间分解：哪个资源在卡住 7B decode（FPGA 13.44 GB/s）", 16, weight="bold")
    s.text(20, 50, "横轴 log，单位 ms；柱长按各自资源独立计算，取最大者为 TPOT", 11, fill="#555")
    for dec in range(-1, 5):
        v = 10.0 ** dec
        s.line(xs(v), y1, xs(v), y0, "#e5e7eb", 1)
        s.text(xs(v), y0 + 18, f"{v:g}", 10.5, anchor="middle", fill="#666")
    s.text((x0 + x1) / 2, h - 24, "时间 (ms, log)", 12, anchor="middle")

    colors = {"dram": "#2563eb", "pe": "#dc2626", "sram_read": "#16a34a", "isa_control": "#9333ea"}
    labels = {"dram": "DRAM", "pe": "PE 计算", "sram_read": "SRAM 读", "isa_control": "ISA 控制"}
    bar_h, gap = 11, 5
    group_h = 4 * (bar_h + gap) + 16
    for gi, r in enumerate(rows):
        gy = y1 + 22 + gi * group_h
        s.text(left - 14, gy + 3 * (bar_h + gap) + 8, f"b{r['batch']} / S{r['seq']//1024}k / {r['kv_dtype']}", 11, anchor="end", fill="#222")
        for bi, key in enumerate(("dram", "pe", "sram_read", "isa_control")):
            ms = r["resource_cycles"][key] / SHELL_HZ * 1e3
            yy = gy + bi * (bar_h + gap)
            s.rect(x0, yy, max(1.0, xs(ms) - x0), bar_h, colors[key], rx=2)
            tx = min(xs(ms) + 6, x1 - 4)
            s.text(tx, yy + bar_h - 3, f"{ms:.1f}", 9.5, fill="#333")
    ly = 68
    for i, key in enumerate(("dram", "pe", "sram_read", "isa_control")):
        lx = x0 + i * 150
        s.rect(lx, ly - 10, 12, 10, colors[key], rx=2)
        s.text(lx + 17, ly - 2, labels[key], 11)
    s.save(path)


def chart_sensitivity(path: Path, rows: list) -> None:
    w, h = 960, 560
    left, right, top, bottom = 250, 156, 84, 54
    x0, x1 = left, w - right
    y0, y1 = h - bottom, top
    xs = lambda v: x0 + (v + 0.6) / (4.4 + 0.6) * (x1 - x0)
    s = Svg(w, h)
    s.text(20, 30, "敏感性：相对各自基准（b1 / S2k / KV int8）的 tokens/s 变化", 16, weight="bold")
    s.text(20, 50, "蓝=FPGA 切片；橙=同 ISA 只换 HBM 3 TB/s；红=外部基线 1000 TOPS+3 TB/s。x 轴相对变化", 11, fill="#555")
    s.line(xs(0), y1, xs(0), y0, "#111", 1.1)
    for v in (-0.5, 0, 0.5, 1, 2, 3, 4):
        s.line(xs(v), y0, xs(v), y1, "#e5e7eb", 1)
        s.text(xs(v), y0 + 18, f"{v*100:+.0f}%", 10.5, anchor="middle", fill="#666")
    n = len(rows)
    row_h = min(28, (y0 - y1 - 24) / n)
    for i, r in enumerate(rows):
        yy = y1 + 10 + i * row_h
        s.text(left - 14, yy + 13, r["label"], 11, anchor="end", fill="#222")
        fv = max(-0.6, min(4.4, r["fpga_delta"]))
        hv = max(-0.6, min(4.4, r["hbm_delta"]))
        dv = max(-0.6, min(4.4, r["dc_delta"]))
        s.rect(min(xs(0), xs(fv)), yy, abs(xs(fv) - xs(0)), 6, "#2563eb", rx=1)
        s.rect(min(xs(0), xs(hv)), yy + 7, abs(xs(hv) - xs(0)), 6, "#f59e0b", rx=1)
        s.rect(min(xs(0), xs(dv)), yy + 14, abs(xs(dv) - xs(0)), 6, "#dc2626", rx=1)
        vals = (fv, hv, dv)
        if max(vals) > 0.01:
            tx, anchor = max(xs(v) for v in vals) + 6, "start"
        else:
            # 全为负或全为 0：把数值放到 0 轴右侧，避免压住左侧行标签
            tx, anchor = xs(0) + 8, "start"
        s.text(tx, yy + 13, f"{r['fpga_delta']*100:+.0f}/{r['hbm_delta']*100:+.0f}/{r['dc_delta']*100:+.0f}%",
               9, anchor=anchor, fill="#333")
    s.text(x1, y0 + 36, "蓝 / 橙 / 红", 10.5, anchor="end", fill="#555")
    s.save(path)


def chart_kv(path: Path, cfg_mha: Decoder, cfg_gqa: Decoder) -> None:
    w, h = 900, 520
    left, right, top, bottom = 88, 205, 80, 62
    x0, x1 = left, w - right
    y0, y1 = h - bottom, top
    seqs = [512 * 2 ** i for i in range(7)]     # 512 .. 32768
    xlo, xhi = 512, 32768
    ylo, yhi = 0.01, 256.0                     # GiB
    xs = lambda v: _log(v, xlo, xhi, x0, x1)
    ys = lambda v: _log(v, ylo, yhi, y0, y1)
    s = Svg(w, h)
    s.text(20, 30, "KV 常驻容量（GiB，log）vs 上下文长度；batch=1 与 8", 16, weight="bold")
    s.text(20, 50, "MHA 32 KV heads 与 GQA 8 KV heads；b1 画 int8/fp16 两档，b8 只画 int8；虚线为板卡内存上限", 11, fill="#555")
    for v in seqs:
        s.line(xs(v), y0, xs(v), y1, "#e5e7eb", 1)
        s.text(xs(v), y0 + 18, f"{v//1024}k" if v >= 1024 else "512", 10.5, anchor="middle", fill="#666")
    for dec in range(-2, 3):
        v = 10.0 ** dec
        s.line(x0, ys(v), x1, ys(v), "#e5e7eb", 1)
        s.text(x0 - 8, ys(v) + 4, f"{v:g}", 10.5, anchor="end", fill="#666")
    s.line(x0, y0, x1, y0, "#111", 1.2)
    s.line(x0, y0, x0, y1, "#111", 1.2)
    s.text((x0 + x1) / 2, h - 24, "上下文长度 seq", 12, anchor="middle")
    s.text(22, (y0 + y1) / 2, "KV 容量 (GiB, log)", 12, anchor="middle", angle=-90)

    for gib, label, color in ((4.0, "ZCU102 4 GiB", "#dc2626"), (80.0, "HBM 80 GiB", "#2563eb")):
        s.line(x0, ys(gib), x1, ys(gib), color, 1.4, "6 4")
        s.text(x0 + 8, ys(gib) - 6, label, 10, fill=color)

    series = [
        (cfg_mha, 8, 1, "#111", None, "MHA kv8 b1"),
        (cfg_mha, 16, 1, "#111", "5 4", "MHA fp16 b1"),
        (cfg_gqa, 8, 1, "#16a34a", None, "GQA8 kv8 b1"),
        (cfg_gqa, 16, 1, "#16a34a", "5 4", "GQA8 fp16 b1"),
        (cfg_mha, 8, 8, "#9333ea", None, "MHA kv8 b8"),
        (cfg_gqa, 8, 8, "#f59e0b", None, "GQA8 kv8 b8"),
    ]
    legend = []
    for cfg, bits, batch, color, dash, label in series:
        pts = [(xs(sq), ys(max(ylo, min(yhi, kv_cache_bytes(cfg, sq, batch, bits) / 2 ** 30)))) for sq in seqs]
        s.polyline(pts, color, 2.0, dash)
        legend.append((color, dash, label))
    ly = top + 8
    for color, dash, label in legend:
        s.line(x1 + 16, ly, x1 + 42, ly, color, 2.4, dash)
        s.text(x1 + 48, ly + 4, label, 10, fill="#222")
        ly += 19
    s.text(x1 + 16, ly + 10, "权重 6.74 GB 未计", 10, fill="#dc2626")
    s.text(x1 + 16, ly + 26, "且已 > 4 GiB", 10, fill="#dc2626")
    s.save(path)


def chart_v2_pareto(path: Path, front: list, selected: list, baseline_tok_s: float) -> None:
    w, h = 960, 620
    left, right, top, bottom = 92, 182, 84, 66
    x0, x1 = left, w - right
    y0, y1 = h - bottom, top
    xlo, xhi = 0.5, 2000.0
    ylo, yhi = 1.0, 6000.0
    xs = lambda v: _log(v, xlo, xhi, x0, x1)
    ys = lambda v: _log(v, ylo, yhi, y0, y1)
    s = Svg(w, h)
    s.text(20, 30, "v0.2 Pareto：tok/s vs 面积 proxy（GQA / fused / KV 可放下）", 16, weight="bold")
    s.text(20, 50, "蓝=ZCU102 切片，橙=HBM ASIC；点大小=batch 1/8/32；虚线=HBM 上包络", 11, fill="#555")
    for dec in range(0, 4):
        v = 10.0 ** dec
        s.line(xs(v), y0, xs(v), y1, "#e5e7eb", 1)
        s.text(xs(v), y0 + 18, f"{v:g}", 10.5, anchor="middle", fill="#666")
    for dec in range(0, 4):
        v = 10.0 ** dec
        s.line(x0, ys(v), x1, ys(v), "#e5e7eb", 1)
        s.text(x0 - 8, ys(v) + 4, f"{v:g}", 10.5, anchor="end", fill="#666")
    s.line(x0, y0, x1, y0, "#111", 1.2)
    s.line(x0, y0, x0, y1, "#111", 1.2)
    s.text((x0 + x1) / 2, h - 26, "面积 proxy（归一化到 1 个 256-DSP 切片）", 12, anchor="middle")
    s.text(20, (y0 + y1) / 2, "tokens/s (log)", 12, anchor="middle", angle=-90)

    # HBM 上包络（按面积排序，只保留 tok/s 创新高的点）
    env, best = [], 0.0
    for r in sorted([q for q in front if q["machine"] == "hbm_asic"], key=lambda q: q["area_index"]):
        if r["tok_s"] > best:
            best = r["tok_s"]
            env.append((xs(r["area_index"]), ys(r["tok_s"])))
    if len(env) > 1:
        s.polyline(env, "#f59e0b", 1.4, "2 4")

    for r in front:
        color = "#2563eb" if r["machine"] == "fpga" else "#f59e0b"
        rad = 3.6 + (0 if r["batch"] == 1 else 1.2 if r["batch"] == 8 else 2.4)
        s.circle(xs(r["area_index"]), ys(r["tok_s"]), rad, color, "#ffffff", 1.0)

    for r, label in selected:
        px, py = xs(r["area_index"]), ys(r["tok_s"])
        s.circle(px, py, 6.5, "none", "#111", 2.0)
        s.text(px + 9, py - 8, label, 10.5, fill="#111", weight="bold")

    ba = area_index(BASELINE_REPLICAS, 100_000.0 / BASELINE_REPLICAS)
    bx, by = xs(ba), ys(baseline_tok_s)
    s.polyline([(bx, by - 6), (bx + 6, by), (bx, by + 6), (bx - 6, by), (bx, by - 6)], "#111", 1.8)
    s.text(bx, by + 20, "1000 TOPS 基线", 9.5, anchor="middle", fill="#111")

    ly = top + 6
    s.rect(x1 + 12, ly - 14, 160, 96, "#ffffff", "#d1d5db", 0.8, 4)
    s.text(x1 + 22, ly + 2, "圆点=b1 方点=b8 大点=b32", 9.5, fill="#444")
    s.line(x1 + 22, ly + 20, x1 + 44, ly + 20, "#2563eb", 3)
    s.text(x1 + 50, ly + 24, "ZCU102", 10)
    s.line(x1 + 22, ly + 40, x1 + 44, ly + 40, "#f59e0b", 3)
    s.text(x1 + 50, ly + 44, "HBM ASIC", 10)
    s.text(x1 + 22, ly + 64, "右侧标注 = 最小可行配置", 9.5, fill="#444")
    s.save(path)


def chart_v2_sram(path: Path, series: list) -> None:
    w, h = 900, 500
    left, right, top, bottom = 92, 150, 80, 62
    x0, x1 = left, w - right
    y0, y1 = h - bottom, top
    xlo, xhi = 30.0, 700.0
    ylo, yhi = 10.0, 5000.0
    xs = lambda v: _log(v, xlo, xhi, x0, x1)
    ys = lambda v: _log(v, ylo, yhi, y0, y1)
    s = Svg(w, h)
    s.text(20, 30, "SRAM 读带宽 vs tok/s（M=8 / GQA / kv8 / S8k / 16 切片 / HBM 1 GHz）", 15, weight="bold")
    s.text(20, 50, "横轴=每 256-DSP 切片的 SRAM 读带宽；竖虚线=当前 35.8 GB/s", 11, fill="#555")
    for v in (32, 64, 128, 256, 512):
        s.line(xs(v), y0, xs(v), y1, "#e5e7eb", 1)
        s.text(xs(v), y0 + 18, f"{v:g}", 10, anchor="middle", fill="#666")
    for dec in range(1, 4):
        v = 10.0 ** dec
        s.line(x0, ys(v), x1, ys(v), "#e5e7eb", 1)
        s.text(x0 - 8, ys(v) + 4, f"{v:g}", 10.5, anchor="end", fill="#666")
    s.line(x0, y0, x1, y0, "#111", 1.2)
    s.line(x0, y0, x0, y1, "#111", 1.2)
    s.line(xs(SRAM_READ_GBPS), y0, xs(SRAM_READ_GBPS), y1, "#dc2626", 1.4, "5 4")
    s.text(xs(SRAM_READ_GBPS) + 5, y1 + 14, "v0.1 35.8", 10, fill="#dc2626")
    s.text((x0 + x1) / 2, h - 24, "SRAM 读带宽 / 切片 (GB/s, log)", 12, anchor="middle")
    s.text(20, (y0 + y1) / 2, "tokens/s (log)", 12, anchor="middle", angle=-90)
    colors = ("#2563eb", "#f59e0b", "#16a34a")
    dashes = (None, "6 4", "2 3")
    for i, (label, pts) in enumerate(series):
        s.polyline([(xs(x), ys(y)) for x, y in pts], colors[i], 2.4, dashes[i])
        for x, y in pts:
            s.circle(xs(x), ys(y), 3.6, colors[i])
        s.text(x1 + 16, y1 + 18 + i * 22, label, 11, fill=colors[i])
    s.save(path)


def chart_v2_ctrl(path: Path, series: list) -> None:
    w, h = 940, 520
    left, right, top, bottom = 92, 190, 84, 64
    x0, x1 = left, w - right
    y0, y1 = h - bottom, top
    xlo, xhi = 4096.0, 65536.0
    ylo, yhi = 5.0, 5000.0
    xs = lambda v: _log(v, xlo, xhi, x0, x1)
    ys = lambda v: _log(v, ylo, yhi, y0, y1)
    s = Svg(w, h)
    s.text(20, 30, "per-packet 成本敏感性：tok/s vs macro span（实线 ctrl=1.0，虚线 ctrl=0.1）", 15, weight="bold")
    s.text(20, 50, "RTL 背靠背吞吐回来后，用 ctrl_scale 替换实测值即可重算", 11, fill="#555")
    for v in (4096, 8192, 16384, 32768, 65536):
        s.line(xs(v), y0, xs(v), y1, "#e5e7eb", 1)
        lab = f"{v//1024}k"
        s.text(xs(v), y0 + 18, lab, 10, anchor="middle", fill="#666")
    for v in (5, 10, 50, 100, 500, 1000, 5000):
        s.line(x0, ys(v), x1, ys(v), "#e5e7eb", 1)
        s.text(x0 - 8, ys(v) + 4, f"{v:g}", 10, anchor="end", fill="#666")
    s.line(x0, y0, x1, y0, "#111", 1.2)
    s.line(x0, y0, x0, y1, "#111", 1.2)
    s.text((x0 + x1) / 2, h - 26, "macro span (tile/packet, log)", 12, anchor="middle")
    s.text(20, (y0 + y1) / 2, "tokens/s (log)", 12, anchor="middle", angle=-90)
    colors = ("#2563eb", "#f59e0b", "#16a34a")
    for i, (label, solid, dashed) in enumerate(series):
        s.polyline([(xs(x), ys(y)) for x, y in solid], colors[i], 2.4)
        s.polyline([(xs(x), ys(y)) for x, y in dashed], colors[i], 1.8, "5 3")
        for x, y in solid:
            s.circle(xs(x), ys(y), 3.4, colors[i])
        yy = y1 + 16 + i * 34
        s.line(x1 + 14, yy, x1 + 42, yy, colors[i], 2.4)
        s.line(x1 + 14, yy + 9, x1 + 42, yy + 9, colors[i], 1.8, "5 3")
        s.text(x1 + 48, yy + 7, label, 10.5, fill=colors[i])
    s.text(x1 + 14, y1 + 132, "上：1.0x  下：0.1x", 10, fill="#444")
    s.save(path)


def chart_v2_resources(path: Path, rows: list) -> None:
    w, h = 940, 420
    left, right, top, bottom = 230, 34, 80, 62
    x0, x1 = left, w - right
    y0, y1 = h - bottom, top
    tlo, thi = 0.01, 10000.0
    xs = lambda v: _log(v, tlo, thi, x0, x1)
    s = Svg(w, h)
    s.text(20, 30, "三个最小可行配置的时间分解（ms，log）", 15, weight="bold")
    s.text(20, 50, "柱长按资源独立计算，最大者为 TPOT；控制按 span=65536、ctrl=1.0x", 11, fill="#555")
    for dec in range(-2, 5):
        v = 10.0 ** dec
        s.line(xs(v), y1, xs(v), y0, "#e5e7eb", 1)
        s.text(xs(v), y0 + 18, f"{v:g}", 10, anchor="middle", fill="#666")
    s.text((x0 + x1) / 2, h - 24, "时间 (ms, log)", 12, anchor="middle")
    colors = {"dram": "#2563eb", "pe": "#dc2626", "sram_read": "#16a34a", "isa_control": "#9333ea"}
    labels = {"dram": "DRAM", "pe": "PE", "sram_read": "SRAM 读", "isa_control": "控制"}
    bar_h, gap = 10, 4
    group_h = 4 * (bar_h + gap) + 20
    for gi, (name, r) in enumerate(rows):
        gy = y1 + 16 + gi * group_h
        s.text(left - 14, gy + 34, name, 10.5, anchor="end", fill="#222")
        for bi, key in enumerate(("dram", "pe", "sram_read", "isa_control")):
            ms = r["resource_cycles"][key] / (r["_clock_hz"]) * 1e3
            yy = gy + bi * (bar_h + gap)
            s.rect(x0, yy, max(1.0, xs(ms) - x0), bar_h, colors[key], rx=2)
            s.text(min(xs(ms) + 5, x1 - 4), yy + bar_h - 2, f"{ms:.3g}", 9, fill="#333")
    ly = 66
    for i, key in enumerate(("dram", "pe", "sram_read", "isa_control")):
        lx = x0 + i * 140
        s.rect(lx, ly - 10, 11, 9, colors[key], rx=2)
        s.text(lx + 16, ly - 2, labels[key], 10.5)
    s.save(path)


# ---------------------------------------------------------------------------
# 6. 输出
# ---------------------------------------------------------------------------
ASSUMPTIONS = [
    ("A1", "7B 结构取 Llama-2-7B：L32/d4096/Hq32/Hkv32/Dh128/FFN11008/V32000，SwiGLU，非 tied lm_head。", False),
    ("A2", "权重与激活 int8；KV 分 int8 / fp16 两档。未建模量化误差，只算字节与周期。", False),
    ("A3", "decode 走 4x64x16 PE 模式（M<=8 无行 padding）；prefill 走 16x16x16。", False),
    ("A4", "PE 峰值 1024 INT8 MAC/shell-cyc（docs/architecture.md 的 512 BF16 MAC/shell-cyc x2）。", False),
    ("A5", "SRAM 读 256 B/cyc、写 512 B/cyc，来自 scratchpad 16 读口 x128 bit / 32 写口 x128 bit。", False),
    ("A6", "FPGA DRAM 13.44 GB/s；有效带宽系数 0.6205 由 Qwen3-0.6B silicon receipt 反解。", False),
    ("A7", "HBM 档 3 TB/s、80 GiB；算力与 SRAM 与 FPGA 切片相同，用来隔离“只换内存”的收益。", True),
    ("A8", "外部数字基线 1000 TOPS + 3 TB/s + 20 TB/s 片上 SRAM；纯假设，仅作量级参照。", True),
    ("A9", "控制周期用实测锚点：GEMM 1096 / ATTN 299 / GEMV 144 周期每 packet，DMA/VPU 分别假设 64/299。", True),
    ("A10", "macro span 基准 4096 tile/包（OP33 上限 65536），控制开销按不重叠累加，属保守上界。", True),
    ("A11", "token scoreboard 64 项，KV 写->读依赖 90% 可被掩盖；缺 ISA v0.1 规范原文。", True),
    ("A12", "7B 权重 6.74 GB；ZCU102 4 GiB PS DDR4 为常见板卡配置，仓库未声明容量。", True),
    ("A13", "prefill 的 attention score 视为片上 tiled、不落 DRAM；仅计权重与激活/KV 写。", True),
    ("A14", "未计主机采样、tokenizer、runtime 调度与 PCIe/网络；只覆盖 PL 侧模型。", False),
    ("A15", "TTFT 定义为一次 prefill 完 S 个 token 的时间（非 chunked prefill）。", True),
    ("A16", "GEMV 8×8 的形状按 M=1,N=8,K=8 解读（用户只给了周期）；若形状不同只影响该锚点。", True),
    ("A17", "v0.2 HBM ASIC 取 1 GHz、带宽效率 0.75；1000 TOPS 基线用 349 个 256-DSP 切片 @1.4 GHz、100 TB/s SRAM 折算。", True),
    ("A18", "能量系数 DRAM 5 pJ/bit、SRAM 0.5 pJ/bit、int8 MAC 0.1 pJ，只算动态量，不含静态/主机，±2×。", True),
    ("A19", "面积 proxy = 切片数 x (1 + 0.5 x SRAM 带宽/35.8)，归一化到 1 个切片；仅用于同量级比较。", True),
    ("A20", "PE 规模用 256-DSP 切片线性复制，峰值与面积同比；未建模 NoC/时钟树/功耗墙。", True),
    ("A21", "split ATTN 视为 QK^T/softmax/AV 三次 launch，并额外 6 B/score 的 SRAM 读写；fused 为单次。", True),
    ("A22", "per-packet 成本仍用 1096/299/144 的 RTL 小 tile 实测；RTL 背靠背吞吐回来后只改 ctrl_scale，不改模型结构。", True),
]


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def fmt_bytes(x):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(x) < 1024 or unit == "TiB":
            return f"{x:.2f} {unit}"
        x /= 1024
    return f"{x:.2f} TiB"


def main(argv=None):
    ap = argparse.ArgumentParser(description="ISA v0.1 7B decode roofline / cycle model")
    ap.add_argument("--out-dir", default="validation")
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-charts", action="store_true")
    ap.add_argument("--v1-only", action="store_true", help="只跑 v0.1 基线，跳过 v0.2 设计空间")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = LLAMA2_7B
    cal = Calib()
    p = parameter_breakdown(cfg)

    print("== 7B 配置 ==")
    print(f"{cfg.name}: L{cfg.layers} d{cfg.hidden} Hq{cfg.q_heads} Hkv{cfg.kv_heads} Dh{cfg.head_dim} F{cfg.ffn} V{cfg.vocab}")
    print(f"参数量 total={p['total']/1e9:.3f}B linear={p['linear']/1e9:.3f}B embed={p['embed']/1e9:.3f}B lm_head={p['lm_head']/1e9:.3f}B")
    print(f"per-layer={p['per_layer_total']/1e6:.2f}M  weights(int8)={p['linear']/1e9:.3f} GB")

    print("\n== 机器与机器平衡点 ==")
    rows = []
    for m in MACHINES:
        balance = m.peak_gops / (m.dram_gbps * m.bw_eff)
        rows.append([m.key, f"{m.peak_gops/1e3:.1f}", f"{m.dram_gbps:.2f}", f"{m.dram_gib:.0f}",
                     f"{m.sram_gbps:.1f}", f"{m.bw_eff:.2f}", f"{balance:.3f}"])
    print(md_table(["机器", "峰值 TOPS", "DRAM GB/s", "DRAM GiB", "SRAM 读 GB/s", "带宽效率", "平衡点 FLOP/B"], rows))

    scenarios = []
    for m in MACHINES:
        for b in (1, 8):
            for s in (2048, 8192):
                for kv in (8, 16):
                    scenarios.append(analyze(cfg, m, cal, b, s, kv))

    print("\n== 每 token 工作量 ==")
    rows = []
    for b in (1, 8):
        for s in (2048, 8192):
            for kv in (8, 16):
                r = analyze(cfg, FPGA, cal, b, s, kv)
                rows.append([
                    b, s, r["kv_dtype"],
                    f"{r['flops_token']/1e9:.2f}", f"{r['bytes_weights_token']/1e9:.3f}",
                    f"{r['bytes_kv_read_token']/1e9:.3f}", f"{r['bytes_other_token']/1e6:.2f}",
                    f"{r['bytes_token']/1e9:.3f}", f"{r['ai']:.2f}", f"{r['mac_efficiency']*100:.0f}%",
                ])
    print(md_table(["batch", "seq", "KV", "FLOPs/tok (G)", "权重 (GB)", "KV 读 (GB)", "其它 (MB)",
                    "合计 (GB)", "AI (F/B)", "MAC 利用率"], rows))

    print("\n== 资源周期与 TPOT ==")
    rows = []
    for r in scenarios:
        rc = r["resource_cycles"]
        rows.append([
            r["machine"], r["batch"], r["seq"], r["kv_dtype"],
            f"{rc['dram']/SHELL_HZ*1e3:.1f}", f"{rc['pe']/SHELL_HZ*1e3:.1f}",
            f"{rc['sram_read']/SHELL_HZ*1e3:.1f}", f"{rc['isa_control']/SHELL_HZ*1e3:.1f}",
            r["binding"], f"{r['tpot_s']*1e3:.1f}", f"{r['tok_s']:.2f}",
            f"{r['bw_util']*100:.0f}%", f"{r['flops_per_s']/1e9:.1f}",
        ])
    print(md_table(["机器", "B", "S", "KV", "DRAM ms", "PE ms", "SRAM ms", "控制 ms", "瓶颈",
                    "TPOT ms", "tok/s", "BW 利用", "GFLOP/s"], rows))

    print("\n== TTFT（prefill，B=1）==")
    rows = []
    for m in MACHINES:
        for s in (2048, 8192):
            for kv in (8, 16):
                r = prefill(cfg, m, cal, 1, s, kv)
                rows.append([m.key, s, "int8" if kv == 8 else "fp16",
                             f"{r['flops']/1e12:.1f}", r["binding"],
                             f"{r['ttft_s']:.2f}", f"{r['prefill_tok_s']:.1f}"])
    print(md_table(["机器", "S", "KV", "FLOPs (T)", "瓶颈", "TTFT s", "prefill tok/s"], rows))

    print("\n== KV 容量 ==")
    rows = []
    for m in (FPGA, DC):
        for b in (1, 8):
            for kv in (8, 16):
                c = kv_capacity(cfg, m, 8192, b)[("int8" if kv == 8 else "fp16")]
                rows.append([m.key, b, "int8" if kv == 8 else "fp16",
                             f"{c['kv_bytes']/2**30:.2f}", f"{c['total_bytes']/2**30:.2f}",
                             "是" if c["fits"] else "否", f"{c['max_seq_after_weights']:.0f}"])
    print(md_table(["机器", "batch", "KV", "KV GiB", "权重+KV GiB", "放得下", "扣权重大 max seq"], rows))

    print("\n== KV heads 的影响（FPGA, seq=8k）==")
    rows = []
    for cfg_v in (LLAMA2_7B, LLAMA2_7B_GQA):
        for b in (1, 8):
            for kv in (8, 16):
                r = analyze(cfg_v, FPGA, cal, b, 8192, kv)
                rows.append([cfg_v.name, b, r["kv_dtype"], f"{r['bytes_kv_read_token']/1e9:.3f}",
                             f"{r['kv_cache_bytes']/2**30:.2f}", f"{r['tok_s']:.2f}", r["binding"]])
    print(md_table(["配置", "batch", "KV", "KV 读/tok (GB)", "KV 容量 (GiB)", "tok/s", "瓶颈"], rows))

    print("\n== ISA 开销（FPGA, b1/S2k/kv8）==")
    base = analyze(cfg, FPGA, cal, 1, 2048, 8)
    isa = base["isa"]
    print(f"tiles/token={base['tiles_total']:,} (linear {base['tiles_linear']:,}, attn {base['tiles_attention']:,})")
    print(f"packets/token={isa['packets']:,} (compute {isa['compute_packets']:,}, dma {isa['dma_packets']:,}, vpu {isa['vpu_packets']:,})")
    print(f"descriptor={fmt_bytes(isa['descriptor_bytes'])} = 数据字节的 {isa['descriptor_bytes']/base['bytes_token']*100:.4f}%")
    print(f"control={isa['control_cycles']/SHELL_HZ*1e3:.2f} ms = TPOT 的 {isa['control_cycles']/(base['tpot_s']*SHELL_HZ)*100:.2f}%")
    print(f"scoreboard stall={isa['scoreboard_stall_cycles']:.0f} cyc/token ({isa['scoreboard_stall_cycles']/SHELL_HZ*1e6:.2f} us)")

    print("\n== SRAM working set ==")
    ws = base["sram_working_set"]
    print(f"总 SRAM={SRAM_TOTAL_BYTES/2**20:.2f} MiB; 每层权重={fmt_bytes(ws['per_layer_weight_bytes'])} ({ws['weight_ratio']:.0f}x W SRAM)")
    print(f"每 head 每 token KV={ws['kv_per_head_token_bytes']:.0f} B; 单个 X bank 可驻留 {ws['kv_tokens_one_x_bank']:.0f} token")
    print(f"4x64 tile 操作数={ws['tile_operands_bytes']} B + 输出 {ws['tile_output_bytes']} B")

    print("\n== 敏感性 ==")
    sens = sensitivity(cfg, cal)
    rows = [[r["label"], f"{r['fpga_tok_s']:.2f}", f"{r['fpga_delta']*100:+.0f}%",
             f"{r['hbm_tok_s']:.2f}", f"{r['hbm_delta']*100:+.0f}%",
             f"{r['dc_tok_s']:.2f}", f"{r['dc_delta']*100:+.0f}%", r["binding_fpga"]] for r in sens]
    print(md_table(["变化", "FPGA tok/s", "Δ", "HBM tok/s", "Δ", "基线 tok/s", "Δ", "FPGA 瓶颈"], rows))

    print("\n== 放大 PE/SRAM 后：ISA 控制是否成为上限（b1/S2k/kv8, HBM 3 TB/s）==")
    rows = []
    for span in (256, 4096, TILES_PER_MACRO_MAX):
        for ov in (1.0, 4.0, 8.0):
            c = replace(cal, macro_span=span, ctrl_overlap=ov)
            r = analyze(cfg, SCALED_ISA, c, 1, 2048, 8)
            rows.append([span, ov, f"{r['resource_cycles']['isa_control']/SHELL_HZ*1e3:.2f}",
                         f"{r['resource_cycles']['pe']/SHELL_HZ*1e3:.1f}", r["binding"], f"{r['tok_s']:.1f}"])
    print(md_table(["macro span", "控制重叠", "控制 ms", "PE ms", "瓶颈", "tok/s"], rows))

    print("\n== 校准锚点 ==")
    rows = []
    for a in MEASURED_ANCHORS:
        rows.append([a["label"], a["macs"], a["cycles"],
                     f"{a['cycles']/a['macs']:.2f}", f"{a['macs']/a['cycles']/INT8_PEAK_MAC_PER_CYC*100:.3f}%",
                     f"{max(0.0, a['cycles'] - a['macs']/INT8_PEAK_MAC_PER_CYC):.0f}"])
    print(md_table(["锚点", "有用 MAC", "实测周期", "周期/MAC", "占峰值 MAC/cyc", "隐含固定周期"], rows))
    for rc in RECEIPTS:
        if rc["key"] == "qwen3_0p6b":
            eff = rc["weight_bytes"] / (rc["total_cycles"] / SHELL_HZ) / 1e9
            print(f"{rc['label']}: {eff:.2f} GB/s, {rc['reported_tok_s']} tok/s（仓库声称 {rc['reported_gbps']} GB/s）")
        else:
            eff = rc["dma_bytes"] / (rc["total_cycles"] / SHELL_HZ) / 1e9
            print(f"{rc['label']}: 等效 {eff:.2f} GB/s（小模型固定开销占比高）")

    if not args.no_charts:
        # 只画两个端点场景，避免 S2k/S8k 在 AI 轴上几乎重合
        roof_points = [r for r in scenarios
                       if r["kv_bits"] == 8 and (r["batch"], r["seq"]) in ((1, 2048), (8, 8192))]
        chart_roofline(out / "roofline.svg", roof_points)
        chart_resources(out / "resources.svg", [r for r in scenarios if r["machine"] == "fpga" and r["kv_bits"] == 8])
        chart_sensitivity(out / "sensitivity.svg", sens)
        chart_kv(out / "kv_capacity.svg", LLAMA2_7B, LLAMA2_7B_GQA)
        print(f"\n图表已写入 {out}/roofline.svg, resources.svg, sensitivity.svg, kv_capacity.svg")

    v2_payload = {}
    if not args.v1_only:
        print("\n== v0.2 设计空间 ==")
        rows2 = sweep_v2(cfg, cal)
        feasible = [r for r in rows2 if r["fits_kv"]]
        front = pareto_pool(rows2)
        print(f"配置 {len(rows2):,}，KV 可放下 {len(feasible):,}，Pareto 点 {len(front)}")

        def rerun(r, **kw):
            params = dict(batch=r["batch"], seq=r["seq"], kv_bits=r["kv_bits"],
                          kv_heads=r["kv_heads"], m_tile=r["m_tile"], sram_gbps=r["sram_gbps"],
                          replicas=r["replicas"], attn=r["attn"], span=r["span"],
                          ctrl_scale=r["ctrl_scale"])
            params.update(kw)
            return evaluate_v2(cfg, MACHINE_V2[r["machine"]], cal, **params)

        poc = pick(rows2, machine="fpga", replicas=1, batch=8, seq=2048, kv_bits=8,
                   kv_heads=8, attn="fused", m_tile=8, sram_gbps=128.0)
        usable = pick(rows2, machine="hbm_asic", replicas=16, batch=8, seq=8192, kv_bits=8,
                      kv_heads=8, attn="fused", m_tile=8, sram_gbps=8192.0)
        near = pick(rows2, machine="hbm_asic", replicas=64, batch=32, seq=8192, kv_bits=8,
                    kv_heads=8, attn="fused", m_tile=8, sram_gbps=32768.0)
        selected = (("PoC", poc), ("可用", usable), ("近基线", near))

        print("\n== 最小可行配置 ==")
        rows = []
        for name, r in selected:
            rows.append([name, r["machine"], r["replicas"], r["pe_shape"], f"{r['sram_per_replica']:.0f}",
                         r["batch"], r["seq"], r["kv_dtype"], r["attn"],
                         f"{r['tok_s']:.1f}", f"{r['pe_util_useful']*100:.0f}%",
                         f"{r['bw_util']*100:.0f}%", f"{r['energy_token_mj']:.0f}",
                         f"{r['area_index']:.0f}", f"{r['gap']:.2f}x", r["binding"]])
        print(md_table(["配置", "机器", "切片", "PE 形状", "SRAM/切片", "B", "S", "KV", "ATTN",
                        "tok/s", "PE 利用", "BW 利用", "mJ/tok", "面积", "差基线", "瓶颈"], rows))
        print(f"PoC 权重常驻={poc['weights_resident']}（4 GiB 装不下 6.74 GB，需流式）")

        print("\n== Pareto 表：每个场景的最优配置（GQA/fused，选 tok/s 最高）==")
        rows = []
        for machine in ("fpga", "hbm_asic"):
            for b in (1, 8, 32):
                for s in (2048, 8192):
                    for kv in (8, 16):
                        cand = [r for r in feasible if r["machine"] == machine and r["batch"] == b
                                and r["seq"] == s and r["kv_bits"] == kv and r["kv_heads"] == 8
                                and r["attn"] == "fused"]
                        if not cand:
                            rows.append([machine, b, s, "int8" if kv == 8 else "fp16",
                                         "—", "不可行", "—", "—", "—", "—", "—", "—", "—", "—"])
                            continue
                        r = max(cand, key=lambda x: x["tok_s"])
                        rows.append([machine, b, s, r["kv_dtype"], r["replicas"], r["pe_shape"],
                                     f"{r['sram_per_replica']:.0f}", f"{r['tok_s']:.1f}",
                                     f"{r['pe_util_useful']*100:.0f}%", f"{r['bw_util']*100:.0f}%",
                                     f"{r['energy_token_mj']:.0f}", f"{r['area_index']:.0f}",
                                     r["binding"], f"{r['gap']:.2f}x"])
        print(md_table(["机器", "B", "S", "KV", "切片", "PE", "SRAM/切片", "tok/s",
                        "PE 利用", "BW 利用", "mJ/tok", "面积", "瓶颈", "差基线"], rows))

        print("\n== MHA vs GQA（8k/kv8/fused，各自最优）==")
        rows = []
        for b in (1, 8, 32):
            for kvh in (32, 8):
                cand = [r for r in feasible if r["machine"] == "hbm_asic" and r["batch"] == b
                        and r["seq"] == 8192 and r["kv_bits"] == 8 and r["kv_heads"] == kvh
                        and r["attn"] == "fused"]
                best = max(cand, key=lambda r: r["tok_s"])
                rows.append([b, "MHA" if kvh == 32 else "GQA8", f"{best['tok_s']:.1f}",
                             f"{best['kv_bytes']/2**30:.2f}", f"{best['energy_token_mj']:.0f}",
                             f"{best['gap']:.2f}x", best["binding"]])
        print(md_table(["B", "KV", "tok/s", "KV GiB", "mJ/tok", "差基线", "瓶颈"], rows))

        print("\n== ATTN fused vs split（同一配置）==")
        rows = []
        for name, r in selected:
            for attn in ("fused", "split"):
                a = rerun(r, attn=attn)
                rows.append([name, attn, f"{a['tok_s']:.1f}", a["binding"],
                             f"{a['resource_cycles']['isa_control']/MACHINE_V2[a['machine']].clock_hz*1e3:.1f}",
                             f"{a['resource_cycles']['sram_read']/MACHINE_V2[a['machine']].clock_hz*1e3:.1f}"])
        print(md_table(["配置", "ATTN", "tok/s", "瓶颈", "控制 ms", "SRAM 读 ms"], rows))

        print("\n== SRAM 档位扫描（HBM 16 切片, M=8, GQA, kv8, S8k）==")
        rows = []
        for sl in (SRAM_READ_GBPS, 128.0, 256.0, 512.0):
            row = [f"{sl:.0f}"]
            for b in (1, 8, 32):
                rr = evaluate_v2(cfg, HBM_ASIC, cal, batch=b, seq=8192, kv_bits=8, kv_heads=8,
                                 m_tile=8, sram_gbps=sl * 16, replicas=16, attn="fused")
                row.append(f"{rr['tok_s']:.1f}")
            rows.append(row)
        print(md_table(["SRAM/切片 GB/s", "B=1 tok/s", "B=8 tok/s", "B=32 tok/s"], rows))

        print("\n== per-packet 敏感性：span × ctrl_scale（tok/s）==")
        rows = []
        ctrl_series = []
        for name, r in selected:
            solid, dashed = [], []
            for span in (4096, 8192, 16384, 32768, TILES_PER_MACRO_MAX):
                a = rerun(r, span=span, ctrl_scale=1.0)
                b = rerun(r, span=span, ctrl_scale=0.1)
                rows.append([name, span, f"{a['tok_s']:.1f}", a["binding"],
                             f"{b['tok_s']:.1f}", b["binding"]])
                solid.append((span, a["tok_s"]))
                dashed.append((span, b["tok_s"]))
            ctrl_series.append((name, solid, dashed))
        print(md_table(["配置", "span", "tok/s @1.0x", "瓶颈", "tok/s @0.1x", "瓶颈"], rows))

        print("\n== v0.2 TTFT（prefill，B=1，GQA/span64k）==")
        rows = []
        for name, r in selected:
            for s in (2048, 8192):
                pf = prefill_v2(cfg, MACHINE_V2[r["machine"]], cal, batch=1, seq=s, kv_bits=8,
                                kv_heads=8, replicas=r["replicas"], sram_gbps=r["sram_gbps"])
                rows.append([name, s, f"{pf['flops']/1e12:.1f}", f"{pf['ttft_s']:.3f}",
                             pf["binding"]])
        print(md_table(["配置", "S", "FLOPs (T)", "TTFT s", "瓶颈"], rows))

        sram_series = []
        for b in (1, 8, 32):
            pts = []
            for sl in (SRAM_READ_GBPS, 64.0, 128.0, 256.0, 512.0):
                rr = evaluate_v2(cfg, HBM_ASIC, cal, batch=b, seq=8192, kv_bits=8, kv_heads=8,
                                 m_tile=8, sram_gbps=sl * 16, replicas=16, attn="fused")
                pts.append((sl, rr["tok_s"]))
            sram_series.append((f"batch {b}", pts))

        print("\n== M 数据通路扫描（同一配置，PE 形状随 M 变）==")
        rows = []
        for name, r in selected:
            for m in (1, 2, 4, 8):
                a = rerun(r, m_tile=m)
                rows.append([name, m, a["pe_shape"], f"{a['tok_s']:.1f}",
                             f"{a['pe_util_useful']*100:.0f}%",
                             f"{a['resource_cycles']['sram_read']/MACHINE_V2[a['machine']].clock_hz*1e3:.1f}",
                             a["binding"]])
        print(md_table(["配置", "M", "PE 形状", "tok/s", "PE 利用", "SRAM 读 ms", "瓶颈"], rows))

        print("\n== v0.2 TTFT span 敏感性（B=1，GQA，kv8）==")
        rows = []
        for name, r in selected:
            for s in (2048, 8192):
                for span in (4096, TILES_PER_MACRO_MAX):
                    pf = prefill_v2(cfg, MACHINE_V2[r["machine"]], cal, batch=1, seq=s, kv_bits=8,
                                    kv_heads=8, replicas=r["replicas"], sram_gbps=r["sram_gbps"],
                                    span=span)
                    rows.append([name, s, span, f"{pf['ttft_s']:.2f}", pf["binding"]])
        print(md_table(["配置", "S", "span", "TTFT s", "瓶颈"], rows))

        if not args.no_charts:
            chart_v2_pareto(out / "v2_pareto.svg", front,
                            [(poc, "PoC"), (usable, "可用"), (near, "近基线")],
                            near["baseline_tok_s"])
            chart_v2_sram(out / "v2_sram.svg", sram_series)
            chart_v2_ctrl(out / "v2_ctrl.svg", ctrl_series)
            chart_v2_resources(out / "v2_resources.svg",
                               [(n, dict(r, _clock_hz=MACHINE_V2[r["machine"]].clock_hz))
                                for n, r in selected])
            print(f"\nv0.2 图表已写入 {out}/v2_pareto.svg, v2_sram.svg, v2_ctrl.svg, v2_resources.svg")

        v2_payload = {
            "configs": len(rows2),
            "pareto": front,
            "selected": {n: r for n, r in selected},
            "ctrl_sensitivity": [
                {"config": n, "span": span, "tok_s_1x": a["tok_s"], "binding_1x": a["binding"],
                 "tok_s_0p1x": b["tok_s"], "binding_0p1x": b["binding"]}
                for n, r in selected for span in (4096, 8192, 16384, 32768, TILES_PER_MACRO_MAX)
                for a, b in [(rerun(r, span=span, ctrl_scale=1.0), rerun(r, span=span, ctrl_scale=0.1))]
            ],
            "sram_series": [{"label": n, "points": pts} for n, pts in sram_series],
        }

    payload = {
        "generated_by": "validation/perf_model.py",
        "config": asdict(cfg),
        "parameters": p,
        "constants": {
            "shell_hz": SHELL_HZ, "matrix_hz": MATRIX_HZ,
            "int8_peak_mac_per_cyc": INT8_PEAK_MAC_PER_CYC,
            "fpga_ddr_gbps": FPGA_DDR_GBPS, "sram_read_gbps": SRAM_READ_GBPS,
            "sram_write_gbps": SRAM_WRITE_GBPS, "sram_total_bytes": SRAM_TOTAL_BYTES,
            "packet_bytes": PACKET_BYTES, "tiles_per_macro_max": TILES_PER_MACRO_MAX,
        },
        "machines": [asdict(m) for m in MACHINES],
        "calibration": asdict(cal),
        "measured_anchors": list(MEASURED_ANCHORS),
        "receipts": list(RECEIPTS),
        "assumptions": [{"id": i, "text": t, "uncertain": u} for i, t, u in ASSUMPTIONS],
        "decode": scenarios,
        "prefill": [prefill(cfg, m, cal, 1, s, kv) for m in MACHINES for s in (2048, 8192) for kv in (8, 16)],
        "sensitivity": sens,
        "kv_capacity": {m.key: {str(b): kv_capacity(cfg, m, 8192, b) for b in (1, 8)} for m in MACHINES},
        "v2": v2_payload,
    }
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"JSON 已写入 {args.json}")


if __name__ == "__main__":
    main()
