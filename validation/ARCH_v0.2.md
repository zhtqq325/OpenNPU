# OpenNPU ISA v0.2 架构与 ISA 改动清单

**状态**：设计提案（design proposal），未实现、未上板。
**依据**：`validation/PERF_REPORT.md` §7–§8 的 DSE 结果；ISA v0.1 的线格式来自 `python/opennpu/isa/contract.py` 与 `page.py`（64 B record = 8 B ctl + 56 B / 14×u32 payload，128 B page header，256 记录/page，magic `0x4E315047`）。
**口径**：本文所有 tok/s、TTFT、面积、能量均为**模型输出**，不是实测；唯一的实测锚点是 GEMM 8×8×8 1096 cyc、GEMV 144 cyc、fused ATTN D8/S8 299 cyc，以及 Qwen3-0.6B silicon receipt。

---

## 0. 一页结论

| 目标 | 配置 | 模型 tok/s | 定位 | 不适用 |
|---|---|---:|---|---|
| **PoC** | ZCU102 1 切片，140 MHz，128 GB/s SRAM/切片，M=2，b8/S2k，GQA kv8 | **9.5** | 验证 v0.2 的 M=2、GQA、KV int8、scoreboard、macro 控制面 | 性能宣称、8k、b32、fp16、产品 |
| **可用** | HBM ASIC 16 切片 @1 GHz，3 TB/s，512 GB/s SRAM/切片，M=2，b8/S8k | **1,690** | 单卡 7B 交互解码（TPOT 4.7 ms，TTFT 1.0/4.2 s） | b1 单用户（仅 351 tok/s）、训练、>8k 无分页 |
| **近基线** | HBM ASIC 64 切片 @1 GHz，3 TB/s，512 GB/s SRAM/切片，M=4，b32/S8k | **2,859** | 吞吐型 7B 服务，0.30× 面积追平 1000 TOPS 基线（1.13×） | 延迟敏感 b1（351 tok/s，63/64 切片闲置）、ZCU102、MHA fp16 b32/8k（KV 128 GiB） |

**核心判断**：v0.2 不需要改 64 B 线格式、不需要改 OP2/OP4 的既有语义。需要的是一组**可选能力**：M=1/M=2 数据通路、GQA 的 KV 视图、KV int8 元数据、batch 槽位、slice 映射、per-engine 在途计数。全部通过 CAPS2 + 新 opcode 增量实现，v0.1 镜像 bit-identical 可跑。

**算力口径未决**：`docs/architecture.md` 写 Mode 0 `512 MAC/shell-cyc` BF16、INT8 `2×`（即 1024 MAC/cyc）；`contract.py` 的机读导出写 `int8_mac_per_cycle: 512`。本文沿用 PERF_REPORT 的 1024 MAC/cyc 口径，但把 512 作为风险 R1：decode 是 DRAM 受限，tok/s 不变；TTFT 会 ×2，面积/峰值标签要改。

---

## 1. 目标配置与边界

### 1.1 参数

| 项 | PoC | 可用 | 近基线 |
|---|---|---|---|
| 工艺/平台 | ZCU102 XCZU9EG | HBM ASIC（目标） | HBM ASIC（目标） |
| 切片数 × 256 DSP | 1 @140 MHz | 16 @1 GHz | 64 @1 GHz |
| 峰值（1024 MAC/cyc 口径） | 0.287 TOPS | 32.8 TOPS | 131 TOPS |
| HBM/DDR | 13.44 GB/s，4 GiB | 3 TB/s，80 GiB | 3 TB/s，80 GiB |
| SRAM 读/切片 | 128 GB/s | 512 GB/s | 512 GB/s |
| 数据通路 | 2×128×16（M=2） | 2×128×16（M=2） | 4×64×16（M=4，v0.1 已有） |
| batch / seq | 8 / 2k | 8 / 8k | 32 / 8k |
| KV | GQA Hkv=8，int8 | GQA Hkv=8，int8 | GQA Hkv=8，int8 |
| ATTN | fused | fused | fused |
| 模型 tok/s | 9.5 | 1,690.5 | 2,858.8 |
| TPOT | 842 ms | 4.73 ms | 11.2 ms |
| TTFT S=2k / 8k | 118.5 / 474.0 s | 1.04 / 4.15 s | 0.26 / 1.04 s |
| 能量 | 41 mJ/token | 61 mJ/token | 39 mJ/token |
| 面积 proxy | 2 | 87（基线 1,162 的 7.5%） | 347（29.9%） |
| 相对基线 | 306× | 1.13× | 1.13× |

说明：
- 近基线选 **M=4** 而不是报告 Pareto 表里的 M=8：模型给出两者同为 2,858.8 tok/s，M=4 的 SRAM 读 2.1 ms 仍远小于 DRAM 11.2 ms，且 4×64 是 v0.1 **已有**模式，不需要新增 M=8 编码。M=8 列为可选（CAPS2 bit3），不作为 v0.2 必须项。
- 1.13× 差距来自带宽效率假设（HBM ASIC 0.75 vs 基线 0.85），不是 ISA 损失；若按 0.85 计，两者持平。
- PoC 的权重 6.74 GB > 4 GiB，必须流式；"9.5 tok/s" 已按流式 DRAM 计算。

### 1.2 定位与不适用

**PoC（1 切片）**
- 定位：v0.2 新能力的**正确性/控制面**验证：M=2 编码、GQA 头映射、KV int8 元数据、batch 槽位、macro span、per-engine 在途计数、scoreboard stall。
- 不适用：任何 7B 性能结论（TTFT 118–474 s）；8k 长上下文（b8 GQA int8 KV 正好 4 GiB，已无权重空间）；b32（KV 16 GiB）；fp16 KV；产品化。

**可用（16 切片）**
- 定位：单卡 7B 交互解码。b8/S8k 下 TPOT 4.7 ms（≈211 token/s/用户），TTFT 1.0 s（2k）/4.2 s（8k）；1,690 tok/s 聚合。
- 不适用：b1 单用户（DRAM 受限，只有 351 tok/s，16 切片浪费 15 个）；b32/S8k/fp16（KV 32 GiB + 权重可放进 80 GiB，但超出本配置的 SRAM/调度预算）；训练；>8k 不做 KV 分页会 TLB 打穿（见 R4）。

**近基线（64 切片）**
- 定位：吞吐型服务。b32/S8k 2,859 tok/s，面积 0.30× 基线；TTFT 0.26 s（2k）/1.04 s（8k）。
- 不适用：延迟敏感的 b1（与 16 切片同为 351 tok/s，63/64 切片闲置）；ZCU102；MHA fp16 b32/8k（KV 128 GiB > 80 GiB）；成本敏感的 edge。

---

## 2. v0.2 最小 ISA 改动

### 2.1 M=1/2/4 数据通路

v0.1 的 `morph_mode`（OP2 `flags[9:8]`）已有 `0=16×16`、`1=4×64`、`2=4×16×4K`、`3=forbidden`。v0.2 只新增两个解码，M=4 复用 `1`：

| M | PE 形状 | 编码 | 状态 | 用途 |
|---:|---|---|---|---|
| 1 | 1×256×16 | `morph_mode=3` + `m_tile_sel=00` | 新增 | b1、低 SRAM 流量、GEMV |
| 2 | 2×128×16 | `morph_mode=3` + `m_tile_sel=01` | 新增 | HBM 最小解（M=1 在 16 切片上只有 904 tok/s） |
| 4 | 4×64×16 | `morph_mode=1` | v0.1 已有 | PoC 备选、64 切片（2,859 tok/s） |
| 8 | 8×32×16 | `morph_mode=3` + `m_tile_sel=10` | 可选（bit3） | 省 SRAM；v0.2 不要求 |
| 16 | 16×16×16 | `morph_mode=0` | v0.1 已有 | prefill |

新增 OP2 标志（`flags[13:12]` 已被 `k_group` 占用，以下从 bit14 起）：

| 位 | 名称 | 语义 |
|---|---|---|
| `flags[15:14]` | `m_tile_sel` | 仅 `morph_mode=3` 有效：0=1×256，1=2×128，2=8×32，3=reserved |
| `flags[16]` | `M_ALIGN_RELAXED` | 允许 `m_rows` 不是 8 的倍数；超出 `m_rows` 的行按零填充，不写回 |
| `flags[17]` | `BATCH_SLOTS` | `m_rows` 解释为活动 token 槽位数，槽位映射由 OP35 给出 |
| `flags[24:18]` | `kv_meta_id` | 0–127，引用 OP34 写入的 KV 视图；0 表示"无" |
| `flags[25]` | `KV_INT8` | 本次 attention 的 K/V 按 int8 解释（需 CAPS2 bit3） |
| `flags[26]` | `MULTI_SLICE` | 本 macro 由 OP36 的 slice map 分片 |

约束：
- `morph_mode=3` 在 v0.1 是**禁止**编码，因此新语义不会与任何合法旧镜像冲突；v0.1 硬件遇到 3 仍按非法拒绝（向后兼容）。
- `m_rows` 仍是 OP2 `w[2][15:0]`，不扩宽（batch≤32 足够）。
- `M_ALIGN_RELAXED=1` 时，编译器必须保证 `m_rows ≥ 1`；verifier 拒绝 `m_rows=0` 或 `m_rows>32`。
- int8 的 M=1 **不能**复用 `gemv_m1_fold`（`flags[7]`）：该 fold 在 RTL 中限定 W4-g32、非 int8、4×64、k_group=32。int8 M=1 走 1×256 新通路，二者互斥。

### 2.2 描述符字段（56 B / 14×u32）

不改变 OP2 的既有字义；新增能力尽量放在 `flags` 高位，避免与现有 `w[3..11]` 的地址/维度字段冲突。新增 3 个 opcode：

**OP34 `KV_META`（Engine.COMP，64 B record）**：写入 128 项 KV 视图表，供 OP2 的 `kv_meta_id` 引用。

| 字 | 字段 | 说明 |
|---|---|---|
| `w0` | opcode=34 | |
| `w1` | flags | bit0 = int8，bit1 = V 需 VPU 反量化，bit2 = 双层 KV |
| `w2/w3` | `kv_base[39:0]` | 40-bit PA，低/高分开 |
| `w4` | `token_stride` | 每 token 的 K+V 字节数（GQA：`2×Hkv×Dh×bytes`） |
| `w5` | `head_stride` | 每 KV head 的字节数（`Dh×bytes`） |
| `w6` | `kv_heads[7:0] \| q_per_kv[15:8]` | Hkv=8、q_per_kv=4 时 `0x0408` |
| `w7` | `seq_len` | 当前上下文长度（用于 S 维循环） |
| `w8` | `k_scale` (bf16) | K 反量化 scale |
| `w9` | `v_scale` (bf16) | V 反量化 scale |
| `w10` | `k_zp[7:0] \| v_zp[15:8]` | zero point |
| `w11` | `meta_id[6:0] \| layer_id[14:8]` | 表项索引 |
| `w12` | `seg_shift` | KV 段大小 log2（默认 27 = 128 MiB，见 R4） |
| `w13` | reserved | 必须为 0 |

**OP35 `TOKEN_SLOTS`（Engine.COMP，控制）**：设置 batch 槽位表。

| 字 | 字段 | 说明 |
|---|---|---|
| `w0` | opcode=35 | |
| `w1` | flags | bit0 = 覆盖式更新，bit1 = 清零完成计数 |
| `w2` | `slot_count` | 1–32 |
| `w3` | `table_addr` | 32×32 B 槽位表（token_id、kv_base、seq_len、state、done_counter） |
| `w4` | `slot_stride` | 32 B |
| `w5` | `step_id` | 解码步序号，用于完成计数对齐 |

**OP36 `SLICE_MAP`（Engine.COMP，控制）**：

| 字 | 字段 | 说明 |
|---|---|---|
| `w0` | opcode=36 | |
| `w1` | flags | bit0 = 权重组播，bit1 = KV 分片 |
| `w2` | `slice_count` | 1–64 |
| `w3` | `slice_id` | 本切片编号 |
| `w4` | `work_base` | 本切片负责的 tile/head 起始 |
| `w5` | `work_count` | 数量 |
| `w6` | `rows_per_slice` | 仅权重组播时有效 |
| `w7..w13` | reserved | 0 |

**不改动的部分**：OP4/OP5 的 DMA 字义、OP33 的 micro-loop 计数、OP20/21 的 VPU 载荷、64 B 记录头（engine id / 读写 group / 3 个 wait 计数）全部保持。

### 2.3 GQA（KV head 映射）

- 目标：`Hq=32`、`Hkv=8`，`q_per_kv=4`，映射 `kv_head = q_head >> 2`。
- KV 物理布局：**token-major**（同一 token 的 8 个 KV head 连续），`head_stride=128 B`（int8）/`256 B`（fp16），`token_stride=2×Hkv×Dh×bytes`（int8 为 2 KiB）。这样 append 一次写 2 KiB 连续；attention 读单 head 时沿 S 以 `token_stride` 跨步。
- 字段：OP34 的 `kv_heads`、`q_per_kv`、`head_stride`、`token_stride`；OP2 只带 `kv_meta_id`，不再逐 head 重算地址。
- 编译器改动：QKV 投影后按 `q_head` 分组写 KV；attention 的 QK^T 循环把 `q_head` 映射到 `kv_head`，同一 KV head 的 4 个 Q head 复用同一 K tile（省 4× K 读，模型未计这部分收益，属保守）。
- 备选：`Hkv=4`（8:1）可再省 2× KV；需要模型侧支持，v0.2 不默认。

### 2.4 KV int8

- K：int8 存储，QK^T 用 int8×int8→int32，VPU 在 softmax 前乘 `k_scale`（bf16）并减 `k_zp`；不额外落 DRAM。
- V：int8 存储，VPU 在 AV 前反量化到 bf16（`flags bit1`）。若 VPU 载入路径能做 X0→X1 反量化，则不增加 DRAM 流量；否则 V 物化为 bf16 会多写+多读 0.8 GB/token（8k GQA），约 +26% TPOT（R5）。
- 量化粒度：per-head 静态 scale + zp（离线校准），不支持 per-token 动态，避免每 token 归约。
- 精度：仓库不做量化研究；KV int8 的困惑度影响必须在模型侧单独验证（R3）。

### 2.5 batch 8/32 调度接口

- `OP35` 写 32 项槽位表；OP2 `m_rows` = 活动槽位数，`flags[17]=1`。
- 每步解码：runtime 更新槽位（prefill 完成的序列、KV base、seq_len），发一次 OP35，再发 macro；同一 macro 内所有 tile 共享槽位表。
- 完成：每个槽位有 `done_counter`；OP2 结束时按 `step_id` 递增；runtime 轮询 `SCHED_STATUS.done_mask` 判断整步完成。
- 约束：`slot_count ≤ 32`；`m_rows ≤ slot_count`；不同槽位的 `seq_len` 可以不同（连续 batch），但 attention tile 以最大 `seq_len` 计算，短序列用 mask 跳过（mask 由 VPU softmax 的现有 mask 参数提供）。
- b32 在 4 GiB PoC 上不可行（KV 16 GiB），只允许 HBM 平台。

### 2.6 macro span ≥ 8k

- OP33 的外层/内层计数上限 65535，已能表达 8192–65536 tile/包；**不改编码，只改编译策略与 verifier 下限**。
- 规则：decode 的 macro span 默认 8192，允许 8192–65536；span<8192 时 verifier 给 `E_MACRO_SPAN_LOW` 警告（不是错误，保留小模型调试）。
- 依据：近基线在 span 4k 时 2,018 tok/s（控制受限），span 8k 恢复 2,859；TTFT 在 span 4k 时 0.78 s（控制）vs 64k 时 0.26 s（PE）。span≥8k 是 v0.2 的**硬门槛**。
- 打包上限：7B/b1 线性层 5.83 G MAC ≈ 1.42 M tile，按 8k 打包约 174 包，描述符开销可忽略。

### 2.7 per-engine issue 与每引擎在途 token

- 保持 3 个引擎（PE/COMP/DMA）与 4 个 context；issue 队列深度：PE 8、COMP 8、DMA 16（可配置）。
- 在途 token 上限：PE 4、COMP 4、DMA 8；`SCHED_STATUS` 暴露 `pe_inflight/comp_inflight/dma_inflight` 与 `stall_cycles`。
- 语义：同引擎 in-order，跨引擎由 scoreboard 的 3 个 wait 计数解耦；当 `inflight` 达上限，新 token 的 macro 在队首阻塞，但已发射的 tile 继续。
- batch 32 时分 8 波（每波 4 token）进入 PE，DMA 可提前 2 波预取；模型按满流水计，未建模波次气泡（R6）。

### 2.8 capability 位与版本兼容

新增只读 CSR（保持 `0x100` MMU、`0x104` CAPS=`0x64280100` 不变）：

| 偏移 | 名称 | 值/语义 |
|---|---|---|
| `0x108` | `CAPS2` | 见下表 |
| `0x10C` | `ISA_LEVEL` | `0x0002` |
| `0x110` | `SLICE_COUNT` | 1–64 |
| `0x114` | `KV_SEG_SHIFT` | 默认 27（128 MiB） |
| `0x118` | `SCHED_STATUS` | inflight / done_mask / stall_cycles |
| `0x11C` | `CONFORMANCE` | 编译器/验证器可写测试码 |

`CAPS2` 位：

| 位 | 名称 | 说明 |
|---:|---|---|
| 0 | `M1_256` | 1×256 int8 |
| 1 | `M2_128` | 2×128 int8 |
| 2 | `GQA_KV_MAP` | OP34 `q_per_kv` |
| 3 | `KV_INT8` | OP34 int8 + scale/zp |
| 4 | `BATCH32` | OP35 32 槽位 |
| 5 | `MULTI_SLICE` | OP36 |
| 6 | `PER_ENGINE_INFLIGHT` | SCHED_STATUS |
| 7 | `MACRO_SPAN_8K` | verifier 下限 |
| 8 | `KV_SEG_128M` | 128 MiB 段 |
| 9 | `KV_V_DEQUANT` | V 在 VPU 反量化 |
| 10 | `M8_32` | 可选 8×32 |
| 11–31 | reserved | 0 |

兼容规则：
1. **线格式不变**：magic `0x4E315047`、64 B record、128 B page header、256 记录/page 全部保留。
2. **v0.1 镜像**：page header 的 `required_caps=0`（新增字段的缺省），不读 CAPS2，不出现 OP34–36、`morph_mode=3`，因此在 v0.2 硬件上**逐位可重放**。
3. **v0.2 镜像**：page header 写 `isa_level=0x0002` 与 `required_caps` 位图；执行前检查 `required_caps & ~CAPS2 == 0` 且 `ISA_LEVEL ≥ 0x0002`，否则整页拒绝（`E_UNSUPPORTED_CAP`），**不部分执行**。
4. **旧硬件跑新镜像**：`ISA_LEVEL` 检查失败即拒绝，不会把 OP34 当未知 opcode 执行。
5. **opcode 分配**：34/35/36 在 v0.1 未使用；37–63 预留。禁止复用 20/21/32/33。

---

## 3. 微架构

### 3.1 256-DSP 切片（保持）

- 16 个 DSP48E2 tile，4×16 重配置，零周期 morph；双时钟 140/280 MHz（ZCU102）或单时钟 1 GHz（ASIC 目标）。
- 模式：16×16（prefill/Conv）、4×64（v0.1 decode）、新增 1×256 / 2×128。所有模式共享 4096 MAC/tile 的 scratchpad 地址生成。
- v0.1 单切片**保留**为控制面 PoC：同一 RTL、同一 64 B 记录、同一 scoreboard；不删除 4×64/16×16。

### 3.2 SRAM

- 每切片 2.25 MiB（W0/W1 各 512 KiB，X0/X1 各 640 KiB，16 bank），v0.1 读 256 B/cyc = 35.8 GB/s @140 MHz。
- v0.2 目标 **512 GB/s/slice @1 GHz**：512 B/cyc 读，需 32×16 B 或 16×32 B 读口；bank 数从 16 提到 32（或双泵 2×）。写口同比 1 KiB/cyc。
- 模型显示 **256 GB/s/slice 已足够** b8/S8k（1,690 tok/s）；512 是给 b32、fp16 KV、prefill 的余量。因此 512 是设计目标，256 是保底验收线。
- 容量不增加：权重仍按 512 KiB chunk 双缓冲流式；KV 不驻 SRAM，只驻 HBM。

### 3.3 HBM

- 3 TB/s、80 GiB 目标；按 1 GHz、约 4 个 HBM3 stack（每 stack 1024-bit × ~6.4 Gbps，合计 ~3.3 TB/s）或 8 个 HBM2e stack 估算，**未做 pin/封装/功耗评估**。
- 有效带宽系数取 0.75（对比 v0.1 FPGA DDR 实测 0.62）；若只有 0.5，16 切片从 1,690 掉到约 1,127（R2）。
- KV 段 128 MiB（`KV_SEG_SHIFT=27`），减少 256 项 Seg-MMU 的 TLB 压力（R4）。

### 3.4 NoC 与多切片

- 16/64 切片，2D mesh 或 ring；每切片注入 512 GB/s。
- 权重**组播**：同一层权重一次广播到所有切片，避免 64× 重复读 HBM；这是近基线能到 2,859 的前提之一。
- KV **分片**：按 KV head 或 S 区间分片，attention 的 O 投影/AV 需跨切片归约（ring all-reduce，长度 = 1 token × d）。
- OP36 只描述"本切片做哪段 work"；组播/归约由 NoC 硬件按 `slice_mask` 执行。
- v0.1 单切片无 NoC，保留为 PoC，不参与多切片假设。

---

## 4. 迁移与兼容

### 4.1 v0.1 → v0.2 映射

| v0.1 元素 | v0.2 处理 |
|---|---|
| 64 B record（8 B ctl + 56 B） | 不变 |
| 128 B page header（command addr + PE/COMP/DMA 计数） | 新增 `isa_level` / `required_caps` 两个保留字；若 header 无空闲字，则用每页首条 OP34 前导包携带（`flags[27]` 指示）；旧镜像填 0 |
| OP2 `morph_mode=1`（4×64） | 保留；近基线直接用 |
| OP2 `morph_mode=0`（16×16） | 保留；prefill |
| OP2 `flags[7]` W4 M=1 fold | 保留，仍限 W4/非 int8/4×64/k=32；int8 不用它 |
| OP4/OP5 KV append | 保留；地址可由 OP34 的 `kv_base + slot*token_stride + head*head_stride` 生成 |
| 编译器逐 head 算 KV 地址 | 改由 OP34 元数据 + `kv_meta_id`，减少描述符字 |
| batch=1 的 `m_rows` | `m_rows` = 活动槽位，`flags[16]/[17]` 置位 |
| OP33 span 4096 | 编译下限 8192；编码不变 |
| 3 engine / 4 context | 不变；新增 inflight 计数与 SCHED_STATUS |

### 4.2 新增 opcode/字段清单

| 编号 | 名称 | 引擎 | 必要性 |
|---|---|---|---|
| 34 | `KV_META` | COMP | 必须（GQA/KV int8/长上下文） |
| 35 | `TOKEN_SLOTS` | COMP | 必须（batch 8/32） |
| 36 | `SLICE_MAP` | COMP | 必须（16/64 切片） |
| OP2 `flags[15:14]` | `m_tile_sel` | PE | 必须（M=1/2） |
| OP2 `flags[16]` | `M_ALIGN_RELAXED` | PE | 必须（batch≠8 倍数） |
| OP2 `flags[17]` | `BATCH_SLOTS` | PE | 必须 |
| OP2 `flags[24:18]` | `kv_meta_id` | PE | 必须 |
| OP2 `flags[25]` | `KV_INT8` | PE | 必须 |
| OP2 `flags[26]` | `MULTI_SLICE` | PE | 可选 |
| CAPS2 `0x108` | 能力位 | CSR | 必须 |

### 4.3 conformance 测试新增项

在现有 `verifier`/`runtime` 测试之上增加：

1. **旧镜像重放**：v0.1 golden image 在 v0.2 模型上逐 bit 一致（`CORE5_DIFF=0` 口径）。
2. **M 编码矩阵**：M=1/2/4/8 × `m_rows` ∈ {1,2,4,8,32} × `M_ALIGN_RELAXED` 0/1；非法组合（`m_rows=0`、>32、`morph_mode=3` 无 CAPS2）必须拒绝。
3. **GQA 地址轨迹**：`q_head 0..31 → kv_head 0..7`，校验 `head_stride/token_stride/q_per_kv` 的每条读写地址与金模型一致；Hkv=4 的 8:1 备选单独一组。
4. **KV int8 数值**：scale/zp 往返、QK^T int32 累加、softmax 前反量化；与 bf16 参考的 max-abs 误差在阈值内（阈值待模型侧定）。
5. **batch 槽位**：32 槽位、变长 `seq_len`、mask、完成计数、`done_mask` 轮询；b32 在 4 GiB 配置必须报 `E_KV_CAPACITY`。
6. **macro span**：8k/16k/64k 的包数、描述符字节、控制周期；span<8k 必须产生 `E_MACRO_SPAN_LOW`。
7. **per-engine inflight**：PE/COMP/DMA 上限、stall 计数、跨引擎 wait 不误判完成。
8. **分页**：128 MiB 段、256 项 TLB 的边界；22.7 GiB（16 GiB KV + 6.7 GB 权重）的段数/TLB 命中率。
9. **能力协商**：`required_caps` 缺位、`ISA_LEVEL` 过低、opcode 34–36 未知时的整页拒绝与状态码。

---

## 5. 验证计划

| 阶段 | 内容 | 退出标准 |
|---|---|---|
| **V0 RTL 背靠背** | 对 1k/8k/64k tile 的 macro 连续发射，测每 tile 实际周期；覆盖 OP2 4×64 与新增 1×256/2×128 | 得到 `ctrl_scale = 实测/1096`；模型对 0.6B receipt 与 7B 预测误差 <15% |
| **V1 编译器 emitter** | 生成 OP34/35/36 与 OP2 新 flags；round-trip 解码；verifier 全绿 | 新旧镜像均通过 §4.3 的 9 组测试 |
| **V2 端到端仿真** | 7B b1/b8/b32、S2k/8k、KV int8/fp16、GQA/MHA；统计 tok/s、TTFT、PE/BW 利用率 | 与 `PERF_REPORT` §8 偏差 <20%（M=2/4、GQA、kv8 口径） |
| **V3 综合/时序** | 16 切片 cluster @1 GHz：32 bank SRAM、512 B/cyc 读、NoC、DSP 用量 | WNS ≥0；DSP/BRAM/URAM 在 XCZU9EG 或目标 ASIC 预算内；功耗估算 < 动态 110 W |
| **V4 上板** | ZCU102 PoC：1 切片、b8/S2k、GQA kv8、M=2；跑 conformance + 端到端 | **≥9 tok/s**（模型 9.5），KV/scoreboard 无死锁；HBM 无板，仅仿真 |

**未决项（必须先关）**
1. int8 峰值 512 还是 1024 MAC/cyc（R1）。
2. macro 背靠背周期（决定 ctrl_scale 与近基线 2,018 vs 2,859）。
3. `flags[15:26]` 是否真空闲（以 `record_check` 为准；若被 v9p1 占用，改由 OP34 side-band 携带 `kv_meta_id`）。
4. GQA 7B 模型来源（Llama-2-7B 是 MHA；需 Llama-3-8B / Mistral-7B 或 GQA 转换版）。
5. HBM 3 TB/s 的封装/功耗可行性；本文只做带宽假设。
6. KV 段 128 MiB 下的碎片率与 TLB 命中率。

---

## 6. 风险

| ID | 风险 | 量化影响 | 缓解 |
|---|---|---|---|
| **R1** | int8 算力口径 512 vs 1024 MAC/cyc | decode 不变（DRAM 受限）；TTFT ×2（可用 1.04→2.1 s，8k 4.15→8.3 s）；峰值标签 32.8→16.4 TOPS | 先以 RTL 实测定口径；模型加 `peak_mac` 开关 |
| **R2** | HBM 带宽效率 0.75 高估 | 效率 0.5 时 16 切片 1,690→1,127（−33%），64 切片 2,859→1,906 | 以 0.6 做保守预算；组播/连续大块访问提高效率 |
| **R3** | GQA 模型覆盖不足 | 仓库只有 MHA 7B；GQA 的 tok/s 收益（+38…+208%）未在真实模型上验证 | 引入 Llama-3-8B/Mistral-7B 配置；精度评估放到模型侧，不混入本仓库 |
| **R4** | KV 分页/MMU 容量 | b32/S8k/GQA kv8：KV 16 GiB + 权重 6.7 GB = 22.7 GiB；64 KiB 段需 371k 项、64 MiB 段需 363 项，均 > 256 项 TLB；128 MiB 段 182 项，可行；fp16 b32 需 256 MiB 或二级页表 | 默认 128 MiB 段；fp16/更大 batch 用 256 MiB 或二级页表；verifier 检查段数 |
| **R5** | V int8 反量化流量 | 物化 bf16 最坏每 token 多 0.8 GB（8k GQA），TPOT +26% | VPU 载入路径 X0→X1 反量化；否则回退 fp16 V |
| **R6** | per-packet 成本 | 近基线 span 4k 时 2,018 vs 2,859（−29%）；TTFT 0.78 vs 0.26 s | macro span ≥8k；等 V0 实测后重算；PoC/可用结论不受影响 |
| **R7** | 面积/功耗 | 16 切片动态约 103 W（61 mJ×1,690），64 切片约 111 W；面积 proxy 87/347，未含 NoC/时钟树 | V3 综合后回填；NoC 与 SRAM 端口功耗单独预算 |
| **R8** | batch 32 调度/热 | 8 波×4 token 的波次气泡未建模；长序列变长 mask 可能降效 | 先做 b8，b32 作为第二阶段；加 wave 级仿真 |
| **R9** | SRAM 512 GB/s 可行性 | 32 bank/1 GHz 的时序与面积；若只能 256 GB/s，b8 仍 1,690，b32 1,752 | 256 作为保底验收线，512 为目标 |

---

## 7. 附：与 PERF_REPORT 的对应关系

| 本文 | PERF_REPORT |
|---|---|
| §1 目标配置 | §8.2 Pareto 表、§8.3 三个最小可行配置 |
| §2.1 M 通路 | §8.4 M 扫描（M=1 在 HBM 上 904，M≥2 1,690） |
| §2.6 macro span | §8.6 per-packet 敏感性（2,018 vs 2,859；TTFT 0.78 vs 0.26） |
| §3.2 SRAM | §8.5 SRAM 档位（35.8→128 拐点，256 饱和） |
| §3.4 NoC/组播 | §8.2 近基线 64 切片（模型未计组播收益，属保守） |
| R1 | §9 A4 + `docs/architecture.md` 与 `contract.py` 的口径差异 |
| R2 | §9 A17（HBM 效率 0.75） |
| R4 | §5.3 KV 容量 + §8.2 的 80 GiB 约束 |

**变更记录**

| 版本 | 日期 | 内容 |
|---|---|---|
| v0.2-draft1 | 2026-12-31 | 从 DSE 结果落成 ISA/微架构改动清单；待 RTL 背靠背与 int8 口径确认 |
