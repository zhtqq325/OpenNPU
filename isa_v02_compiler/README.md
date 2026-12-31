# isa_v01_compiler — ISA v0.1 编译器 + Python 参考执行器（含 v0.2 GQA/KV int8）

把「微型 decoder 的单 token decode step」编译成 OpenNPU 自定义 ISA v0.1 的
**可执行包流**（64 B packet + 128 bit 描述符表），并用一个与 RTL 逐位一致的
Python 参考执行器把这段码流跑出结果、对齐 PyTorch/NumPy 的 float golden。

v0.2（`validation/ARCH_v0.2.md`）在这里以**增量模式**实现：新增 OP34 `KV_META`、
OP35 `TOKEN_SLOTS`、OP36 `SLICE_MAP`、扩展 flags 与 `required_caps` 能力协商，
支持 **GQA（2:1 / 8:1）+ int8 KV**；v0.1 的 644 包镜像与 81 段语义、以及 8 个
RTL 向量**逐位不变**（见 §6）。

契约来自 `isa_v01_rtl/spec/isa_v01.json`（本目录 `spec/isa_v01.json` 是一份
**只读副本**，逐字节一致；`isa.verify_against_spec()` 会逐项比对）。v0.2 的
新 opcode/字段来自 `ARCH_v0.2.md`，本目录不改 `rtl/`、不改 `isa_v01_rtl/`、
不推送。

---

## 1. 目录

| 文件 | 作用 |
| --- | --- |
| `isa.py` | 64 B packet 与 128 bit 描述符的编解码、字段位置表、前端口级故障校验、Q16 指数 LUT、`GAPS`/`GAPS_V02`（能力缺口清单）、v0.2 的 OP34/35/36 记录、bf16 scale、`MirrorHeader` 能力协商、spec 一致性检查 |
| `ref_exec.py` | 参考执行器：64 KiB 存储、描述符表、16 个一次性 token 记分牌、GEMM/ATTN 宏的逐位模型、v0.2 KV 视图表与 GQA 地址生成、`execute_image` 整页准入、故障码/idle/阻塞语义 |
| `compiler.py` | 内存规划（固定地址）、`1×N×K` 矩阵乘 → 8×8×8 tile 级 GEMM 包、ACCUM 链、v0.2 控制包与带 `kv_meta_id` 的 ATTN、按 8 包/16 描述符/16 token 分段、`.bin` + manifest 输出 |
| `vectors.py` | 按 `spec/vector_format.json` 生成 RTL 测试向量（`mem/desc/pkt/expect/meta/desc.txt`）并自检格式 |
| `tiny_decoder.py` | §1–§5 是 v0.1 的 1 层 decoder；文件末尾是 v0.2 的 `TinyConfig` 参数化版本（GQA 2:1 / 8:1 + int8 KV）与两套量化/golden/评估 |
| `__main__.py` | CLI：`check` / `build` / `vectors` / `v02` / `all` |
| `tests/` | 118 个单测（85 个 v0.1 侧 + 33 个 v0.2：编解码、执行器、编译器、端到端、向量格式、GQA 地址轨迹、能力协商、v0.1 重放、周期模型锚点） |
| `spec/isa_v01.json` | RTL 契约的只读副本（用于离线校验） |
| `vectors/` | 生成物：可直接喂给 `isa_v01_rtl` 的 Verilator testbench（8 个 case） |
| `build/` | 生成物：`program.bin`、`descriptors/`（每段一张表）、`manifest.json`、`report.json`、`v02/`（两个 GQA 配置） |

---

## 2. 图 → 包流映射

单 token decode step 的全部算子在 ISA 上的落点：

| 步骤 | 形状 | ISA 映射 | 包数 |
| --- | --- | --- | --- |
| LayerNorm 1 | 64 | host step（无向量指令） | 0 |
| QKV 投影 | 1×192×64 | GEMM tile：24 个 n-tile × 8 个 k-tile | 192 |
| Q/K/V 重量化 | 192 | host step（int32 逐列反量化 → int8） | 0 |
| KV append | 64+64 B | host step（无 DMA，memcpy） | 0 |
| attention ×4 head | D=16, S=pos+1 | ATTN 宏，每 head 一个包 | 4 |
| int32 O → int8 | 64 | host step（无损字节打包） | 0 |
| O 投影 + 残差 | 1×64×64 | 8 n-tile × 8 k-tile，残差折叠进 C | 64 |
| LayerNorm 2 | 64 | host step | 0 |
| FFN up | 1×128×64 | 16 × 8 | 128 |
| ReLU + 重量化 | 128 | host step | 0 |
| FFN down + 残差 | 1×64×128 | 8 × 16（K=128 → 16 个 k-tile） | 128 |
| final LayerNorm | 64 | host step | 0 |
| LM head | 1×128×64 | 16 × 8 | 128 |
| **合计** | | | **644 包 / 81 段** |

`compiled` 后的规划顺序写在 `build/manifest.json` 的 `steps` 里：交替出现
`{"kind":"isa","segment":i}` 与 `{"kind":"host","op":...}`，每一条 host step
都用参数（地址、scale、gamma/beta）完整描述，因此 manifest 本身就足以复现整个
程序，不依赖 Python 侧保存的浮点张量。

### 为什么需要「段」

原型里 `PKT_DEPTH = 8`、`DESC_DEPTH = 16`、token 16 个且一次性，testbench 又是
每周期无背压 push（队列满了直接丢），所以**一次 RTL run 最多 8 个包**。编译器
因此把 644 个包切成 81 个自包含段（≤8 包 / ≤16 描述符 / ≤16 token），段内维护
K 链的 token 依赖，跨段的 ACCUM 链靠**内存里的部分和**续接（段边界不跨 reset
传递 token）。

---

## 3. 量化与 tiling

### int8 方案（对称、零点 0）

* 权重：**逐输出通道**（权重矩阵每一行）一个 scale，`s = max|w_row| / 127`；
  存储时转置成 ISA 要求的 `B[k][j]` 布局（`stride_b = n`）。
* 激活：**逐张量**一个 scale，`s = max|x| / 127`，用 float 模型在
  prompt + decode token 上校准（`calibrate()`）。
* 值域取 `[-127, 127]`（不用 -128，保持对称）。

### attention 的 scale 由 ISA 决定，不是校准出来的

ATTN 宏的权重是 `w = EXP_LUT[min(63,(m-score)>>10)]`，`LUT[u]=2^16·e^{-u/8}`，
即 `w ≈ e^{-(m-score)/8192}`（raw 整数分数，温度固定 8192，没有 scale 字段）。
标准 scaled-dot-product softmax 要的是 `e^{-(m_f-score_f)}`，其中
`score_f = s_q·s_k·score/sqrt(D)`，两者一致的条件是

```
s_q · s_k = sqrt(D) / 8192        (D = 16 → 1/2048 → 两个 scale 都是 0.0220971)
```

编译器直接取 `s_q = s_k = s_attn = sqrt(sqrt(D)/8192)`（`policy="balanced"`），
于是硬件温度与 `1/sqrt(D)` softmax 严格对齐（实测 mismatch factor = 1.000000）。
另一条路 `policy="kv-calibrated"`（K/V 用校准 scale，Q 吸收约束）实测温度变成
0.565、logits 相对误差从 4.3% 恶化到 23.6% —— 见 REPORT §4。

### GEMM tiling

* 每包一个 `1×8×8` tile（`m=1`），`n` 方向按 8 切（192/64/128 都整除），
  `k` 方向按 8 切（64 → 8 段，128 → 16 段）。
* 同一条 k 链：第一个 tile 覆写 C（除非 C 预置了残差），其后所有 tile 置
  `flags[0] = ACCUM`，并 `dep_mask = 1<<上一包 token`。
* 尾部 tile 允许 `n<8` 或 `k<8`（宏本身支持 1..8），128→16 条 k 链的
  `ffn_down` 第二段就是跨段 ACCUM。
* 残差加法没有指令可用，编译器把它折叠成 **C 预置**：`preseed` host step 把
  `round(x / (s_in·s_w[j]))` 写进 int32 累加器，第一个 tile 用 `ACCUM` 读回。

### 地址与对齐

* A：`1×K` 行向量；B：`K×N`（权重转置后按行存）；C：`1×N` int32，
  `stride_c = 4N`。
* 所有 C/O 地址按 4 B 对齐、缓冲区按 16 B 对齐；RTL 只做 word 端口取地址
  （不检查对齐），所以编译器在 `validate()` 里强制要求，`isa.GAPS` 有记录。
* 统一存储占用 45 184 B / 65 536 B（权重 40 960 B + KV cache 1 024 B + 激活/累加器）。

---

## 4. 怎么跑

```bash
cd <repo root>                       # 本目录必须在 repo 根下，import 才生效
python3 -m isa_v02_compiler check              # spec/codec 自检 + v0.1/v0.2 程序静态校验
python3 -m isa_v02_compiler build --out isa_v02_compiler/build
python3 -m isa_v02_compiler vectors --out isa_v02_compiler/vectors
python3 -m isa_v02_compiler v02 --out isa_v02_compiler/build/v02   # 两个 GQA 配置
python3 -m isa_v02_compiler all                # 四步一次跑完（默认）
python3 -B -m unittest discover -s isa_v02_compiler/tests -t . -v   # 118 tests
```

依赖只有 `numpy`（仓库基础依赖）；不需要 torch，也不需要 Verilator —— 但
`tests/test_ref_exec.py::RtlVectorParityTest` 会在能读到
`isa_v01_rtl/vectors/` 时，把 RTL 自带的 10 个 case 全部重放一遍做逐位对齐，
读不到就 skip（可用 `ISA_V01_RTL_VECTORS=<dir>` 指定）。

### 跑 RTL

```bash
cp -r isa_v01_compiler/vectors /path/to/isa_v01_rtl-副本/vectors
cd /path/to/isa_v01_rtl-副本 && make test      # 注意：会覆盖该目录的 vectors/
```

生成物是标准 `vector_format.json` 布局：`mem.hex` 16384 行、`desc.hex` 16 行、
`pkt.hex` 8 行、`expect.hex`、`meta.txt`（`pkt_count` / `expect_done_mask` /
`expect_idle` / `max_run` / `region=`），另有 `desc.txt` 人读转储。
`vectors/index.txt` 记录 case → 段号 → 段名。

### 生成的 case（默认 8 个）

| case | 覆盖 |
| --- | --- |
| `qkv_n0_k0` | QKV 第一个 n-tile 的完整 K=64 ACCUM 链（8 包，依赖 1→8） |
| `qkv_n184_k0` | QKV 最后一个 n-tile（B 偏移非零） |
| `attn_h0` | 4 个 head 的 ATTN（D=16, S=8，四个不同 O 区域） |
| `o_proj_n0_k0` | O 投影 + **残差预置 C**（首包 ACCUM） |
| `ffn_up_n0_k0` | FFN up 第一 tile |
| `ffn_down_n0_k0` / `ffn_down_n0_k64` | K=128 链的两段：第二段带着第一段的部分和继续 ACCUM |
| `logits_n0_k0` | LM head 第一 tile |

`--all` 会导出全部 81 段（每段一个 case）。

---

## 5. 误差与限制（详见 REPORT.md）

* 端到端 logits 相对 RMS 误差 **3.3%–6.8%**（5 个 seed），余弦相似度
  **0.9978–0.9994**，top-1 5 次中 4 次一致、top-5 保持同序。
* 误差可分解为「量化」与「ATTN 定点近似」两源：量化误差 2.6%–5.2%，
  LUT 量化误差 ~3%–5%（attention 输出），温度错配在 `balanced` 策略下为 0。
* Q/K/V 在 `balanced` 策略下几乎不削顶（≤0.9% 的 KV 行），因为
  `0.0221 ≈ 127` 级 int8 在 1σ≈1 的激活上的自然步长 —— 与 ISA 选 8192 的设计点吻合。
* **没有**做的事（v0.1 模式）：prefill（S×S）attention 无法表达（无 mask 字段）、
  多 batch、RoPE、KV paging、跨 token 流水、层间融合；LayerNorm /
  残差 / ReLU / 重量化 / KV append / argmax 都是 host step，不是指令。
  GQA 与 int8 KV 由 §6 的 v0.2 模式覆盖。
* `isa_v01_rtl` 的 RTL 只用 Verilator 做过功能验证，本目录**没有** Vivado 结果，
  也没有在本机跑 Verilator（环境无 Verilator/g++）；向量自身的正确性由参考执行器
  与 RTL 自带 10 个 golden case 的逐位对齐来保证。

---

## 6. v0.2 模式：GQA + KV int8

依据 `validation/ARCH_v0.2.md`（设计的唯一来源）。实现原则是**增量**：v0.1
的编码、执行与向量全都不动，v0.2 只在新的 opcode/字段/能力位上生长。

### 6.1 位映射适配（必读）

ARCH_v0.2 的 record 是「8 B ctl + 56 B / 14×u32 payload」，但文档把 `w0` 也写成
`opcode`，与 8 B ctl 里的 opcode 重复。本实现取：

```
payload 字 wk  =  packet 字节 (8+4k) .. (11+4k)        k = 0..13
w0             =  32 bit 扩展 flags 字（bit 7:0 = 0，不复述 opcode）
w1 .. w13      =  文档字段号原样
```

因此 `ATTN` 的扩展 flags 在 `w0`、q/kv head 对在 `w1`；`OP34/35/36` 的 `w0`
是保留字（必须 0），文档的 `w1..w13` 保持原编号。v0.1 包的 `imm1`（w0/w1）与
`reserved`（w2..w13）依旧必须全 0，`Packet.ext` 为空元组 —— 这是「旧镜像逐位
可重放」的基础。`Packet.payload` / `Packet.from_words()` 是这层的唯一入口。

### 6.2 新增 opcode 与字段

| 编号 | 名称 | 载荷（w1..w13） |
| --- | --- | --- |
| 34 | `KV_META` | flags(int8/VPU-V/双层)、`kv_base[39:0]` 低/高、`token_stride`、`head_stride`、`kv_heads|q_per_kv<<8`、`seq_len`、`k_scale`(bf16)、`v_scale`(bf16)、`k_zp|v_zp<<8`、`meta_id|layer_id<<8`、`seg_shift` |
| 35 | `TOKEN_SLOTS` | flags(覆盖/清计数)、`slot_count`(1–32)、`table_addr`、`slot_stride`(=32)、`step_id` |
| 36 | `SLICE_MAP` | flags(组播/KV 分片)、`slice_count`、`slice_id`、`work_base`、`work_count`、`rows_per_slice` |

`ATTN`（opcode 2）的 v0.2 形态：`w0` = 扩展 flags（`kv_meta_id[24:18]`、
`KV_INT8[25]`），`w1` = `q_head | kv_head<<8`，`w2..w13` = 0。描述符里仍保留
`base_k/base_v/stride_k/stride_v`，但它们是**编译期由 OP34 视图算出的冗余值**：
参考执行器会重新用 `kv_base + pos*token_stride + kv_head*head_stride` 推一遍并
逐项比对，不一致就报 `E_KV_META`（地址生成 bug 的早期捕获）。

### 6.3 GQA head 映射

* KV 布局 **token-major**：`[token][K0..K(Hkv-1)][V0..V(Hkv-1)]`，
  `token_stride = 2*Hkv*D`，`head_stride = D`；一个 token 的 K+V 连续，
  一次 copy 就能 append。
* `kv_head = q_head // q_per_kv`（OP34 的 `q_per_kv`）；ATTN 包只带
  `kv_meta_id` + head 对，不再逐 head 给 K/V 地址。
* 已验证两条编码路径：**2:1**（4 q / 2 kv，D=16）与 **8:1**（8 q / 1 kv，D=8），
  `tests/test_v02.py::GqaAddressTest` 逐 head 校验 `base_k/base_v/token_stride`
  与手算金值一致（含「q_head 与 kv_head 不匹配必须报错」）。

### 6.4 KV int8

* 对称、零点 0、**per-KV-head 静态 scale**（离线校准，一 head 一条 OP34）。
* `k_scale` 在**所有 head 上相同**：ATTN 宏的 softmax 温度是全局常量 8192，
  若 K 的网格逐 head 不同，温度就会逐 head 漂移。做法是先把 K scale 编码成
  bf16，再用**解码后的值**反推 `s_q = sqrt(D)/(8192·k_scale)`，所以
  `s_q·k_scale` 与 `sqrt(D)/8192` 严格相等（实测 mismatch factor = 1.000000000）。
* `v_scale` **逐 head 不同**（V 不进分数，网格自由），因此 O 的反量化是
  per-head：`o_dequant` host step 用 `v_scale[q_head//q_per_kv]` 把 int32 O 拉回
  float 再统一到 `s_o = max(v_scale)` 的 int8 网格上（误差 ≤ 0.5 LSB）。
* `k_zp` 在 softmax 里**严格抵消**（所有分数同减 `k_zp·Σq`），模型仍照算并
  有单测断言「有权重逐位相同」；`v_zp` 在 V 读取时减掉，所以宏输出的 int32
  已经是 V 的 int8 单位（默认两者都是 0）。
* 宏本身仍是 int32 定点（没有 bf16 AV 数据通路），V 的乘法在宏之后 —— 记为
  gap `no-bf16-av-datapath`。

### 6.5 能力协商（整页准入）

镜像在 page header 声明 `isa_level` + `required_caps`：

| 场景 | 结果 |
| --- | --- |
| v0.1 镜像（`required_caps=0`，level 1） | 任何设备都准入，按 v0.1 语义执行（实测内存快照逐字节一致） |
| v0.2 镜像（level 2，`caps=GQA_KV_MAP|KV_INT8|KV_V_DEQUANT`） | 设备须 `ISA_LEVEL>=2` 且 `required_caps & ~CAPS2 == 0`，否则整页 `E_UNSUPPORTED_CAP`(10) |
| 被拒页 | 一个包都不执行、一个字节都不写，host step 也不跑（`PlanRun.admitted=False`） |
| OP34–36 出现在 v0.1 模式 | `E_OPCODE`（旧硬件的行为） |

本模型声明 `CAPS2 = 0x33C`（GQA_KV_MAP、KV_INT8、BATCH32、MULTI_SLICE、
KV_SEG_128M、KV_V_DEQUANT），**不**声明 `M1_256/M2_128/M8_32`（没有 PE morph）
与 `MACRO_SPAN_8K`（没有 OP33 循环），需要它们的镜像会被明确拒绝而不是跑错。

### 6.6 两个配置与实测误差（float golden 对比，seed 20240101）

| 量 | v0.1 (MHA, D=16) | **gqa2**（4q/2kv, D=16） | **gqa8**（8q/1kv, D=8） |
| --- | --- | --- | --- |
| QKV 宽度 / KV stride | 192 / — | 128 / 64 B | 80 / 16 B |
| 包数（gemm / attn / ctrl） | 644 (640/4/0) | 583 (576/4/3) | 538 (528/8/2) |
| 段数 / 存储占用 | 81 / 45 184 B | 74 / 40 288 B | 68 / 36 592 B |
| 估算周期/token | 51 460 | 46 580 | 42 996 |
| logits 相对 RMS | 4.26% | **2.32%** | **3.96%** |
| logits 余弦 | 0.99910 | **0.999731** | **0.999225** |
| logits max abs | 0.1343 | 0.0556 | 0.1157 |
| attention 相对 RMS | 6.11% | 4.62% | 5.57% |
| top-1 / top-5 | 命中 / 同序 | 命中 / 5 个全中（序对调 1 处） | 命中 / 同序 |
| K/V 削顶比例 | kv 0.49% | k 0.39% / v 0% | k 3.1% / v 3.1% |

gqa2 的误差比 v0.1 更小（KV 只有 2 个 head，per-head V scale 更贴合分布）；
gqa8 的 D 只有 8，attention 的温度/分辨率都更粗，误差略大但 top-1/top-5 全中。

### 6.7 新增/未覆盖

* `python3 -m isa_v02_compiler v02` 会在 `build/v02/` 下为两个配置各写
  `program.bin` / `descriptors/` / `manifest.json` / `report.json`，另有一份
  `v02_report.json` 汇总。
* v0.2 **不生成 RTL 向量**：`isa_v01_rtl` 是 v0.1 硬件，遇到 OP34 只会报
  `E_OPCODE`；「旧硬件跑新镜像」正是 §6.5 的拒绝用例，用 Python 侧测。
* 未覆盖：M=1/2/8 数据通路、batch 32 实跑（只有槽位表与上限校验）、
  slice 分片执行（只有 OP36 编码）、macro span ≥8k（没有 OP33）、
  bf16 AV、prefill/mask。全部列在 `isa.GAPS_V02`（manifest 的 `gaps` 里可见）。

### 6.8 周期模型（按 v0.2 实测校准）

RTL 重做 MAC 流水后，8×8×8 从 1096 降到 **522** 周期、稳态 0.991 MAC/cyc，所以
`ref_exec.estimate_gemm_cycles` 换成

```
m·n·k        MAC 周期（稳态 1 MAC/cyc）
+ k          流水填充（每级一行 A/B）
+ 2          控制/排空
+ 2·ACCUM    C 回读
```

| case | RTL v0.2 实测 | `est_cycles` |
| --- | --- | --- |
| `gemm_8x8x8` | 522 | **522**（512+8+2） |
| `gemm_8x8x8` + ACCUM | — | 524 |
| `gemm_1x8x8`（GEMV） | —（v0.1 为 144） | 74 |
| `attn_decode_d8_s8` / `attn_s1` | 299 / 61 | 299 / 61（**未变**） |
| `gemm_then_attn` | 1390 → 1034 | 逐包串行求和 + 8（不含 per-engine 重叠） |

三点注意：① 比 `m·n·k+4`（=516）多出的 6 拍是填充项 `k`，只有写成 `k+2` 才与
522 精确对齐；② ATTN 的公式没动；③ `est_cycles` 仍是**逐包串行和**，多宏段会
高估 RTL 的实测（per-engine issue 的重叠收益不在模型里），它只用于 RTL 向量的
`max_run` 预算与相对比较。这些锚点由 `tests/test_ref_exec.py::CycleModelTest` 钉住。
