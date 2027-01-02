# REPORT — ISA v0.1/v0.2/v0.3 编译器与参考执行器（微型 decoder）

本文报告 `isa_v03_compiler/` 的实际交付范围、实测数字、与 RTL 契约的对齐证据，
以及**没有**做到的部分。所有数字都可以用第 8 节的命令复现。

§9 是 v0.2 增量（GQA 2:1/8:1 + int8 KV、OP34/35/36、能力协商）；
§10 是 v0.3 增量（OP3 `VPU` 七个微操作、host step 归零、8 页全 ISA rollout）。
v0.1 的 644 包镜像与 8 个 RTL 向量在 v0.2/v0.3 模式下逐位不变。

---

## 1. 交付范围（先说清覆盖到哪）

| 项 | 状态 |
| --- | --- |
| GEMM（int8×int8→int32，8×8×8 tile，ACCUM） | ✅ 完整：QKV / O 投影 / FFN up / FFN down / LM head 全部走 GEMM 包 |
| fused decode ATTN（单 query、单 head、D≤16、S≤16） | ✅ 完整：4 个 head、D=16、S=8，固定点 LUT 与 RTL 逐位一致 |
| QKV → 每 head ATTN → O 投影 → 残差 → FFN → LM head | ✅ 全链路编译并执行（644 包 / 81 段） |
| 依赖链（token 记分牌） | ✅ K 链段内 1→8 串联；跨段靠内存部分和续接 |
| RTL 可执行向量 | ✅ 8 个 case（`--all` 可导出全部 81 段） |
| LayerNorm / 残差 / ReLU / 重量化 / KV append / argmax | v0.1/v0.2：⚠️ host step（见 §6）；**v0.3：✅ 全部是 OP3 指令，host step = 0**（见 §10） |
| GQA + int8 KV（v0.2） | ✅ 2:1 与 8:1 两条编码路径，端到端误差见 §9（v0.1 模式仍是 MHA） |
| M=1/2/8 数据通路、batch 32 实跑、slice 分片、macro span | ❌ 未做（无 PE morph / OP33，见 §9.6） |
| prefill（S×S attention）、mask、RoPE、KV paging、多层 | ❌ 未做（ISA 无法表达，见 §6/§7） |

也就是说：**单层 decoder 的单 token decode step 里所有矩阵乘与注意力都被编译成
包流并由参考执行器跑通**；围绕它们的逐元素工作（归一化、残差、量化、拷贝）在
ISA 里没有指令可用，编译器把它们写成 manifest 中显式、可复现的 host step，
而不是假装被硬件执行了。

---

## 2. 编译结果

`python3 -m isa_v03_compiler build`（seed 20240101，policy=balanced）：

```
packets            644  (gemm 640, attn 4, nop 0)
segments            81  (每段 ≤ 8 包, ≤ 16 描述符, ≤ 16 token)
packet stream    41216 B (644 × 64 B)
descriptor tables 81 × 256 B
store used       45184 / 65536 B   (权重 40960 + KV 1024 + 激活/累加器 ~3200)
est. cycles      51460 / token      (40960 MAC → 0.80 MAC/cycle，v0.2 流水线 1 MAC/cyc；v0.1 公式下是 104436 / 0.39)
writes            5184 words        (640×8 + 4×16)
```

分段构成：`qkv` 24 段、`attn_h*` 1 段（4 包）、`o_proj` 8 段、`ffn_up` 16 段、
`ffn_down` 16 段、`logits` 16 段。

K = 128 的 `ffn_down` 一条链有 16 个包，必然跨段：第 49 段（k 0..56）写部分和，
第 50 段（k 64..120）以 `ACCUM` 在此基础上继续 —— 两段都作为独立 RTL case 导出，
第二段的 `mem.hex` 就是第一段跑完后的镜像。

---

## 3. 量化方案（实测 scale，seed 20240101）

对称 int8、零点 0、`[-127,127]`；权重逐输出通道、激活逐张量，校准集 = prompt 7
token + decode token。

| 量 | scale | 说明 |
| --- | --- | --- |
| `x`（输入 hidden） | 0.016175 | 只用于残差与 LN 输入 |
| `ln1` 输出 | 0.029532 | QKV 的 A |
| **`attn`（Q/K/V 共用）** | **0.022097** | 由 ISA 固定温度反解：`s=sqrt(sqrt(D)/8192)` |
| `ln2` 输出 | 0.025585 | FFN up 的 A |
| FFN hidden | 0.020662 | FFN down 的 A |
| `lnf` 输出 | 0.027634 | LM head 的 A |
| 权重 | 逐通道 192/64/128/64/128 个 scale | 写进 manifest |

attention 的 scale 不是校准值，而是由 `w ≈ e^{-(m-score)/8192}` 反解出来的：
`score_f = s_q·s_k·score/sqrt(D)` 要与 `score/8192` 等价，必须
`s_q·s_k = sqrt(16)/8192 = 1/2048`。硬件温度对齐因子实测 **1.000000**。

attention 输出 O 是 int8 V 的加权平均（|O| ≤ 127），所以 int32→int8 的「打包」
是无损的，不需要额外 rescale —— 这一点被 `pack_low_bytes` 的断言（|O|>127 直接
报错）保护，实测 4 个 head、8 个 key 全程未触发。

---

## 4. 误差（float golden = 同一张图的 float64 前向 + 标准 1/sqrt(D) softmax）

### 4.1 seed 扫描（5 组随机权重）

| seed | logits 相对 RMS | 余弦 | top-1 | 纯量化误差 | ATTN 定点额外误差 | attention 相对误差 | LUT 量化误差 | KV 削顶 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20240101 | 4.26% | 0.99910 | ✅ | 4.00% | 4.07% | 6.11% | 4.98% | 0.49% |
| 7 | 6.75% | 0.99775 | ✅ | 4.58% | 3.90% | 9.58% | 4.34% | 0.29% |
| 11 | 4.03% | 0.99920 | ✅ | 2.62% | 3.06% | 5.75% | 4.90% | 0.39% |
| 99 | 5.85% | 0.99828 | ❌ | 5.17% | 2.64% | 7.42% | 3.21% | 0.88% |
| 12345 | 3.35% | 0.99944 | ✅ | 2.68% | 3.48% | 4.49% | 3.66% | 0.59% |

列定义：

* **纯量化误差** = float golden vs「同样 int8 操作数 + float softmax」→ 只含量化；
* **ATTN 定点额外误差** = 「int8 操作数 + float softmax(硬件温度)」vs 真实 ATTN 宏
  → 只含 LUT/定点归一化带来的误差；
* **温度错配** = 标准 softmax vs 硬件温度 softmax → `balanced` 策略下 logits 差异
  实测 **0.000000**（相对 RMS < 1e-9），说明 scale 反解是对的。

### 4.2 单步明细（seed 20240101，prompt `[39,99,107,71,108,36,76]`，decode token 76）

| 量 | float golden | 硬件（参考执行器） |
| --- | --- | --- |
| logits[0:6] | 0.9687, −0.6216, 0.7564, 2.6656, 2.9530, −2.1777 | 0.9473, −0.5908, 0.7662, 2.6670, 2.9526, −2.1480 |
| top-1 | 4 | 4 |
| top-5 | 4, 3, 83, 30, 56 | 4, 3, 83, 30, 56 |
| QKV 投影相对误差 | — | 1.44% |
| 每 head attention 最大误差（V 的 int8 LSB） | — | 0.088 / 0.029 / 0.045 / 0.125 |

误差主项是 int8 量化（权重逐通道 + 激活逐张量，无 per-token 缩放），其次是
ATTN 的 log 域量化（LUT 一级 = `e^{-1/8}` = 0.883，即 12%/步），与 RTL README §6
给出的量级一致。误差在归一化中互相抵消，因此输出误差远小于单权重误差。

### 4.3 两种 attention scale 策略（同一 seed）

| policy | `s_attn` | 温度因子 | Q/K/V 削顶 | logits 相对误差 | attention 相对误差 |
| --- | --- | --- | --- | --- | --- |
| `balanced`（默认） | 0.022097 | **1.0000** | 0% / 0% / 0% | **4.26%** | **6.11%** |
| `kv-calibrated` | 0.016612 | 0.5652 | 0% / 4.7% / 3.1% | 23.58% | 34.04% |

结论：在固定温度的 ATTN 宏上，**温度对齐远比 K/V 的量程利用率重要** —— 这也
正是把这个 scale 交给编译器、而不是留给校准器决定的原因。

---

## 5. 与 RTL 的逐位对齐证据

`tests/test_ref_exec.py::RtlVectorParityTest` 把 `isa_v01_rtl/vectors/` 自带的 10 个
golden case（含 GEMM、GEMV、ACCUM、ATTN D=8/S=8、S=1、GEMM→ATTN→GEMM 依赖链、
OOB 故障、永不满足的依赖）整体重放，逐字比较输出区、`error`、`error_code`、
`done_bitmap`、`idle`、`final_fe_state`：**10/10 全部一致**。

周期模型：v0.1 时期用的是 `m·n·(2k+1)+8`（一 MAC 两周期），与当时的 RTL 对得上
（`gemm_8x8x8` 1096/1096、`gemv_1x8x8` 144/144、`attn_decode_d8_s8` 299/299、
`attn_s1` 61/61、`dependency_2pkt` 2188/2192、`attn_dep_chain` 595/603）。
**v0.2 的 MAC 流水重做后**（RTL 实测 8×8×8 从 1096 降到 522、稳态 0.991 MAC/cyc），
GEMM 的估算改成

```
estimate_gemm_cycles = m·n·k   (MAC 周期，稳态 1 MAC/cyc)
                     + k       (流水填充：每级一行 A/B)
                     + 2       (控制/排空)
                     + 2·ACCUM (C 回读)
```

| case | RTL v0.2 实测 | 本模型 | 备注 |
| --- | --- | --- | --- |
| `gemm_8x8x8` | **522** | **522** | 512 MAC + 8 填充 + 2 控制 |
| `gemm_8x8x8` + ACCUM | — | 524 | 加 2 拍 C 回读 |
| `attn_decode_d8_s8` | 299 | 299 | ATTN 时序未变 |
| `attn_s1` | 61 | 61 | 同上 |
| `gemv_1x8x8` | （v0.1 为 144） | 74 | 新流水线未单独实测，按同一公式外推 |
| `gemm_then_attn` | 1390 → **1034** | 逐宏串行求和 + 8 | 重叠不建模：per-engine issue 的收益（−26%）不在 `est_cycles` 里 |

**为什么不是文档给的 `m·n·k + 4`**：那个式子对 8×8×8 给出 516，比实测 522 低 6 拍。
把填充项写成 `k`（8 拍，正好一级流水一行 A/B）后，8×8×8 精确落在 522，且
`m·n·k + k + 2` 对 1×8×8 给出 74（旧公式 144），与「一 MAC 一周期 + 填充」的
物理解释一致。`tests/test_ref_exec.py::CycleModelTest` 把这几个锚点钉住了。

单宏级别的对齐（522/522、299/299、61/61）说明参考执行器仍是 RTL 的逐位模型；
但 `est_cycles` 是**逐包串行求和**，不含 per-engine 重叠，所以多宏段（例如
`gemm_then_attn`）的估算会高于 RTL 的实测值 —— 这一点在 §9.2 的整步数字里体现
为「保守上限」，不是精度误差。

> 本机没有 Verilator/g++，所以没有在这里跑 `make test`；生成物按
> `vector_format.json` 由 `vectors.validate_case()` 做了结构自检（行数、位宽、
> 区域求和、`pkt_count` ≤ 8、地址对齐），并用参考执行器回放核对。
> 周期改动只影响 `meta.txt` 的 `max_run` 预算（收紧，例如 3864→2000），
> `mem/desc/pkt/expect.hex` 逐字节未变。

---

## 6. ISA 缺口与最小兼容方案

`isa.GAPS` 里逐条记录（每条含 spec 依据 / 影响 / 兼容方案）：

| 缺口 | 影响 | 采用的最小兼容方案 |
| --- | --- | --- |
| 只有 NOP/GEMM/ATTN，无向量指令 | 残差、重量化、LN、int32→int8 打包、argmax 无指令 | 编译期生成 host step（进 manifest，可复现）；残差折叠进 C 预置 |
| ATTN 温度固定 8192、无 scale 字段 | 无法传 `1/sqrt(D)` | 反解 `s_q·s_k = sqrt(D)/8192`，把温度误差压到 0 |
| 无拷贝/DMA 指令 | 缓冲区无法由包流搬动 | 内存规划器编译期定址，整块镜像随包流一起交付 |
| GEMM 单 tile（M,N,K ≤ 8） | K=64 需 8 包、K=128 需 16 包 | K 链 + ACCUM + token 依赖；跨段用内存部分和 |
| 队列 8 / 表 16 / token 16 | 644 包无法一次跑完 | 切成 81 个自包含段，每段即一个合法 RTL case |
| ATTN 无 causal mask | prefill 的 S×S 无法表达 | 只做 decode：KV 截到 `S = position+1`，天然无需 mask |
| C/O 对齐不检查（word 端口会截低位） | 错位描述符静默错 | `isa` 层在编码前强制 4 B 对齐并报错 |
| token 一次性、无死锁检测 | 依赖写错会永久阻塞 | 编译器静态校验每段 `dep_mask` 只指向先前包；执行器把阻塞显式报告为 `blocked/settled=FE_WAIT_DEP` |

未新增任何 opcode，也没有改 spec；`isa.verify_against_spec()` 在每次测试里逐项
比对 96 个常量、全部字段位置和 64 条 LUT。

---

## 7. 已知限制 / 风险

1. **不是完整 decoder**：v0.1 只有 1 层、batch=1、MHA、无 prefill、无 RoPE、
   无 KV paging、无多层融合；`seq=8` 是 KV cache 容量，decode 时 S=position+1。
   GQA 与 int8 KV 由 v0.2 模式覆盖（§9），但 batch 仍为 1、层数仍为 1。
2. **host step 不在 ISA 内**：LayerNorm/残差/ReLU/重量化/字节打包/KV append 都是
   主机侧（或未来 DMA/VPU）动作。若要在板上自足，需要新增 VADD/VQUANT/DMA 类
   指令或一个 VPU 微码通道（本任务明确不允许新增 opcode）。
3. **性能仍然不是可外推的**：51 460 周期/token 是 v0.2 流水线（1 MAC/cyc）下逐包
   串行求和的结果，不含 DMA/主存/流水重叠与 per-engine issue 收益，也不含 host
   step；它只用来给 RTL 向量估 `max_run` 与做相对比较。
4. **RTL 未在本机跑**：向量已按格式生成并自检，参考执行器与 RTL 自带 10 个 case
   逐位一致，但"生成的这 8 个 case 在 Verilator 上真实通过"这一步需要在有
   Verilator 的环境执行（`cp -r vectors ... && make test`）。
5. **随机权重、未训练**：误差数字说明的是这条链路在 int8 + 定点 attention 下的
   保真度，不代表任何真实模型的精度。
6. 仓库原有测试 `tests/unit/test_board_and_resident.py` 在本环境有 12 个 error，
   原因是环境缺 `Pillow` 且 `opennpu` 未 `pip install -e`（`ModuleNotFoundError`），
   与本次改动无关：本次只新增 `isa_v03_compiler/`，未修改任何已有文件
   （`git status` 只有 `?? isa_v03_compiler/`）。

---

## 8. 复现

```bash
cd <repo root>
python3 -B -m unittest discover -s isa_v03_compiler/tests -t . -v     # 149 tests (85 + 33 + 31)
python3 -m isa_v03_compiler check
python3 -m isa_v03_compiler build   --out isa_v03_compiler/build
python3 -m isa_v03_compiler vectors --out isa_v03_compiler/vectors
python3 -m isa_v03_compiler v02     --out isa_v03_compiler/build/v02
python3 -m isa_v03_compiler build --seed 7 --policy kv-calibrated --out /tmp/alt
```

* `build/`：`program.bin`（644×64 B 连续包流）、`descriptors/000_s000.bin …`、
  `manifest.json`（配置 / 内存图 / 量化参数 / host step / 每段包与描述符 / 缺口）、
  `report.json`（本次实测指标）。
* `vectors/`：8 个 case（`meta.txt` 里 `region=` 声明期望输出区，`expect.hex` 按
  声明顺序拼接）＋ `index.txt`。

---

## 9. v0.2：GQA + KV int8（增量报告）

依据 `validation/ARCH_v0.2.md`。目标是把 v0.1 的「MHA + fp32 语义 KV」扩展成
「GQA + int8 KV」，并且**不破坏** v0.1 的任何既有行为。

### 9.1 范围与位映射

| 项 | v0.1 | v0.2 |
| --- | --- | --- |
| opcode | NOP / GEMM / ATTN | + OP34 `KV_META`、OP35 `TOKEN_SLOTS`、OP36 `SLICE_MAP` |
| ATTN 定位 K/V | 描述符 4 个地址 + stride | `kv_meta_id`（ext flags `w0`）+ `q_head|kv_head<<8`（`w1`） |
| 头映射 | 1:1（MHA） | `kv_head = q_head // q_per_kv`（验证 2:1 与 8:1） |
| KV 存储 | int8（共享 s_attn） | int8，per-KV-head scale，token-major 布局 |
| 准入 | 无 | page header `isa_level` + `required_caps`，缺能力整页拒 |
| packet 载荷 | `imm1`/`reserved` 必须 0 | `w2..w13` 承重；v0.1 包保持空 `ext` |

位映射的取舍见 README §6.1：文档把 `w0` 同时写成 opcode，与 8 B ctl 重复，本实现
把 `w0` 用作扩展 flags 字（OP34/35/36 时该字必须为 0），文档的 `w1..w13` 保持原编号。

### 9.2 编译结果（seed 20240101）

| 量 | v0.1 (MHA D=16) | gqa2 (4q/2kv D=16) | gqa8 (8q/1kv D=8) |
| --- | --- | --- | --- |
| QKV 宽度 | 192 | 128 | 80 |
| GEMM 包 | 640 | 576 | 528 |
| ATTN 包 | 4 | 4 | 8 |
| 控制包（OP34+OP35） | 0 | 3（2 meta + 1 slots） | 2（1 meta + 1 slots） |
| 总包 / 段 | 644 / 81 | 583 / 74 | 538 / 68 |
| 包流字节 | 41 216 | 37 312 | 34 432 |
| 存储占用 | 45 184 | 40 288 | 36 592 |
| 估算周期/token | 51 460 | 46 580 | 42 996 |
| 估算周期/token（v0.1 公式） | 104 436 | 94 292 | 86 760 |
| KV cache | 2×64×8 = 1 024 B | 64×8 = 512 B | 16×8 = 128 B |

控制包被单独切成一段（`slot_init` host step 与 `qkv_requant` 夹住），因此不会
和 GEMM/ATTN 抢 8 包队列；`KV_META` 段没有 completion token（COMP 引擎语义）。

周期列已按 RTL v0.2 的实测流水线重算（`m·n·k + k + 2`，见 §5）：8×8×8 由 1096 降到
522，因此三个配置的 `est_cycles` 都接近腰斩（gqa2 94 292 → 46 580，−50.6%；
gqa8 86 760 → 42 996，−50.4%；v0.1 104 436 → 51 460，−50.7%）。注意这是**逐包
串行和**：RTL 的 per-engine issue 还会让 GEMM 与 ATTN 部分重叠（`gemm_then_attn`
1390 → 1034），这段收益不在 `est_cycles` 里。

### 9.3 GQA 地址轨迹（与手算金值比对）

`tests/test_v02.py::GqaAddressTest` 用非零且互不相同的 K/V 字节铺满视图区，
逐 head 断言 `base_k/base_v/token_stride`：

| 配置 | `token_stride`/`head_stride` | q_head → (kv_head, base_k, base_v) |
| --- | --- | --- |
| 2:1, D=16, kv_base=0x800 | 64 / 16 | 0→(0,0x800,0x820) 1→(0,0x800,0x820) 2→(1,0x810,0x830) 3→(1,0x810,0x830) |
| 8:1, D=8, kv_base=0x800 | 16 / 8 | 0..7→(0,0x800,0x808) |

同时断言三类**必须报错**的情形：`q_head` 推导出的 kv_head 与包里的不一致、
描述符 `base_k/base_v` 与视图不一致、描述符 stride ≠ `token_stride`。

### 9.4 KV int8 数值行为

* **scale**：`k_scale` 全 head 相同（温度约束），先 bf16 再反解 Q：
  `k_scale = bf16(sqrt(sqrt(D)/8192))`、`s_q = (sqrt(D)/8192)/k_scale`，
  实测温度因子 **1.000000000**（D=16: k=0.02209473、D=8: k=0.01855469）。
  若改用「先取 s_q 再 bf16」，温度会偏 0.1–0.2% —— 已记为 gap `kv-scale-bf16`。
* **v_scale 逐 head**：gqa2 为 0.023682 / 0.017212（两个 head 不同），
  `s_o = max(v_scale) = 0.023682`，O 的重定标误差 ≤ 0.5 LSB。
* **k_zp 严格抵消**：单测把 `k_zp` 从 0 改到 9，`scores` 全部平移
  `9·Σq`，`weights` 逐元素**完全相等**，输出不变。
* **v_zp**：从 V 读取处减掉，单测断言 `ΣO` 单调变小（zp=4 时），输出单位仍是
  V 的 int8（默认 0）。

### 9.5 精度（logits/attention vs float golden，5 个 seed）

float golden 是同一张 GQA 图的 float64 前向 + 标准 `1/sqrt(D)` softmax。

| 配置 | seed | logits 相对 RMS | logits 余弦 | top-1 | attention 相对 RMS | K 削顶 | V 削顶 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gqa2 | 20240101 | **2.32%** | 0.99973 | ✅ | 4.62% | 0.39% | 0.00% |
| gqa2 | 7 | 2.06% | 0.99979 | ✅ | 3.42% | 0.39% | 0.00% |
| gqa2 | 11 | 3.62% | 0.99935 | ✅ | 6.79% | 0.78% | 0.78% |
| gqa2 | 99 | 5.26% | 0.99865 | ✅ | 10.99% | 1.56% | 0.78% |
| gqa2 | 12345 | 1.89% | 0.99982 | ✅ | 3.11% | 0.39% | 0.39% |
| gqa8 | 20240101 | **3.96%** | 0.99923 | ✅ | 5.57% | 3.12% | 3.12% |
| gqa8 | 7 | 2.38% | 0.99973 | ✅ | 3.32% | 0.00% | 1.56% |
| gqa8 | 11 | 7.16% | 0.99745 | ✅ | 11.84% | 1.56% | 1.56% |
| gqa8 | 99 | 5.27% | 0.99866 | ✅ | 9.52% | 1.56% | 0.00% |
| gqa8 | 12345 | 10.05% | 0.99495 | ✅ | 14.83% | 3.12% | 0.00% |
| v0.1（对照） | 20240101 | 4.26% | 0.99910 | ✅ | 6.11% | kv 0.49% | — |

单步明细（seed 20240101，两个配置各自 top-1 都命中，warmup prompt 相同）：

| 量 | gqa2 golden / hw | gqa8 golden / hw |
| --- | --- | --- |
| logits[0:4] | −1.2155/−1.2191, −1.1112/−1.0820, 1.4487/1.4205, 1.4242/1.4227 | −1.0419/−0.9740, −1.2148/−1.1925, 0.5700/0.6248, 0.6034/0.5283 |
| top-1 | 95 / 95 | 39 / 39 |
| top-5 | [95,38,52,126,67] / [95,38,126,52,67] | [39,89,21,91,72] / 同序 |

结论：

1. **2:1 比 v0.1 更准**（2.32% vs 4.26%）：KV 只有 2 个 head，per-head V scale
   比共享网格更贴合分布，attention 输出误差同样从 6.11% 降到 4.62%。
2. **8:1 的 D=8 是误差主因**（最差 seed 10.05%）：D 减半后每个分数只有 8 个
   乘积项、LUT 温度系数 `sqrt(D)` 更小，量化噪声在 softmax 里被放大的比例更高；
   top-1 仍 5/5 命中。如果目标是 D=8 的 8:1，建议把 V 也共享 Q 的网格（能省一次
   重定标），或接受 ≤10% 的相对 RMS。
3. 温度项不复存在（两个配置的 mismatch factor 都是 1.0），所以误差全部来自
   int8 量化 + ATTN 定点 LUT，量级与 v0.1 §4 一致。

### 9.6 能力协商与 v0.1 兼容（可复现证据）

| 用例 | 断言 |
| --- | --- |
| v0.1 镜像 → v0.2 设备 | `required_caps=0`，被准入；`run_plan` 在 `isa_level=V02` 与 `V01` 两次运行的 **64 KiB 内存快照逐字节相同**，`done_mask` 列表相同 |
| v0.1 程序含 OP34 时 | 编码期就被 `validate_program` 拒绝（`isa_level` 与 opcode 不匹配） |
| v0.2 镜像 → 缺能力的设备 | `required_caps |= M2_128` 后 `E_UNSUPPORTED_CAP`(10)；`results=[]`、`host_trace=[]`、内存快照未变（整页拒绝） |
| OP34 出现在 v0.1 模式 | `check_packet` 返回 `E_OPCODE`（旧硬件行为），v0.2 模式返回 `NONE` |
| v0.1 ATTN 包在 v0.2 执行器 | `imm1==0` → 仍走 v0.1 宏路径（不是"静默当成 v0.2"） |

### 9.7 新增缺口与风险

`isa.GAPS_V02`（已进 manifest 的 `gaps`）：

| 缺口 | 影响 | 处理 |
| --- | --- | --- |
| `no-m1-m2-datapath` | 本模型是 8×8×8 GEMM，没有 PE morph | 不声明 M1_256/M2_128/M8_32，需要它们的镜像被拒 |
| `kv-scale-bf16` | bf16 只有 8 bit 尾数 | 先编码 k_scale，再由解码值反解 s_q，温度误差 0 |
| `kv-k-zp-cancels` | k_zp 不进 softmax | 仍实现并在单测里证明权重不变 |
| `no-bf16-av-datapath` | AV 仍是 int32 宏 | V 的 scale/zp 在宏后施加，单位保持一致 |
| `batch32-capacity` | 64 KiB 放不下 32 槽 KV | 实现槽位表与上限校验，实跑 batch=1 |
| `macro-span-verifier` | 无 OP33 循环，一包一 tile | 不声明 MACRO_SPAN_8K，改为报告包数 |

风险：

1. **D=8 的 8:1 误差上限 ~10%**（见 §9.5），若下游要求 ≤5%，需换 D=16 的 8:1
   或调整 V 网格。
2. `KV_META` 的 `kv_base` 是 40 bit，但本参考存储只有 64 KiB；高 8 bit 只做了
   宽度校验，没有真实地址段/TLB 行为（ARCH_v0.2 的 R4 未触及）。
3. OP36 `SLICE_MAP` 只做了编码/回环与合法性校验，没有多切片执行语义。
4. 参考执行器把 `k_scale/v_scale` 当作宏边界之外的元数据（分数仍走整数通路），
   真正的 bf16 反量化在 VPU 上的时序/流量未建模。

### 9.8 复现

```bash
cd <repo root>
python3 -B -m unittest discover -s isa_v03_compiler/tests -t . -v    # 149 tests (85 + 33 + 31)
python3 -m isa_v03_compiler check                                    # v0.1 + v0.2 静态校验
python3 -m isa_v03_compiler v02 --out isa_v03_compiler/build/v02     # 两个配置
python3 -m isa_v03_compiler v03 --out isa_v03_compiler/build/v03     # 全 ISA 层
python3 - <<'PY'                                                     # seed 扫描
from isa_v03_compiler import tiny_decoder
for name in ("gqa2", "gqa8"):
    for seed in (20240101, 7, 11, 99, 12345):
        r = tiny_decoder.evaluate_v2(name, seed=seed)["report"]
        print(name, seed, r["errors"]["logits_vs_golden"]["relative_rms"])
PY
```

产物：`build/v02/gqa2/`、`build/v02/gqa8/`（各自 `program.bin`、`descriptors/`、
`manifest.json`、`report.json`），以及汇总的 `build/v02/v02_report.json`。

---

## 10. v0.3：host step 闭包（OP3 `VPU`，RTL 未实现）

目标：把 v0.2 里仍在 host 上的算子（embedding 取行、3 个 LayerNorm、6 次重量化、
2 次残差、KV append、argmax）落成 ISA 可表达的宏，使**一层 decoder 的全部步骤**
在参考执行器上跑通、host step = 0；新增 opcode 只做 spec／编译器／参考执行器。

### 10.1 ISA 增量

| 项 | 内容 |
| --- | --- |
| opcode | **3 `VPU`**；`imm0` = 微操作号（1–7）；`desc_idx` → 128 bit **向量描述符**（复用 GEMM 位布局，`kind=0`：`base_a`=src、`base_b`=aux、`base_c`=dst、`m`=rows、`n`=count、`k`=元素宽度、三条 stride） |
| 载荷 | `w1` f32 src scale、`w2` f32 gamma scale、`w3` f32 dst scale、`w4` f32 eps、`w5` u32 misc（标志+小地址）、`w6` f32 beta scale；`w0`/`w7..w13` 保留必须 0 |
| 微操作 | 1 `LNORM`（bit0=RMS、bit1=无 β）、2 `ROPE`（Q15 表）、3 `REQUANT`（bit16=ReLU、bit17=逐通道 dst、misc[15:0]=残差 addend）、4 `ADD`、5 `ARGMAX`、6 `COPY`、7 `GATHER` |
| 能力位 | `CAPS2` bit11 `VPU_MICRO`、bit12 `ROPE`、bit13 `HOST_STEP_FREE`；`ISA_LEVEL=0x0003`，v0.3 页 `required_caps = GQA_KV_MAP\|KV_INT8\|KV_V_DEQUANT\|VPU_MICRO\|HOST_STEP_FREE` |
| 错误码 | 新增 **12 `E_VPU`**（微操作参数/标志非法、保留字非 0、越界） |
| 描述符复用 | 没有新增描述符 kind（`kind` 只有 1 bit）：OP3 借用 GEMM 的 128 bit 布局当向量描述符，opcode 消歧；`valid/dtype/kind/stage` 的前端检查顺序与 GEMM 完全一致 |
| RTL | **未实现**。`isa_v01_rtl` 遇 OP3 报 `E_OPCODE`；v0.2/v0.1 设备按能力位整页拒绝 |

逐位契约（实现于 `ref_exec.vpu_exec`，独立 numpy 复算见 `tests/test_v03.py`）：

* `LNORM`：`sum`、`sum(x²)` 精确整数；`mean = s_src·sum/n`；`var = s_src²·sum(x²)/n − mean²`；
  `rstd = 1/√(var+eps)`（float64，唯一非整数步）；
  `y = ((x·s_src − mean)·rstd·(γ·s_aux)) + β·s_beta`，`dst = clip(round_half_away(y/s_dst), −128, 127)`。
  RMSNorm = `bit0` 置位（跳过均值项）；β 位宽不足时 `bit1` 置位。
* `ROPE`：`pairs` 在 `misc[31:16]`，表每行 `pairs` 个 `(int16 cos, int16 sin)`；
  `out[2i] = round_half_away((a·c − b·s)/32768)`、`out[2i+1] = round_half_away((a·s + b·c)/32768)`。
  90° 手造表验证 `(a,b) → (−b,a)`，位置 0 验证恒等。
* `REQUANT`：`v = acc_i32·tab[i]`（f32 逐通道表）、可选 ReLU、可选 `+addend_i8·s_aux`、
  按单值或逐通道 dst scale 量化。
* `ARGMAX`：反量化后取最大，平局取最小下标，结果 u32。
* `COPY`/`GATHER`：`GATHER` 的下标是内存里的 u32（embedding 取行），不引入标量指令。

### 10.2 一层 decoder 的 host step → 指令

| v0.2 host step | v0.3 指令 | 每页数量（gqa2 / gqa8） |
| --- | --- | --- |
| embedding 取行 | `V_GATHER` | 1 / 1 |
| LayerNorm ×3 | `V_LNORM` | 3 / 3 |
| QKV/O/FFN 重量化 + K/V 逐 head 量化 | `V_REQUANT` | 9 / 5 |
| 残差 ×2（原 C 预置） | `V_REQUANT` 的 addend 通道 | 2 / 2 |
| KV append | `V_COPY` | 1 / 1 |
| RoPE（v0.3 新增到模型） | `V_ROPE` | 2 / 2 |
| argmax | `V_ARGMAX` | 1 / 1 |
| **合计** | | **17 / 15** |

预填充也不再需要 host：8 个位置各编成一页，依次执行（teacher forcing 的 token
从镜像里的 token 表读），每页自己把 K/V 追加进 cache、把 argmax 写回内存。

### 10.3 实测（seed 20240101）

| 量 | v0.2 单步 | **v0.3（8 页 rollout）** | gqa8 v0.2 → v0.3 |
| --- | --- | --- | --- |
| page / 段 | 1 / 74 | **8 / 600** | 1 / 68 → 8 / 560 |
| 包（gemm/attn/vpu/ctrl） | 583 (576/4/0/3) | **4800 (4608/32/136/24)** | 538 → 4424 (4224/64/120/16) |
| 存储占用 | 40 288 B | **52 096 B** | 36 592 → 48 080 B |
| 估算周期 | 46 580 | 383 672（8 页） | 42 996 → 352 952 |
| **host step** | 12 | **0** | 12 → **0** |
| logits 相对 RMS | 2.32% | 2.93% | 3.96% → 6.30% |
| logits 余弦 | 0.99973 | 0.99958 | 0.99923 → 0.99802 |
| attention 相对 RMS | 4.62% | 5.23% | 5.57% → 5.69% |
| top-1 / V_ARGMAX | ✅ 95 / — | ✅ 95 / 95 | ✅ 39 → 91（换模型后 golden 也变） |

存储 +11.8 KB 的去向：embedding 表 8 192 B、f32 scale 表 2 304 B（注意力 O 的
逐 head V scale 也进了表）、LN 参数 384 B、RoPE 表 256 B、y1/y2/argmax 缓冲。

### 10.4 精度：5 个 seed 的端到端

| 配置 | seed | logits 相对 RMS | 余弦 | top-1 | attention 相对 RMS |
| --- | --- | --- | --- | --- | --- |
| gqa2 | 20240101 | **2.93%** | 0.99958 | ✅ | 5.23% |
| gqa2 | 7 | 2.82% | 0.99961 | ✅ | 5.93% |
| gqa2 | 11 | 3.92% | 0.99924 | ✅ | 6.56% |
| gqa2 | 99 | 4.40% | 0.99904 | ✅ | 9.30% |
| gqa2 | 12345 | 2.25% | 0.99976 | ✅ | 3.26% |
| gqa8 | 20240101 | **6.30%** | 0.99802 | ✅ | 5.69% |
| gqa8 | 7 | 4.11% | 0.99916 | ✅ | 8.98% |
| gqa8 | 11 | 12.96% | 0.99162 | ✅ | 19.10% |
| gqa8 | 99 | 5.06% | 0.99872 | ✅ | 7.37% |
| gqa8 | 12345 | 9.13% | 0.99582 | ✅ | 13.53% |

逐级误差（seed 20240101，相对 RMS）：gqa2 `x1 1.39% → y1 3.45% → x2 3.11% →
ffn 3.01% → y2 2.69% → x3 2.86%`；gqa8 `1.39% → 5.41% → 5.44% → 6.22% → 6.02% → 6.08%`。
比 v0.2 差的 0.6–2.3 个百分点来自三处**真实**损失：RoPE 在 int8 上做、残差中转到
int8（y1/y2 各多一次量化）、LayerNorm 的输入从 int32 累加器变成 int8 向量。

### 10.5 测试

149 个单测全绿（继承 118 + 新增 31）：

| 新增用例组 | 覆盖 |
| --- | --- |
| `VpuMicroOpTest`（8） | LNORM/RMSNorm/ROPE/REQUANT(+ReLU+残差+逐通道 dst)/ADD/ARGMAX(平局)/COPY/GATHER 与独立 numpy 复算逐位一致；90° 手造表 `(a,b)→(−b,a)`；位置 0 恒等 |
| `VpuEncodingTest`（6） | 包+描述符 round-trip、f32 参数「所见即镜像所得」、保留字拒绝、kind 检查、越界、v0.2/v0.1 模式返回 `E_OPCODE`、LNORM 缺 β scale 报错 |
| `V03CapabilityTest`（3） | v0.3 页需新能力位；v0.2 镜像在 v0.3 设备上仍跑（且仍用 host step）；被拒页零写入 |
| `V03LayerTest`（14） | 每页 host step = 0、页数=位置数、每包合法、每页 VPU 数 = 13+2·Hkv、8 页 rollout、KV cache 全位置非零、logits/attn 对 golden、温度因子、能力声明与三级拒绝、存储上限、确定性、argmax 落在词表内 |

`python3 -B -m unittest discover -s isa_v03_compiler/tests -t .` → 149 tests，2.6 s
（含 8 页 × 2 配置的两次完整 rollout）。

### 10.6 剩余项与风险

1. **OP3 无 RTL**：`isa_v01_rtl` 会报 `E_OPCODE`；因此 v0.3 页**不生成 RTL 向量**
   （`vectors/` 仍是 v0.1 的 8 个 case，不喂不能跑的向量）。要做 RTL，需要先冻结
   OP3 的定点配方。
2. **f32 参数与 f32 scale 表**：报文里 4 个 f32、内存里 ~2.3 KB f32 表。真实 RTL
   若只有 bf16/定点，需要重新冻结舍入；本包的 `VpuRecord` 已强制「构造值 = f32 值」，
   避免模型与镜像不一致。
3. **LNORM 的 rsqrt** 是唯一非整数步；未来 RTL 用 Q16 表或 Newton 迭代时，int8
   输出可能有 ±1 LSB 差异，需在对齐时确认（其余步骤都是纯整数或精确 scale 乘法）。
4. **无标量/循环指令**：每个 decode step 是一页、position 烘进载荷。真要跑长序列，
   需要一个计数器寄存器文件（属于 v0.4 的候选）。
5. **采样不在 ISA**：只有 argmax；top-k/temperature 属下一阶段。
6. gqa8 + D=8 的最差 seed 仍有 12.96% 相对 RMS（与 v0.2 的 D=8 结论一致，RoPE 又加了
   一点），若下游要求 ≤5%，应换 D=16 或提高 KV/激活网格精度。
