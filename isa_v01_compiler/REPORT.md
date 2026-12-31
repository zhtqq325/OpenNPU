# REPORT — ISA v0.1 编译器与参考执行器（微型 decoder 单 token decode）

本文报告 `isa_v01_compiler/` 的实际交付范围、实测数字、与 RTL 契约的对齐证据，
以及**没有**做到的部分。所有数字都可以用第 8 节的命令复现。

---

## 1. 交付范围（先说清覆盖到哪）

| 项 | 状态 |
| --- | --- |
| GEMM（int8×int8→int32，8×8×8 tile，ACCUM） | ✅ 完整：QKV / O 投影 / FFN up / FFN down / LM head 全部走 GEMM 包 |
| fused decode ATTN（单 query、单 head、D≤16、S≤16） | ✅ 完整：4 个 head、D=16、S=8，固定点 LUT 与 RTL 逐位一致 |
| QKV → 每 head ATTN → O 投影 → 残差 → FFN → LM head | ✅ 全链路编译并执行（644 包 / 81 段） |
| 依赖链（token 记分牌） | ✅ K 链段内 1→8 串联；跨段靠内存部分和续接 |
| RTL 可执行向量 | ✅ 8 个 case（`--all` 可导出全部 81 段） |
| LayerNorm / 残差 / ReLU / 重量化 / KV append / argmax | ⚠️ **不是指令**，由显式 host step 完成（ISA 无对应 opcode，见 §6） |
| prefill（S×S attention）、mask、RoPE、GQA、KV paging、多 batch、多层 | ❌ 未做（ISA 无法表达，见 §6/§7） |

也就是说：**单层 decoder 的单 token decode step 里所有矩阵乘与注意力都被编译成
包流并由参考执行器跑通**；围绕它们的逐元素工作（归一化、残差、量化、拷贝）在
ISA 里没有指令可用，编译器把它们写成 manifest 中显式、可复现的 host step，
而不是假装被硬件执行了。

---

## 2. 编译结果

`python3 -m isa_v01_compiler build`（seed 20240101，policy=balanced）：

```
packets            644  (gemm 640, attn 4, nop 0)
segments            81  (每段 ≤ 8 包, ≤ 16 描述符, ≤ 16 token)
packet stream    41216 B (644 × 64 B)
descriptor tables 81 × 256 B
store used       45184 / 65536 B   (权重 40960 + KV 1024 + 激活/累加器 ~3200)
est. cycles     104436 / token      (40960 MAC → 0.39 MAC/cycle，与 RTL README §8 的 0.47 一致量级)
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

周期模型也对得上（RTL 实测 vs `estimate_*_cycles`）：
`gemm_8x8x8` 1096/1096、`gemv_1x8x8` 144/144、`attn_decode_d8_s8` 299/299、
`attn_s1` 61/61、`dependency_2pkt` 2188/2192、`attn_dep_chain` 595/603（+8 来自
ATTN 固定开销的估计）。这说明参考执行器是 RTL 的**逐位模型**，而不是另写的一个
近似实现；它输出的 `expect.hex` 因此可以作为 RTL 的 golden。

> 本机没有 Verilator/g++，所以没有在这里跑 `make test`；生成物按
> `vector_format.json` 由 `vectors.validate_case()` 做了结构自检（行数、位宽、
> 区域求和、`pkt_count` ≤ 8、地址对齐），并用参考执行器回放核对。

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

1. **不是完整 decoder**：只有 1 层、batch=1、无 prefill、无 RoPE、无 GQA、
   无 KV paging、无多层融合；`seq=8` 是 KV cache 容量，decode 时 S=position+1。
2. **host step 不在 ISA 内**：LayerNorm/残差/ReLU/重量化/字节打包/KV append 都是
   主机侧（或未来 DMA/VPU）动作。若要在板上自足，需要新增 VADD/VQUANT/DMA 类
   指令或一个 VPU 微码通道（本任务明确不允许新增 opcode）。
3. **性能没有意义**：宏是每元素 2K+1 周期的控制面原型，104 436 周期/token 只是
   把 RTL 的周期模型加起来，不含 DMA/主存/流水。
4. **RTL 未在本机跑**：向量已按格式生成并自检，参考执行器与 RTL 自带 10 个 case
   逐位一致，但"生成的这 8 个 case 在 Verilator 上真实通过"这一步需要在有
   Verilator 的环境执行（`cp -r vectors ... && make test`）。
5. **随机权重、未训练**：误差数字说明的是这条链路在 int8 + 定点 attention 下的
   保真度，不代表任何真实模型的精度。
6. 仓库原有测试 `tests/unit/test_board_and_resident.py` 在本环境有 12 个 error，
   原因是环境缺 `Pillow` 且 `opennpu` 未 `pip install -e`（`ModuleNotFoundError`），
   与本次改动无关：本次只新增 `isa_v01_compiler/`，未修改任何已有文件
   （`git status` 只有 `?? isa_v01_compiler/`）。

---

## 8. 复现

```bash
cd <repo root>
python3 -B -m unittest discover -s isa_v01_compiler/tests -t . -v     # 79 tests
python3 -m isa_v01_compiler check
python3 -m isa_v01_compiler build   --out isa_v01_compiler/build
python3 -m isa_v01_compiler vectors --out isa_v01_compiler/vectors
python3 -m isa_v01_compiler build --seed 7 --policy kv-calibrated --out /tmp/alt
```

* `build/`：`program.bin`（644×64 B 连续包流）、`descriptors/000_s000.bin …`、
  `manifest.json`（配置 / 内存图 / 量化参数 / host step / 每段包与描述符 / 缺口）、
  `report.json`（本次实测指标）。
* `vectors/`：8 个 case（`meta.txt` 里 `region=` 声明期望输出区，`expect.hex` 按
  声明顺序拼接）＋ `index.txt`。
