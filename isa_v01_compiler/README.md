# isa_v01_compiler — ISA v0.1 编译器 + Python 参考执行器

把「微型 decoder 的单 token decode step」编译成 OpenNPU 自定义 ISA v0.1 的
**可执行包流**（64 B packet + 128 bit 描述符表），并用一个与 RTL 逐位一致的
Python 参考执行器把这段码流跑出结果、对齐 PyTorch/NumPy 的 float golden。

契约来自 `isa_v01_rtl/spec/isa_v01.json`（本目录 `spec/isa_v01.json` 是一份
**只读副本**，逐字节一致；`isa.verify_against_spec()` 会逐项比对）。本目录
**不修改** `isa_v01_rtl/`、`/home/trae` 共享目录或仓库任何已有文件，也**没有
新增任何 opcode**：只有 NOP / GEMM / ATTN。

---

## 1. 目录

| 文件 | 作用 |
| --- | --- |
| `isa.py` | 64 B packet 与 128 bit 描述符的编解码、字段位置表、前端口级故障校验、Q16 指数 LUT、`GAPS`（ISA 能力缺口清单）、spec 一致性检查 |
| `ref_exec.py` | 参考执行器：64 KiB 存储、描述符表、16 个一次性 token 记分牌、GEMM/ATTN 宏的逐位模型、故障码/idle/阻塞语义 |
| `compiler.py` | 内存规划（固定地址）、`1×N×K` 矩阵乘 → 8×8×8 tile 级 GEMM 包、ACCUM 链、按 8 包/16 描述符/16 token 分段、`.bin` + manifest 输出 |
| `vectors.py` | 按 `spec/vector_format.json` 生成 RTL 测试向量（`mem/desc/pkt/expect/meta/desc.txt`）并自检格式 |
| `tiny_decoder.py` | 1 层 decoder（hidden 64 / 4 heads / head_dim 16 / FFN 128 / vocab 128 / seq 8）、int8 量化、K/V prefill、float golden、端到端评估与误差分解 |
| `__main__.py` | CLI：`check` / `build` / `vectors` / `all` |
| `tests/` | 79 个单测（编解码、执行器、编译器、端到端、向量格式、RTL 对齐） |
| `spec/isa_v01.json` | RTL 契约的只读副本（用于离线校验） |
| `vectors/` | 生成物：可直接喂给 `isa_v01_rtl` 的 Verilator testbench |
| `build/` | 生成物：`program.bin`、`descriptors/`（每段一张表）、`manifest.json`、`report.json` |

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
python3 -m isa_v01_compiler check              # spec/codec 自检 + 程序静态校验
python3 -m isa_v01_compiler build --out isa_v01_compiler/build
python3 -m isa_v01_compiler vectors --out isa_v01_compiler/vectors
python3 -m isa_v01_compiler all                # 三步一次跑完（默认）
python3 -B -m unittest discover -s isa_v01_compiler/tests -t . -v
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
* **没有**做的事：prefill（S×S）attention 无法表达（无 mask 字段）、
  多 batch、RoPE、GQA、KV paging、跨 token 流水、层间融合；LayerNorm /
  残差 / ReLU / 重量化 / KV append / argmax 都是 host step，不是指令。
* `isa_v01_rtl` 的 RTL 只用 Verilator 做过功能验证，本目录**没有** Vivado 结果，
  也没有在本机跑 Verilator（环境无 Verilator/g++）；向量自身的正确性由参考执行器
  与 RTL 自带 10 个 golden case 的逐位对齐来保证。
