# OpenNPU ISA v0.3 主从式多芯片扩展规格

**状态**：设计提案 + 参考实现（`isa_v02_compiler/multichip.py` 已实现并通过位等价测试；片间链路 RTL 不在本文范围）。
**依据**：单芯片 b1 decode 程序（`tiny_decoder.prepare()`，T1 = **51 460 周期**，~96 个 step）；`validation/ARCH_v0.2.md` 的 v0.2 线格式与语义；本文所有 speedup/latency 为**周期模型输出**，由 `multichip.scalability_table` 在真实编译程序上实测得出，不是硬件实测。
**口径**：N 为从机数（主机不计入 N）；batch=1 锚点（program.bin/manifest 对 isa-v0.2 字节级一致）冻结不动，本扩展纯增量。

---

## 0. 一页结论

单芯片不在帕累托前沿上：先进工艺每个 MAC 的成本高于它所替代的硅片，微操作调优买不回这个差距。我们拥有的杠杆是**复制**——把 N 颗商品级 die 组成一台逻辑机器。v0.3 不改 64 B 线格式、不改 OP2/OP4 既有语义，只把包里**原本未用的 `imm0` 字节**定义为路由字段，其余全部是编译器/系统层增量。

| N 从机 | 分组 G | 流水线深度 | period (cyc) | 延迟 (cyc) | 加速比 | 效率 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 51 460 | 51 460 | 1.000× | 1.000 |
| 2 | 1 | 2 | 26 344 | 52 164 | 1.953× | 0.977 |
| 2 | 2 | 1 | 51 460 | 51 460 | 2.000× | 1.000 |
| 4 | 1 | 4 | 14 096 | 53 572 | 3.651× | 0.913 |
| 4 | 2 | 2 | 26 344 | 52 164 | 3.907× | 0.977 |
| 4 | 4 | 1 | 51 460 | 51 460 | 4.000× | 1.000 |
| 8 | 1 | 8 | 7 686 | 55 172 | 6.695× | 0.837 |
| 8 | 2 | 4 | 14 096 | 53 572 | 7.301× | 0.913 |
| 8 | 4 | 2 | 26 344 | 52 164 | 7.814× | 0.977 |
| 8 | 8 | 1 | 51 460 | 51 460 | 8.000× | 1.000 |

**核心判断**：
1. **延迟与吞吐解耦**。深流水线（G=1）把单 token 延迟从 51 460 压到 7 686 周期（6.70×），但流水线饱和使效率降到 0.837；数据并行分组（G>1）用延迟换吞吐，G 组吞吐 ×G、延迟不变、权重复制 G 份。
2. **片间流量是 O(H) 字节，不是 O(权重)**。N=8 实测 16 条链路、每条 64–352 B（解码激活按列分布，载荷=生产者写区间∩消费者读区间），相对 ~7 k 周期的片内 stage，链路开销可忽略——这是 decode 能扩展的根本原因。
3. **每片存储远未打满**。N=8 时单片最大 19 072 B，远小于 64 KiB；单片反而要 45 184 B。
4. **master 不在关键路径上**。每轮派发 G 个 token embedding（64 B）+ 汇聚 G 份 logits（512 B）= 704×G 周期 ≤ 5 632，低于一切流水线 period（最小 7 686）；表中 `bottleneck` 列恒为 pipeline。

---

## 1. 目标与边界

### 1.1 目标

把一份单芯片编译产物（`Program`：有序 step 列表 + memmap + 包流）变成主从式多芯片程序：

- 1 个 master：配置期组播权重、运行期按组轮转派发 token、汇聚 logits；**不是**流水线阶段。
- N 个 slave：每个持有独立的 64 KiB 存储映像，执行程序的一段；slave 可继续分组（G 组数据并行），组内深流水、组间复制。
- 跨片数据流显式化为链路表（LINK），每条链路是 (生产片, 消费片, buffer 字节区间) 三元组。

### 1.2 不适用 / 未做

- 片间链路 RTL、NoC、SerDes：本文只定义帧格式与开销模型（文档级）。
- 训练/反向传播切分：本文只覆盖 decode（推理）步。
- batch>1：batch=1 锚点冻结，多 batch 是后续版本。
- 权重多份拷贝的片间一致性：G 组各自持有副本，配置期一次性组播，无运行期一致性问题。

---

## 2. 主从拓扑与分工

```
            ┌──────────── master ────────────┐
            │ 配置期: 权重组播到每个 slave    │
            │ 运行期: token 轮转派发 (G 组)   │
            │ 结束期: logits 汇聚             │
            └───┬───────┬───────┬───────┬────┘
                │       │       │       │
              ┌─▼─┐   ┌─▼─┐   ┌─▼─┐   ┌─▼─┐
              │s0 │──►│s1 │──►│s2 │──►│s3 │   组内: 深流水, 激活沿链路向前
              └───┘   └───┘   └───┘   └───┘
              ┌─▼─┐   ┌─▼─┐   ┌─▼─┐   ┌─▼─┐
              │s4 │──►│s5 │──►│s6 │──►│s7 │   第二组 (G=2 时)
              └───┘   └───┘   └───┘   └───┘
```

| 角色 | 配置期 | 每 token 运行期 |
|---|---|---|
| master | 组播权重/初始映像；下发链路表 | 轮转派发 token 到 G 组；汇聚各组 logits（argmax 在 master） |
| slave（组内首片） | 接收权重 | 执行自己的 step 段；把激活推给下一片 |
| slave（组内中片） | 接收权重 | 执行自己的 step 段；入链来自上一片，出链推向下一片 |
| slave（组内末片） | 接收权重 | 执行自己的 step 段；把 logits 回传 master |

每个 slave 的**本地 host 口**运行属于自己的 host step（layernorm/requant/memcpy/preseed 等），不需要经过 master——master 只做派发与汇聚，不在数据通路上。

---

## 3. 切分算法

`partition_program(program, n_chips)`：

1. **按程序顺序连续切**。step 列表（host step 与 ISA segment 交错）被切成 N 段连续区间，第 k 片拿第 k 段。依赖因此恒向前（低片号 → 高片号），不存在环。
2. **minimax 最优平衡**。在全部合法切割点（~82 个）上跑最小化最大片周期的算法（见 R5：小输入 DP、大输入二分+贪心，同最优），而不是"攒够 target 就切"的贪心。贪心在切割点分布不均时饿死尾部片——实测 N=8 贪心 max_stage=7 392，最优 6 758（距理想 6 432 仅 5.1%），period 8 208→7 686。
3. **切割点约束**（`_cut_allowed`）：只允许在 host step 之前，或新依赖链之前（首 macro 无描述符，或 `chain_pos == 0`）。**ACCUM 链不跨片**——跨片在正确性上成立（部分和作为链路字节搬运），但每个 k-tile 多耗一条链路，切分器直接不做。
4. **每片独立 64 KiB 存储映像**：该片用到的 buffer 按原 addr 序重新 bump-alloc，`delta = 新基址 − 旧基址`；描述符 decode → 平移基址 → validate + faults → encode；**包流一个字节不动**（v0.2 语义不变）。host step 的 `src/dst/values.addr` 与 `src_addr/dst_addr/addr` 同步平移。

实测 N=8 切分：片周期 `[6754, 6754, 6600, 6146, 6758, 6160, 5534, 6754]`，片存储 `[13184, 13120, 19072, 13184, 17600, 8576, 17344, 8768]` B。

---

## 4. 链路

### 4.1 推导

`_derive_links`：对每个消费片的每个 buffer 读区间，找生产片的写区间，**交集**非空则生成一条 LINK（按 (生产片, 消费片, buffer, offset, nbytes) 去重）。载荷 = 生产者写区间 ∩ 消费者读区间——消费者不读的字节不搬。因为切分连续，链路恒向前（`src_chip < dst_chip`）。

覆盖规则（`_coverage_problems`）：对每次跨片读，在程序序里找最近一次覆盖同字节区的写；若写在别的片，必须有入链路；若无先前写，由初始映像（权重、prefill KV、token embedding）服务。ACCUM 描述符的 C 是读-改-写：既记为读（触发链路搬运累加基线）也记为写。

### 4.2 实测流量（N=8）

16 条链路，每条传输 64–352 B。典型载荷是 32–128 token 的 int8 激活列切片（acc_qkv/acc_down/acc_logits 按 32 B 列分布到多片）。权重 buffer（w_qkv/w_o/w1/w2/wv）**从不上链路**——每组各自持有副本。每片出链开销 0–928 周期（瓶颈片 chip4：stage 6 758 + 出链 928 = period 7 686）。

### 4.3 开销模型

```
transfer(nbytes) = overhead_cycles + ceil(nbytes / bytes_per_cycle)
默认 overhead_cycles = 64, bytes_per_cycle = 1
latency(N) = Σ stage_i + Σ link transfers        （一个 token 端到端）
period(N)  = max_i (stage_i + 出链开销_i)         （稳态流水线周期）
speedup    = T1 / period；G 组时 ×G
```

### 4.4 master 瓶颈模型

master 不在数据通路上，但每轮要串行完成 G 次派发 + G 次汇聚：

```
master_round(G) = G × (transfer(|x_i8|) + transfer(|acc_logits|))
                = G × (ov+64 + ov+512) = G × (2·ov + 576) 周期
系统吞吐 = min(流水线 G/period, master G/master_round)
```

默认链路（ov=64）下 master_round ≤ 5 632（G=8），低于一切 period（最小 7 686 @N=8 G=1），master 永不成为瓶颈（表中 `bottleneck` 列恒为 `pipeline`）。**翻转点可解析求出**：单芯片组（per=1）无片间链路，period 恒为 T1，故 master bind 条件为

```
G × (2·ov + 576) > T1  →  ov > (T1/G − 576) / 2
```

G=8、T1=51 460 时 **ov > 2 928 周期/条**（默认 64 的 46 倍）。`master_bind_overhead()` 输出该值，`link_sensitivity()` 用扫描验证：ov=2 928 时 G=8 仍为 pipeline，ov=2 929 翻为 master。慢链路对深流水伤害更大（ov=256 时 N=8 G=1 从 6.695× 降到 6.087×，每片 4 条出链 ×256），但 G=8 布局不受影响（无片间链路）。配置期的权重组播（一次性）按 token 流摊销，不在每轮成本内。

### 4.5 存储与复制模型（R3）

每个 G 组持有**一整份**权重 + 独立的 KV/激活映像：

```
sys_weight_bytes(G) = G × 40 960（toy；7B 为 G × 6.74 GB）
sys_store_bytes(G)  = G × Σ_chips store_used(per-pipeline plan)
```

toy 实测：G=1（8 级流水）总 store 110 848 B，G=8（单芯片组）361 472 B——每片映像从 45 184 B 缩到单片全量 45 184 B 不变，但组数 ×8 使总量增长（激活/ KV 每组独立）。**组数的物理约束是总存储，不是链路**：HBM ASIC 80 GiB → G ≤ 11（7B）；ZCU102 4 GiB DDR 流式 → G=1。表中 `sys_store_bytes`/`sys_weight_bytes` 两列 + 可选 `store_budget` 阈值给出 `store_ok`。

---

## 5. ISA v0.3 增量（文档级）

### 5.1 `imm0` 路由字段

64 B record 的 `imm0`（bits 56..63）在 v0.2 中未使用。v0.3 定义：

| 值 | 语义 |
|---|---|
| `0x00` | 本片执行（local） |
| `0x01`–`0xFE` | slave `chip_id + 1`（0–253 号从机） |
| `0xFF` | master |

**向后兼容**：v0.2 核心忽略 `imm0`，因此带路由字节的 v0.3 包流在未改动的 v0.2 从机上逐位等价执行（测试 `test_v03_route_field_keeps_slave_semantics` 验证：writes 与 cycles 完全一致）。254 个从机是单字节路由的容量上限。

### 5.2 链路帧格式（文档级，无 RTL）

```
帧 = 帧头 + 载荷
帧头: src_chip(1B) | dst_chip(1B) | buffer_id(1B) | offset_hi(1B)
      offset_lo(1B) | nbytes_hi(1B) | nbytes_lo(1B) | reserved(1B)
载荷: nbytes 字节，源片 store → 目标片 store 的平铺拷贝
```

`offset/nbytes` 是 buffer 相对量；目标地址 = 目标片该 buffer 基址 + offset（重映射保持 buffer 内偏移不变，见 §3.4）。

### 5.3 每片 token 作用域

一个 token 在一个时刻只属于一个 slave（组内流水位置即作用域）。KV cache 按组复制（G 组各一份完整 KV）；组内各片通过链路传递的是**激活列切片**，不是 KV。master 派发 token 时轮转选组，组内沿流水线前进。

---

## 6. 正确性证据

全部在 `isa_v02_compiler/tests/test_multichip.py`，对真实编译程序（`tiny_decoder.prepare()`）：

| 测试 | 断言 |
|---|---|
| `test_partition_preserves_packet_stream` | N=1/2/4/8 包流 to_hex 逐位一致（v0.2 流未被触碰） |
| `test_single_chip_plan_is_bit_identical` | N=1 描述符逐位一致、store_used 一致 |
| `test_partition_fits_and_validates` | validate()==[]、每片 ≤64 KiB、段 ≤8 包/≤16 描述符、Σstage==T1 |
| `test_links_flow_forward_and_cover_reads` | 链路恒向前、区间合法、载荷 == 写区间∩读区间、权重不上链路 |
| `test_multichip_bit_exact` | N=2/4/8：11 个激活 buffer 的分布式读取 == 单片金模型逐位一致；写区间并集覆盖全 buffer |
| `test_v03_route_field_keeps_slave_semantics` | 带 imm0 路由字节的包执行逐位等价；route_byte 边界（0→1，253→254，254 报错） |
| `test_scalability_model` | 加速比单调、深流水饱和 <8×、minimax 切分 ≤6 800（理想 6 432）、master 永不 bind、(8,8)==8.0 且 latency==T1、同 N 下分组不减吞吐 |
| `test_store_replication_columns` | R3：`sys_store_bytes == G × Σ片存储`、`sys_weight_bytes == G × 40 960`；`store_budget` 阈值正确翻转 `store_ok`（G=1 过、G=8 不过） |
| `test_link_sensitivity` | R1：ov=256 时 N=8 G=1 仍 >5.5×；ov=4 096 时 G=8 翻为 master 且仍 >5×；解析翻转点 2 929 与扫描一致（2 928 过 / 2 929 翻） |
| `test_balanced_groups_scales` | R5：随机 40 组样例上 O(n log n) 路径与 DP **最大片周期完全一致**、切割点全部合法、覆盖全步；n=20 000 步 ×8 片正确完成（8×2 500 均分） |

---

## 7. 边界与风险

- **R1 链路开销模型（已解决）**：overhead=64 cyc/条、1 B/cyc 是一阶假设。`link_sensitivity()` 扫描 overhead ∈ {64, 256, 1 024, 4 096} × 带宽 ∈ {1, 4} B/cyc：载荷仅 64–352 B，带宽影响的是每条链路的载荷周期（ov=256 时 bpc=1→4 把 period 8 454 降到 7 950），overhead 才是主导项。结论在 4× 慢链路下不破（N=8 G=1 仍 6.09×）；master bind 的解析翻转点 ov=2 929（默认的 46 倍）由 `master_bind_overhead()` 给出、扫描验证。风险从"隐藏假设"变成"显式可查的边界"。
- **R2 主机瓶颈（已解决）**：见 §4.4。默认链路下 master 永不 bind；bind 条件 G×(2·ov+576) > T1。
- **R3 权重复制（已解决）**：`scalability_table` 新增 `sys_weight_bytes`/`sys_store_bytes` 列与可选 `store_budget`→`store_ok`。toy：G=1 总 110 848 B → G=8 总 361 472 B（每组 45 184 B）。**组数受总存储约束，不受链路约束**：7B + 80 GiB HBM → G ≤ 11；ZCU102 4 GiB → G=1（流式）。组内按流水线分布，单片只存自己 stage 的权重（N=8 单片最大 19 KB）。
- **R4 batch=1 锚点**：本扩展不触碰 compiler.py/isa.py 既有行为，锚点（644 包/640 GEMM + 4 ATTN/81 段）必须保持字节级一致。
- **R5 切分算法可扩展性（已解决）**：`_balanced_groups` 双算法同最优——n ≤ 512 走 O(n²k) DP（91 步微秒级）；更大输入走**二分答案 + 最大延伸贪心** O(n log n)（组数约束下的可行性单调，交换论证保证贪心最优；`len(cutset) ≥ k−1` 时 ≤k 组最优总可细分为恰好 k 组，和只会更小）。随机 40 组交叉验证两者最大片周期完全一致；n=20 000 步 ×8 片直接完成。接口 `partition_program(program, n_chips)` 不变。
