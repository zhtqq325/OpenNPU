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
| 2 | 1 | 2 | 26 990 | 52 196 | 1.907× | 0.953 |
| 2 | 2 | 1 | 51 460 | 51 460 | 2.000× | 1.000 |
| 4 | 1 | 4 | 14 096 | 53 572 | 3.651× | 0.913 |
| 4 | 2 | 2 | 26 990 | 52 196 | 3.813× | 0.953 |
| 4 | 4 | 1 | 51 460 | 51 460 | 4.000× | 1.000 |
| 8 | 1 | 8 | 8 208 | 55 140 | 6.269× | 0.784 |
| 8 | 2 | 4 | 14 096 | 53 572 | 7.301× | 0.913 |
| 8 | 4 | 2 | 26 990 | 52 196 | 7.627× | 0.953 |
| 8 | 8 | 1 | 51 460 | 51 460 | 8.000× | 1.000 |

**核心判断**：
1. **延迟与吞吐解耦**。深流水线（G=1）把单 token 延迟从 51 460 压到 8 208 周期（6.27×），但流水线饱和使效率降到 0.784；数据并行分组（G>1）用延迟换吞吐，G 组吞吐 ×G、延迟不变、权重复制 G 份。
2. **片间流量是 O(H) 字节，不是 O(权重)**。N=8 实测 15 条链路、每条 64–352 B（解码激活按列分布），相对 ~7 k 周期的片内 stage，链路开销可忽略——这是 decode 能扩展的根本原因。
3. **每片存储远未打满**。N=8 时单片最大 19 072 B，远小于 64 KiB；单片反而要 45 184 B。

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
2. **贪心平衡**。目标 `target = T1 / N`；当前片累计周期 ≥ target 且允许切割时切下一片。
3. **切割点约束**（`_cut_allowed`）：只允许在 host step 之前，或新依赖链之前（首 macro 无描述符，或 `chain_pos == 0`）。**ACCUM 链不跨片**——跨片在正确性上成立（部分和作为链路字节搬运），但每个 k-tile 多耗一条链路，切分器直接不做。
4. **每片独立 64 KiB 存储映像**：该片用到的 buffer 按原 addr 序重新 bump-alloc，`delta = 新基址 − 旧基址`；描述符 decode → 平移基址 → validate + faults → encode；**包流一个字节不动**（v0.2 语义不变）。host step 的 `src/dst/values.addr` 与 `src_addr/dst_addr/addr` 同步平移。

实测 N=8 切分：片周期 `[6754, 6754, 6600, 6760, 7376, 7392, 6754, 3070]`，片存储 `[13184, 13120, 19072, 13184, 17600, 8576, 9024, 8768]` B。

---

## 4. 链路

### 4.1 推导

`_derive_links`：对每个消费片的每个 buffer 读区间，找生产片的写区间，交集非空则生成一条 LINK（按 (生产片, 消费片, buffer, offset, nbytes) 去重）。因为切分连续，链路恒向前（`src_chip < dst_chip`）。

覆盖规则（`_coverage_problems`）：对每次跨片读，在程序序里找最近一次覆盖同字节区的写；若写在别的片，必须有入链路；若无先前写，由初始映像（权重、prefill KV、token embedding）服务。ACCUM 描述符的 C 是读-改-写：既记为读（触发链路搬运累加基线）也记为写。

### 4.2 实测流量（N=8）

15 条链路，每条传输 64–352 B。典型载荷是 32–128 token 的 int8 激活列切片（acc_qkv/acc_down/acc_logits 按 32 B 列分布到多片）。权重 buffer（w_qkv/w_o/w1/w2/wv）**从不上链路**——每组各自持有副本。

### 4.3 开销模型

```
transfer(nbytes) = overhead_cycles + ceil(nbytes / bytes_per_cycle)
默认 overhead_cycles = 64, bytes_per_cycle = 1
latency(N) = Σ stage_i + Σ link transfers        （一个 token 端到端）
period(N)  = max_i (stage_i + 出链开销_i)         （稳态流水线周期）
speedup    = T1 / period；G 组时 ×G
```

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
| `test_links_flow_forward_and_cover_reads` | 链路恒向前、区间合法、权重不上链路 |
| `test_multichip_bit_exact` | N=2/4/8：11 个激活 buffer 的分布式读取 == 单片金模型逐位一致；写区间并集覆盖全 buffer |
| `test_v03_route_field_keeps_slave_semantics` | 带 imm0 路由字节的包执行逐位等价；route_byte 边界（0→1，253→254，254 报错） |
| `test_scalability_model` | 加速比单调、深流水饱和 <8×、(8,8)==8.0 且 latency==T1、同 N 下分组不减吞吐 |

---

## 7. 边界与风险

- **R1 链路开销模型**：overhead=64 cyc/条、1 B/cyc 是一阶假设。实测载荷 64–352 B，即使 10× 更慢的链路也不改变结论（每条 ≤4 k cyc vs ~7 k cyc stage）；但若链路带宽降到 0.1 B/cyc 量级，深流水效率会进一步下滑。
- **R2 主机瓶颈**：master 派发/汇聚不在周期模型内。b1 下每 token 一次派发+一次汇聚，O(1) 消息；G 大时 master 口数成为物理约束（本文不建模）。
- **R3 权重复制**：G 组各持一份权重（6.74 GB/组 @7B）。组数受存储而非链路约束；HBM 平台无虞，SRAM 平台 G≤2。
- **R4 batch=1 锚点**：本扩展不触碰 compiler.py/isa.py 既有行为，锚点（644/640/4/81）必须保持字节级一致。
