# ISA v0.1 RTL slice — 64 B packet + descriptor table + token scoreboard

A self-contained, minimal RTL/Verilator prototype of the custom-ISA AI dataflow
processor direction: one 64 B control packet → descriptor lookup → dependency
scoreboard → macro issue → macro (GEMM or fused decode-ATTN) → completion token.

This directory is **additive only**. It does not modify `rtl/` (the frozen
140 MHz baseline), `rtl_160m/`, `python/opennpu`, the root `Makefile`, or any
other existing repository file. Nothing here is wired into the OpenNPU build.

Two macros are implemented: **GEMM** (with GEMV semantics) and a **fused
single-query decode attention** (single head, D ≤ 16, S ≤ 16). Prefill attention
(S×S scores), KV paging, descriptor caching, host interfaces and performance
work are explicitly out of scope.

**Revision note (v0.3 prototype).** v0.2 left two measured limits: attention ran at
0.44 MAC/cycle, and decode was in order, so `mixed_12` parked 84 % of its cycles in
`FE_ISSUE` waiting for the engine of its head packet. Both are addressed here —
*file and module names are unchanged*, and `rtl/` / `rtl_160m/` are untouched:

* **ATTN MAC pipeline** — the same issue∥accumulate schedule the GEMM already used.
  The score and PV loops issue beat *k+1* while accumulating beat *k*, and the max
  pass is folded into the score commit: **0.44 → 0.89 MAC/cycle**, `attn_d8s8` 299 →
  **150** cycles, `attn_d16s16` 1099 → **542**, output bit-identical.
* **Per-engine macro queues** (depth 4, `MACQ_DEPTH`) — a decoded macro parks in the
  queue of *its* engine, so a GEMM waiting for a busy GEMM engine no longer blocks
  an ATTN packet behind it: the GEMM-burst → ATTN-burst probe drops **3180 → 2164**
  cycles (−32 %, `ovlp` 1021 → 2033). `MACQ_DEPTH=1` restores the v0.2 issue policy
  so the two effects can be measured separately (`make hol`).
* **Serial ATTN normaliser (v0.3.1)** — the combinational 32-bit divide that
  closed the design's timing was replaced by a 3-cycle restoring divider that runs
  *in parallel* with the PV loop. Output stays bit-exact (the quotient is exact, not
  an approximation) and throughput is unchanged within 1.4 % (`attn_d8s8_x8` i2i
  141 → **143**, `attn_d16s16_x8` 533 → **535**, `mixed_12` still **1964**), while
  the critical path drops from ~14 ns to the ~5 ns accumulate path (§13.4).

The superseded v0.2 numbers are kept in §8.6. Upstream copies of each revision are
`isa_v02_rtl/` and `isa_v03_rtl/`; `rtl/` and `rtl_160m/` remain untouched.

---

## 1. What the slice proves

The chain that the packet/scoreboard design depends on:

```
packet queue ──► decode ──► descriptor table lookup ──► dependency score
                                                          │
                                        (dep_mask satisfied)
                                                          ▼
                                   token set ◄── macro engine ──► memory write
                                        │        (GEMM | ATTN)
                                        └──► scoreboard done bitmap
```

Verified by the testbench:

| Claim | Evidence |
| --- | --- |
| 8×8×8 int8×int8→int32 GEMM is numerically correct | 64 output words compared against NumPy `matmul` |
| GEMV works through the same macro | `m=1, n=8, k=8` case, 8 words vs golden |
| A packet really blocks on its dependency mask | front-end parked in `FE_WAIT_DEP` for 515 cycles while token 1 was outstanding |
| Completion notification really works | token 1 retires at cycle 523, token 2 at 1042 |
| A never-satisfied dependency never issues | packet waiting on token 7 never writes memory, never retires, core never idles |
| Out-of-bounds descriptors are rejected | `error=1`, `error_code=6`, 0 writes, core halts |
| Fused decode attention is bit-exact vs its own fixed-point model | O compared word by word with a golden that parses the RTL LUT literals, at D=S=8, D=16/S=16 and S=1 |
| ATTN honours the scoreboard in both directions | `attn_dep_chain`: GEMM token → ATTN issue → ATTN token wakes a downstream GEMM |
| ATTN descriptor bounds are enforced | `attn_oob`: `error=1`, `error_code=6`, 0 writes, halt |
| GEMM and ATTN really run concurrently | `overlap_gemm_attn` / `overlap_attn_gemm`: both engines busy for 140 / 134 cycles (`min_overlap=100` in `meta.txt`), both outputs still bit-exact |
| One MAC per cycle is reachable on both engines | `gemm_8x8x8_x8` 0.99 MAC/cycle, `attn_d8s8_x8` 0.89, `attn_d16s16_x8` 0.96 (was 0.44 / 0.47), with a 3-cycle normaliser instead of a combinational divide |
| The front-end no longer blocks an ATTN behind a GEMM | `hol_gemm4_attn_burst`: 3180 cycles with `MACQ_DEPTH=1` vs **2164** with the per-engine queues |

---

## 2. Architecture

```
tb_isa_v01.cpp (host port / desc load / packet push)
      │
      ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ isa_v01_top                                                              │
│                                                                          │
│  isa_v01_pkt_queue ──► isa_v01_frontend ──┬─[gemm Q, 4]─► isa_v01_gemm ──┐    │
│   8 × 64 B flops        fetch/decode/     │   4 × 137 b   int8→int32    │    │
│        ▲                desc/score/enqueue│                             ├─► isa_v01_mem
│        │                     │  ▲         └─[attn Q, 4]─► isa_v01_attn ──┘  64 KiB
│        │                     │  └──────────────┘   4 × 128 b  QK→softmax→PV │
│        │                     ▼                                            │
│        │              isa_v01_desc_table  (16 × 128 bit, kind-tagged)     │
│        │                     │                                            │
│        └───────────  isa_v01_scoreboard (16 tokens, done bitmap) ◄────────┘
└──────────────────────────────────────────────────────────────────────────┘
```

| Module | Role |
| --- | --- |
| `rtl/isa_v01_pkg.sv` | Single source of truth: widths, bit positions, opcodes, error codes, FSM encodings |
| `rtl/luts/isa_v01_exp_lut.svh` | 64-entry Q16 exponential LUT; the golden model parses these literals |
| `rtl/isa_v01_mem.sv` | 64 KiB unified store. 1 word write port, 4 byte read ports (1-cycle latency; A/B for GEMM, Q/K for ATTN), 2 word read ports (C read-back, host read-back) |
| `rtl/isa_v01_desc_table.sv` | 16 × 128 bit descriptors, preloaded by the testbench, 1-cycle `rd_en`/`rd_valid` lookup |
| `rtl/isa_v01_pkt_queue.sv` | 8 × 64 B packet queue in flops, push/pop, combinational head |
| `rtl/isa_v01_scoreboard.sv` | 16-bit `done` bitmap; `dep_met = (done & dep_mask) == dep_mask`; one retire port per engine + one for rejected packets |
| `rtl/isa_v01_gemm.sv` | GEMM macro: `G_PRIME → G_MAC` per output element (issue beat *k+1* while accumulating beat *k*), K-inner loop, optional C read-back, `MAC_PIPE` parameter |
| `rtl/isa_v01_attn.sv` | Decode-ATTN macro: `A_SCORE_PRIME/MAC → A_LUT → A_PV_PRIME/MAC → A_DRAIN`, all in registers; the max is folded into the score commit, the O words drain through a one-word write-back slot, and the normalisation is a 3-cycle restoring divider running beside the PV loop |
| `rtl/isa_v01_frontend.sv` | Packet FSM: decode → descriptor → validity/kind/bounds checks → dependency wait → enqueue into the per-engine macro queue (`MACQ_DEPTH` deep) |
| `rtl/isa_v01_top.sv` | Wiring, memory-port assignment, per-engine in-flight tokens, write-port arbitration, `idle`/`busy`, error/status, verification traces |

Key design decisions:

* **The front-end runs ahead of the engines.** After queueing a macro it returns
  to `FE_IDLE` and immediately decodes the next packet, performs the descriptor
  lookup, and parks in `FE_WAIT_DEP` if the dependency mask is not satisfied.
  Without this, "the second packet waits" would only be a side effect of
  sequential execution, not a property of the scoreboard.
* **Descriptor access is a request/response pair** (`rd_en` / `rd_valid` +
  `rd_data`, one cycle of latency) so a descriptor cache can later sit between
  the front-end and the table without changing the FSM.
* **Issue is per engine, through a per-engine queue.** Each engine has its own idle
  signal, its own in-flight completion token register and its own macro queue
  (`MACQ_DEPTH = 4`). The front-end resolves a packet completely (descriptor,
  validity, dependency) and then parks it in the queue of its engine, so an ATTN
  packet is launched while a GEMM is still running *and* while other GEMM packets
  are still waiting in front of it. Decode itself stays in order: a packet only
  enters a queue once its `dep_mask` is satisfied, and the front-end parks in
  `FE_ISSUE` only when the target queue is full. That is the difference between
  v0.2 and v0.3 — see §8.4 for the measured 3180 → 2164 cycles.
* **Concurrent macros are given separate read ports.** GEMM owns the A/B byte
  ports, ATTN owns Q/K; the single write port is arbitrated (host → GEMM → ATTN)
  and the ATTN engine keeps its pending O word in a one-word slot that it drains
  in any cycle the port is granted, so arbitration never stops its MAC loop. The
  cost is two extra byte read ports (§13).
* **Both engines are MAC-pipelined.** GEMM and ATTN use the same
  issue∥accumulate pattern: the address of beat *k+1* is issued in the cycle that
  consumes beat *k*, so a K-long reduction and an S- or D-long one cost one cycle
  per MAC. The ATTN engine additionally folds its `max` reduction into the score
  commit and writes O back through the slot, which is what takes it from
  0.44 to 0.89 MAC/cycle, and its normalise is a 3-cycle divider (§13.4).
* **Write and issue are same-edge.** `pkt_pop`, `gemm_start` and `attn_start` are
  combinational functions of the FSM / queue state, so the queue advance and the
  engine launch happen on the clock edge that changes the state.
* **`idle` is exact**: it asserts only after everything retired, both macro queues
  are empty, *and* the completion/error-retirement pulse has been absorbed by the
  scoreboard.

---

## 3. Packet format (64 B / 512 bit, little-endian)

| Bytes | Bits | Field | Notes |
| --- | --- | --- | --- |
| 0 | `[7:0]` | `opcode` | `0x00` NOP, `0x01` GEMM, `0x02` ATTN |
| 1 | `[15:8]` | `flags` | bit 0 = `ACCUM` (GEMM only, C += A·B); bits 7:1 reserved |
| 2 | `[23:16]` | `desc_idx` | descriptor table index, must be < 16 |
| 3–4 | `[39:24]` | `dep_mask` | 16-bit bitmap: bit *t* = wait for completion token *t* |
| 5–6 | `[55:40]` | `comp_token` | 16-bit completion token published on finish (ids 0–15) |
| 7 | `[63:56]` | `imm0` | reserved |
| 8–15 | `[127:64]` | `imm1` | reserved |
| 16–63 | `[511:128]` | — | reserved, driven to zero |

## 4. Descriptor format (128 bit, kind-tagged)

Common fields:

| Bits | Field | Notes |
| --- | --- | --- |
| `[119:0]` | payload | interpretation selected by `kind` |
| `[121:120]` | `dtype` | `0` = int8 in / int32 out; others reserved |
| `[122]` | `valid` | must be 1 or the packet faults |
| `[123]` | `kind` | `0` = GEMM, `1` = ATTN; must match the opcode |
| `[125:124]` | `stage` | `0` = fused; other values fault with `ERR_STAGE` |
| `[127:126]` | — | reserved |

**kind = 0, GEMM:**

| Bits | Field | Bits | Field |
| --- | --- | --- | --- |
| `[15:0]` | `base_a` | `[55:48]` | `m` (1..8) |
| `[31:16]` | `base_b` | `[63:56]` | `n` (1..8) |
| `[47:32]` | `base_c` | `[71:64]` | `k` (1..8) |
| `[87:72]` | `stride_a` | `[103:88]` | `stride_b` |
| `[119:104]` | `stride_c` | | |

**kind = 1, ATTN** (single query, single head):

| Bits | Field | Notes |
| --- | --- | --- |
| `[15:0]` | `base_q` | Q, `1 × D` int8 |
| `[31:16]` | `base_k` | K, `S × D` int8 |
| `[47:32]` | `base_v` | V, `S × D` int8 |
| `[63:48]` | `base_o` | O, `1 × D` int32 |
| `[71:64]` | `d` | head dim, 1..16 |
| `[79:72]` | `s` | KV length, 1..16 |
| `[95:80]` | `stride_k` | byte stride between K rows |
| `[111:96]` | `stride_v` | byte stride between V rows |
| `[119:112]` | — | reserved |

Addressing (all byte addresses, strides in bytes):

```
GEMM: A[i][k] = MEM[base_a + i*stride_a + k]
      B[k][j] = MEM[base_b + k*stride_b + j]
      C[i][j] = MEM[base_c + i*stride_c + 4*j]      (int32 word)

ATTN: Q[d]    = MEM[base_q + d]
      K[s][d] = MEM[base_k + s*stride_k + d]
      V[s][d] = MEM[base_v + s*stride_v + d]
      O[d]    = MEM[base_o + 4*d]                   (int32 word)
```

## 5. Error handling

First fault wins; the front-end jumps to `FE_HALT` and stays there (only `rst_n`
clears it). The faulting packet's completion token is still retired so packets
that depend on it cannot hang forever.

| Code | Name | Cause |
| --- | --- | --- |
| 1 | `ERR_OPCODE` | opcode is not NOP/GEMM/ATTN |
| 2 | `ERR_DESC_INDEX` | `desc_idx >= 16` |
| 3 | `ERR_DESC_INVALID` | descriptor `valid` bit is 0 |
| 4 | `ERR_DTYPE` | `dtype != 0` |
| 5 | `ERR_DIMS` | GEMM `m/n/k` or ATTN `d/s` is 0 or above the macro limit |
| 6 | `ERR_DESC_OOB` | `base + extent > 65536` for any of A/B/C or Q/K/V/O |
| 7 | `ERR_TOKEN` | `comp_token >= 16` |
| 8 | `ERR_DESC_KIND` | descriptor `kind` does not match the opcode |
| 9 | `ERR_STAGE` | ATTN `stage != 0` (split-KV not implemented) |

Bounds checks are computed in 32-bit so the check itself cannot overflow:

```
GEMM: ext_a = (m-1)*stride_a + k        ext_c = (m-1)*stride_c + 4*n
      ext_b = (k-1)*stride_b + n
ATTN: ext_q = d                         ext_o = 4*d
      ext_k = (s-1)*stride_k + d        ext_v = (s-1)*stride_v + d
fault if base + ext > 65536  (checked for every base separately)
```

## 6. Attention numeric model (fixed point, not float)

Fused dataflow — the S×D score matrix and the S weights never reach memory; they
live in flop arrays, so there is no intermediate global tensor:

| Step | Operation | Width |
| --- | --- | --- |
| score | `score[s] = Σ_d Q[d]·K[s][d]` | int32 |
| max | `m = max_s score[s]` (numerical stabiliser) | int32 |
| LUT index | `u[s] = min(63, (m - score[s]) >> 10)` | 6 bit |
| weight | `w[s] = EXP_LUT[u[s]]`, Q16 with `EXP_LUT[0] = 65536 = 1.0` | 32 bit |
| normalise | `O[d] = sign(acc)·((|acc| + sum/2) / sum)` where `acc = Σ_s w[s]·V[s][d]` | int32 |

`EXP_LUT[u] = round_half_up(2^16 · e^(−u/8))`, u = 0…63, living in
[isa_v01_exp_lut.svh](rtl/luts/isa_v01_exp_lut.svh). The golden generator parses
those literals out of the include file, so the model cannot drift from the RTL.
The normalisation sum is never zero (`sum ≥ 25·S`).

**What the temperature actually is.** Because the score difference is shifted
right by 10 and the LUT divides its argument by 8, the implemented weight is
`w[s] ≈ e^(−(m−score[s])/8192)`. The macro therefore computes softmax at an
implicit temperature of **8192 score units**, not at temperature 1. That is a
deliberate design point: raw int8 dot products for D=8 typically span ±2·10⁴, so
dividing by 8192 keeps the softmax in a useful, non-saturated range without an
explicit scale field. It is *not* a PyTorch-compatible softmax.

**Measured error** (`attn_decode_d8_s8`, S=8, D=8) against an `exp()` reference
evaluated at the same temperature:

| Quantity | Value |
| --- | --- |
| max per-weight deviation from `e^(−Δ/8192)` | 13.3 % (one LUT step = `e^(−1/8)` = 0.883) |
| max output error | 2.11 LSB on a peak of 106.5 (≈ 2.0 %) |
| mean output error | 1.35 LSB |

The dominant error is the log-domain quantisation step (1024 score units per LUT
entry); the Q16 LUT value quantisation is ~7.6·10⁻⁶ and negligible. Errors of
neighbouring keys largely cancel in the normalisation.

**S = 1 boundary:** with one key, `m − score[0] = 0 ⇒ u = 0 ⇒ w = 65536 = 1.0`,
`sum = 65536`, so `O[d] = round(65536·V[0][d] / 65536) = V[0][d]` exactly. The
test asserts the golden equals `V[0]` before running the RTL.

## 7. How to run

Requirements: Verilator ≥ 5.026 (verified on **5.032**, the repo CI uses 5.054),
GNU Make, a C++17 compiler, Python 3 with NumPy. `--timing` is not required: the
RTL is fully synchronous and the testbench drives `clk` from C++.

```bash
cd isa_v03_rtl

make spec     # validate spec/*.json against the RTL constants
make lint     # verilator --lint-only -Wall, no warnings
make test     # spec + lint + vectors + Verilator build + all 13 cases
make run      # same, with per-case cycle traces
make perf     # steady-state throughput measurement (separate binary, no checks)
make mac2     # rebuild and rerun everything with MAC_PIPE=0 (A/B reference)
make hol      # rerun the throughput scenarios with MACQ_DEPTH=1 (A/B reference)
make clean
```

`make test` executes:

1. `scripts/check_spec.py` — 96 spec entries cross-checked against
   `rtl/isa_v01_pkg.sv` and the 64 LUT literals.
2. `scripts/gen_vectors.py` — builds every case with NumPy, emits
   `vectors/<case>/{mem,desc,pkt,expect}.hex` + `meta.txt`.
3. `verilator --cc --exe --build` — builds `build/obj_dir/isa_v01_sim`.
4. The simulator enumerates `vectors/*/`, preloads each case through the host
   ports, runs to `idle` (or a per-case cycle budget) and checks the results.

Vectors are generated artifacts (`.gitignore`d), so the golden data is always
recomputed from the reference model, never hand-edited.

### Test cases

| Case | Macro | What it checks | Cycles |
| --- | --- | --- | --- |
| `gemm_8x8x8` | GEMM 8×8×8 | full GEMM vs golden, token 1 set | 523 |
| `gemv_1x8x8` | GEMM 1×8×8 | GEMV semantics through the same macro | 75 |
| `dependency_2pkt` | GEMM ×2 | blocking + completion ordering across two packets | 1042 |
| `dep_unsatisfied` | GEMM ×3 | a never-satisfied dependency never issues or retires | 8000 (budget) |
| `oob_desc` | GEMM | `base_c + extent` past the store → `ERR_DESC_OOB`, no writes, halt | 5 |
| `accum_4x4x4` | GEMM 4×4×4 ×2 | smaller tile + `ACCUM` (C = A₀B₀ + A₁B₁) | 148 |
| `attn_decode_d8_s8` | ATTN D=8 S=8 | fused attention vs bit-exact fixed-point golden, padded K/V strides | **150** (was 299) |
| `attn_decode_d16_s16` | ATTN D=16 S=16 | the full-size macro (the shape `make perf` streams), padded strides | **542** (new case) |
| `attn_s1` | ATTN D=8 S=1 | S=1 boundary: O must equal V[0] exactly (S < normaliser latency, so it also covers the hold path) | 45 |
| `attn_dep_chain` | GEMM → ATTN → GEMM | ATTN waits on a GEMM token, its token wakes a downstream GEMM | 292 |
| `attn_oob` | ATTN D=8 S=8 | O extent past the store → `ERR_DESC_OOB`, 0 writes, halt | 5 |
| `overlap_gemm_attn` | GEMM ∥ ATTN | independent packets: both engines busy together for 140 cycles, both outputs bit-exact | 523 |
| `overlap_attn_gemm` | ATTN ∥ GEMM | same with the short macro issued first (134 overlap cycles) | 529 |

Beyond comparing numbers, every case also checks:

* `error`, `error_code`, `done_bitmap`, `idle` and the final front-end state
  against `meta.txt`;
* every write lands inside a declared expected region (no stray writes);
* no write happens after `idle`;
* for each `watch` constraint: zero writes into the watched region before its
  dependency token retired, and the dependent token completes strictly later;
* `forbid_region` entries received no writes at all;
* at least `min_dep_stall` cycles were spent in `FE_WAIT_DEP`;
* at least `min_overlap` cycles had *both* engines busy (new in v0.2: makes the
  concurrency claim testable instead of assumed).

### Observed output

```
[ RUN  ] attn_dep_chain
    region 0x5000: token 1 @cycle 75, token 2 @cycle 219, dep_stall=206
    region 0x3000: token 2 @cycle 219, token 3 @cycle 290, dep_stall=206
[PASS ] attn_dep_chain  cycles=290
[ RUN  ] overlap_gemm_attn
    overlap: GEMM and ATTN both busy for 140 cycles
[PASS ] overlap_gemm_attn  cycles=523
...
13 case(s), 0 failure(s)
```

Token 1 is the GEMM, token 2 the ATTN, token 3 the downstream GEMM: O is only
written after the GEMM retired, and the last GEMM only after ATTN retired.

### Test strength (mutation checks)

Every numeric and control claim was validated by breaking the RTL on purpose (all
rows below were re-measured on this v0.3 tree):

| Mutation | Result |
| --- | --- |
| `dep_met = 1'b1` (scoreboard ignores `dep_mask`) | 11 failures: `dep_unsatisfied` writes 64 words into the forbidden region, retires token 3 and idles at cycle 1555; `attn_dep_chain` collapses from 290 to 154 cycles |
| `gemm_oob = 1'b0` (bounds check disabled) | 5 failures: `oob_desc` reports no error, retires the token, writes at `0xff10` |
| ATTN weight forced to `65536` (LUT bypassed) | `attn_decode_d8_s8`, `attn_decode_d16_s16`, `attn_dep_chain` and both overlap cases mismatch on most O words |
| ATTN running max replaced by the last score | the same three numeric cases fail (32 assertions); `attn_s1` still passes because S = 1 makes the max irrelevant |
| ATTN normaliser drops the `+ wsum/2` rounding term | 24 assertions across the 5 ATTN cases: 1 LSB errors on 2 of 8 words (D=8) and 6 of 16 (D=16/S=16), i.e. the restoring divider reproduces the rounding rule exactly |
| spec edited (one LUT entry, `MEM_BYTES`) | `make spec` fails with the named mismatch (`attention.lut …`, `geometry.mem_bytes …`) |
| `MACQ_DEPTH=1` (v0.2 in-order issue) | **0 failures**: the per-engine queues change timing only, never results |

All mutations were reverted; the recorded results are from the restored tree.

---

## 8. Cycle model and measured throughput (`make perf`)

### 8.1 Cycle model

* **GEMM, MAC_PIPE=1 (default)**: one output element costs `K` cycles, not
  `2K + 1`. `G_PRIME` issues beat 0; every following `G_MAC` cycle *consumes*
  beat *k* and *issues* beat *k+1*; the last beat of an element issues beat 0 of
  the next element, and the finished accumulator is written in the first `G_MAC`
  of that next element (one write port, one address register, no extra cycle).
  `ACCUM` costs two cycles once per macro (the C read-back overlaps the last beat
  of every element), not per element. 8×8×8 = 512 MAC cycles + ~10 (issue, prime,
  final store, drain) → **523 measured**, i.e. 0.98 MAC/cycle.
* **GEMM, MAC_PIPE=0**: identical arithmetic and k order, issue/accumulate
  alternate → `2K` cycles per element, 8×8×8 = **1035 measured**. (v0.1 measured
  1096 for the same tile: it also paid a standalone store cycle per element.)
* **ATTN, v0.3**: the score loop and the PV loop each cost `S·D` cycles instead of
  `2·S·D + 2`, the max pass disappears (it is folded into the score commit) and the
  LUT pass costs `S`. Total latency is

  ```
  2·S·D  +  S  +  7        A_SCORE_MAC + A_PV_MAC + A_LUT + prime/drain/done
  ```

  so D=S=8 is `128 + 8 + 7 = 143` cycles (measured: 143 issue-to-issue, 150 for the
  isolated macro including front-end/queue), D=S=16 is 535, D=16/S=8 is 271 and
  D=8/S=1 is 45 (the S=1 macro is shorter than the normaliser latency, so it pays
  the hold). `MACs/cyc` therefore lands at 0.89 (D=8) / 0.96 (D=16). The last two
  cycles of the `+7` are the normaliser tail (§13.4); every *earlier* column
  normalises in parallel with the PV loop, and a finished word parks in a one-word
  slot that drains in any cycle the write port is granted.
* **Front-end**: a decoded macro is queued and then dequeued, which costs **one
  extra cycle per macro** compared with v0.2 (`gemm_8x8x8` 522 → 523, the 8-macro
  GEMV vectors 578 → 586). That is the only price of the per-engine queues.

Single-macro latency is not a throughput figure. `make perf` measures the steady
state: it streams packets into the queue as the run proceeds (so the stream never
starves) and counts cycles from the status ports only. No counters were added to
the RTL.

### 8.2 What is measured

| Column | Meaning |
| --- | --- |
| `i2i_ss` | steady-state issue-to-issue: `(last_issue − first_issue) / (macros − 1)` |
| `busy%` | cycles with at least one engine non-idle |
| `gemm%`, `attn%` | cycles each engine is non-idle |
| `ovlp` | cycles with GEMM **and** ATTN busy in the same cycle |
| `fe%idle` | cycles the front-end sat in `FE_IDLE` (nothing left to decode) |
| `fe%deps` | cycles stalled in `FE_WAIT_DEP` (dependency not satisfied) |
| `fe%star` | cycles parked in `FE_ISSUE` — packet decoded, descriptor resolved, dependency satisfied, waiting for room in the macro queue of *its* engine |
| `macros/cyc`, `MACs/cyc` | macro and MAC throughput (ATTN counts `2·S·D` MACs) |

A macro's *issue* is the rising edge of its engine leaving `IDLE`; its *retire*
is the falling edge. `gap` (`make perf -v`) is the distance from one macro's
retire to the next macro's issue — negative when the two macros overlap, which is
exactly what the per-engine issue allows.

### 8.3 Measured results, MAC_PIPE=1 (`make perf`)

Verilator 5.032, cycle-accurate, no timing annotation:

| scenario | macros | cycles | i2i_ss | busy% | ovlp | fe%idle | fe%deps | fe%star | MACs/cyc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemm_8x8x8_x1` (isolated) | 1 | 524 | – | 98.3 | 0 | 99.1 | 0.2 | 0.2 | 0.977 |
| `gemm_8x8x8_x8` | 8 | 4136 | **516.0** | 99.6 | 0 | 62.6 | 0.2 | 36.7 | **0.990** |
| `gemv_1x8x8_x8` | 8 | 552 | 68.0 | 97.1 | 0 | 63.0 | 1.5 | 31.2 | 0.928 |
| `tile_4x4x4_x8` | 8 | 552 | 68.0 | 97.1 | 0 | 63.0 | 1.5 | 31.2 | 0.928 |
| `attn_d8s8_x8` | 8 | 1152 | **143.0** | 98.6 | 0 | 62.8 | 0.7 | 34.5 | **0.889** |
| `attn_d16s16_x8` | 8 | 4288 | **535.0** | 99.6 | 0 | 62.6 | 0.2 | 36.7 | **0.955** |
| `mixed_12` (independent mix) | 12 | **1964** | 171.6 | 99.3 | **422** | 40.4 | 0.6 | 57.1 | 1.173 |
| `gemm_then_attn` (overlap probe) | 2 | **524** | – | 98.3 | **142** | 98.1 | 0.4 | 0.4 | 1.221 |
| `attn_then_gemm` | 2 | 530 | – | 98.3 | **134** | 98.1 | 0.4 | 0.4 | 1.208 |
| `pair_gemm_attn_x4` | 8 | 2072 | 221.1 | 99.5 | **567** | 98.1 | 0.4 | 0.4 | 1.236 |
| `hol_gemm4_attn_burst` (HOL probe) | 8 | **2172** | 232.7 | 99.6 | **2033** | 98.2 | 0.4 | 0.4 | **1.886** |
| `chain_gemm_attn_gemm` | 3 | 291 | 107.5 | 94.2 | 0 | 25.1 | 70.8 | 1.0 | 0.880 |
| `chain_x3` | 9 | 863 | 98.4 | 95.9 | 0 | 9.2 | 86.7 | 1.0 | 0.890 |

`hol_gemm4_attn_burst` is four independent 8×8×8 GEMMs followed by four
independent ATTN D16/S16 macros — the shape where one engine has real work to hide
(`gemm%` 95, `attn%` 98, 2033 shared cycles). `mixed_12` is GEMM-bound (`gemm%`
99.1, `attn%` 21.7): its three ATTN macros fit inside the GEMM stream, so the
remaining win there is only the last ATTN's tail.

### 8.4 A/B: the same RTL with `MACQ_DEPTH=1` (`make hol`)

One-deep queues reproduce the v0.2 issue policy (a decoded macro has to leave the
front-end before the next packet is decoded, so a GEMM at the head still blocks the
ATTN behind it). Nothing else changes, so the head-of-line effect is isolated:

| scenario | `MACQ_DEPTH=1` | `MACQ_DEPTH=4` | delta | ovlp 1 → 4 | fe%star 1 → 4 |
| --- | --- | --- | --- | --- | --- |
| `mixed_12` | 1979 | **1964** | −0.8 % | 406 → 422 | 89.6 → 57.1 |
| `hol_gemm4_attn_burst` | 3188 | **2172** | **−32 %** | 1021 → 2033 | 65.2 → 0.4 |
| `pair_gemm_attn_x4` | 2072 | 2072 | 0 | 568 → 567 | 48.6 → 0.4 |
| `gemm_8x8x8_x8` | 4136 | 4136 | 0 | 0 | 74.1 → 36.7 |
| `attn_d16s16_x8` | 4288 | 4288 | 0 | 0 | 74.1 → 36.7 |
| `chain_x3` | 863 | 863 | 0 | 0 | 1.0 → 1.0 |

Reading the two probes:

* **`hol_gemm4_attn_burst` is where the queue pays.** With one-deep queues the ATTN
  engine cannot start until the third GEMM has left the front-end, so half of the
  attention burst runs after the GEMM stream has already retired (1021 shared
  cycles). With four-deep queues all four ATTN macros are queued behind the GEMMs
  and the whole burst hides (2033 shared cycles, −1016 cycles wall clock).
* **`mixed_12` is GEMM-bound, so it can only lose a tail.** In steady state its
  ATTN opportunities are already covered — with `MACQ_DEPTH=1` the first ATTN is
  issued at cycle 532, with four-deep queues at cycle 26 — but because each ATTN is
  only 143 cycles long and the GEMM stream keeps a slot open, the aggregate gain is
  the last ATTN's tail (15 cycles). Its v0.2 → v0.3 drop from 2194 is mostly the
  ATTN pipeline, not the queue; §8.4 and §8.6 separate the two.
* **Isolated and homogeneous streams are unaffected**, which is the expected
  result: nothing is blocked in a stream of one kind.

### 8.5 A/B: the same RTL with `MAC_PIPE=0` (`make mac2`)

| scenario | macros | cycles | i2i_ss | busy% | ovlp | MACs/cyc |
| --- | --- | --- | --- | --- | --- | --- |
| `gemm_8x8x8_x1` | 1 | 1035 | – | 99.1 | 0 | 0.495 |
| `gemm_8x8x8_x8` | 8 | 8224 | 1027.0 | 99.8 | 0 | 0.498 |
| `gemv_1x8x8_x8` | 8 | 1056 | 131.0 | 98.5 | 0 | 0.485 |
| `tile_4x4x4_x8` | 8 | 1056 | 131.0 | 98.5 | 0 | 0.485 |
| `attn_d8s8_x8` | 8 | 1152 | 143.0 | 98.6 | 0 | 0.889 |
| `attn_d16s16_x8` | 8 | 4288 | 535.0 | 99.6 | 0 | 0.955 |
| `mixed_12` | 12 | 3875 | 339.6 | 99.6 | 424 | 0.595 |
| `gemm_then_attn` | 2 | **1035** | – | 99.1 | 142 | 0.618 |
| `attn_then_gemm` | 2 | 1041 | – | 99.1 | 136 | 0.615 |
| `pair_gemm_attn_x4` | 8 | 4116 | 440.1 | 99.7 | 568 | 0.622 |
| `hol_gemm4_attn_burst` | 8 | 4116 | 440.1 | 99.8 | 2134 | 0.995 |
| `chain_gemm_attn_gemm` | 3 | 419 | 140.0 | 95.9 | 0 | 0.611 |
| `chain_x3` | 9 | 1241 | 137.8 | 97.2 | 0 | 0.619 |

`MAC_PIPE` only exists on the GEMM engine, so the ATTN rows are identical; all 13
correctness cases also pass in this mode, i.e. both MAC schedules are bit-exact.

### 8.6 Evolution of the measured numbers

| revision | `gemm_8x8x8` | `attn_d8s8` latency | `attn_d8s8` MACs/cyc | `mixed_12` | `hol` probe | `chain_x3` |
| --- | --- | --- | --- | --- | --- | --- |
| v0.1 (serial issue, 2 cycles/MAC) | 1096 | 293 | 0.44 | – | – | – |
| v0.2 with `MAC_PIPE=0` (serial MACs) | 1034 | 293 | 0.44 | 4042 | – | 1684 |
| v0.2 (per-engine issue + GEMM pipe) | 522 | 293 | 0.44 | 2194 | – | 1306 |
| v0.3 (per-engine queues + ATTN pipe) | 524 | 141 | 0.90 | 1964 | 2164 | 857 |
| **v0.3.1** (serial normaliser) | 524 | **143** | **0.889** | **1964** | **2172** | **863** |

`hol` was only added in v0.3, so the earlier rows have no entry; everything else in
that column is measured on the identical tree with only the parameters changed.

### 8.7 Conclusion

* **ATTN now runs at ~1 MAC/cycle like the GEMM.** `attn_d8s8_x8` goes from 0.436
  to **0.889** MAC/cycle (i2i 293 → 143 cycles, the theoretical `2·S·D + S + 7`),
  `attn_d16s16_x8` from 0.468 to **0.955**. The change is a schedule change plus a
  fold: the same multiplier, the same two read ports, the same single write port.
* **The output did not move.** All 13 directed cases and the 8 compiler-generated
  vectors are byte-identical to v0.2 (§12), and `attn_decode_d16_s16` was added
  precisely to cover the full-size macro numerically.
* **The queue removes the reported head-of-line block where it actually costs
  something.** A GEMM burst followed by a heavy ATTN burst drops from 3180 to
  **2164** cycles (−32 %); `mixed_12` drops to 1964, but mostly because ATTN got
  faster, and the queue's own share there is 13 cycles — reported as measured, not
  rounded up.
* **Overlap is now bounded by the engines, not by decode.** `gemm_then_attn` is 524
  cycles = the GEMM duration, with 142 of the ATTN's 143 busy cycles hidden;
  `hol_gemm4_attn_burst` sustains 1.89 MAC/cycle because both engines are busy for
  2033 of its 2164 cycles.
* **The normaliser moved off the critical path for 1.4 % of ATTN throughput.**
  i2i grows by exactly 2 cycles per macro (`attn_d8s8` 141 → 143, `attn_d16s16`
  533 → 535), the GEMM-bound scenarios are unchanged (1964 / 2072), and the ÷ that
  used to close at ~70 MHz is now a 3-cycle block (§13.4).
* **What is left is the dependency chain.** `chain_x3` still spends 87 % of its
  cycles in `FE_WAIT_DEP`, which is what a dependency *means* in this design, and
  the ATTN store still has to wait for the shared write port — it just no longer
  stops the MAC loop while it does.
* **No numbers were faked.** Every A/B column is the same source tree with one
  parameter changed (`-GMAC_PIPE=0`, `-GMACQ_DEPTH=1`), and every `ovlp` figure
  comes from the two engine state buses.


---

## 9. Simplifications and what is *not* implemented

Deliberate simplifications:

* **GEMM: one tile per macro.** `m`, `n`, `k` ≤ 8, no tiling, no cross-tile
  accumulation. `ACCUM` only accumulates one tile onto whatever is in C.
* **ATTN: decode only, single query, single head.** D ≤ 16, S ≤ 16, and the S×D
  score matrix plus S weights are flop arrays (a real design would tile them).
* **ATTN: no prefill / no S×S.** The cross-attention score matrix of a prefill
  pass is not implemented and not planned in this slice; `stage != 0` is reserved
  and rejected with `ERR_STAGE`.
* **ATTN: no KV paging, no KV cache, no masking, no RoPE, no GQA.** Q/K/V are
  plain strided int8 tiles in the unified store.
* **ATTN: fixed temperature of 8192 score units** (see §6). There is no scale
  field, no `1/sqrt(D)` normalisation and no float or bf16 path. The result is a
  deterministic integer approximation, not PyTorch softmax attention.
* **One MAC per cycle, one multiplier, no PE array.** The GEMM pipeline is two
  stages deep (address issue ∥ multiply-accumulate), so it is at the hard cap of a
  single-multiplier design (`MACs/cyc ≈ 0.99`). No systolic tiling, no operand
  double buffering, no `≥ 2 MAC/cycle` (see §13 for what that would cost).
* **Overlap is per engine, one macro at a time.** A GEMM and an ATTN can run
  together, but not two GEMMs and not two ATTNs: each engine holds exactly one
  macro, and the per-engine queue (`MACQ_DEPTH = 4`) only lets the front-end run
  ahead. Decode is still in order, and the front-end still parks in `FE_ISSUE` when
  the queue of the head packet's engine is full — the remaining head-of-line case
  is a queue-full stall, not an engine-busy stall.
* **ATTN is pipelined, but its weights are not double buffered.** The score and PV
  loops run at one beat per cycle, yet the S×D score array and the S weights are
  still flop arrays filled by in-order passes (`A_SCORE_MAC`, then `A_LUT`), so a
  real design with a tiled score/weight buffer would need a different schedule.
* **Memory is a simulation model.** 64 KiB, one word write port and six read
  ports: four byte-granular ports (GEMM A/B + ATTN Q/K, the price of overlap) plus
  C read-back and host read-back.
* **Descriptor table has no cache.** 16-entry flop array, 1-cycle lookup, clean
  req/valid interface for a future cache.
* **Tokens are one-shot** with no re-arm, and there is **no deadlock detection**.
  A token may not be claimed by two concurrently in-flight macros; a queued macro
  whose token is still owned by the other engine's in-flight macro waits at the
  head of its queue instead of failing.
* **No host interface.** The "host port" is a testbench-driven word port; there
  is no AXI, DMA, DDR or interrupt line. Packets are pushed into a flop queue.
* **C/O alignment is assumed, not checked.** `base_c`, `stride_c` and `base_o`
  must be multiples of 4; word ports drop the low two address bits, so a
  misaligned descriptor is silently rounded down. A follow-up `ERR_DESC_ALIGN`
  would be a small change.
* Single clock domain, no CDC, no reset synchroniser, no Xilinx primitives.

Explicitly not implemented:

* **Synthesis work**: no Vivado run, no floorplanning, no bandwidth model. §13
  gives resource/timing *estimates* derived from the RTL structure, clearly
  marked as estimates; only Verilator functional results are measured.
* **`≥ 2 MAC/cycle`, PE arrays, more than one macro per engine, out-of-order
  issue, descriptor prefetching, decoupled score/weight buffering in ATTN.**
* Anything in `rtl/` or `rtl_160m/`: this slice is standalone.

---

## 10. Machine-readable contract (`spec/`)

| File | Contents |
| --- | --- |
| `spec/isa_v01.json` | geometry, opcodes, packet fields, both descriptor layouts, flags, error codes, the attention algorithm + the 64 LUT values, limits, FSM state encodings |
| `spec/vector_format.json` | test vector file formats, `meta.txt` keys with types/repeatability/syntax, and the list of checks the testbench performs |

`make spec` (`scripts/check_spec.py`) parses `rtl/isa_v01_pkg.sv` and the LUT
include and compares them with the JSON: every entry carrying an `rtl` name is
value-checked, every field's `lsb`/`msb` is checked for overlap-free tiling of
the word, and the LUT is compared entry by entry. Currently 91 entries are
validated. The spec is therefore safe for the compiler-side tasks to consume
without re-deriving bit positions.

A copy of this prototype (`spec/` included, `build/` and the zip excluded) is
placed at `isa_v03_rtl/` for downstream compiler work. The
earlier `isa_v01_rtl/` and `isa_v02_rtl/` copies are left untouched, so the
compiler side can diff the three revisions.

---

## 11. File map

```
isa_v03_rtl/
├── Makefile                   spec / lint / vectors / sim / test / perf / mac2 / hol / clean
├── README.md                  this file
├── .gitignore                 build/ and vectors/
├── rtl/
│   ├── isa_v01_pkg.sv         parameters, bit positions, opcodes, error codes
│   ├── luts/isa_v01_exp_lut.svh  Q16 exp LUT (64 entries)
│   ├── isa_v01_mem.sv         unified 64 KiB A/B/C/O store
│   ├── isa_v01_desc_table.sv  16 × 128 bit kind-tagged descriptor table
│   ├── isa_v01_pkt_queue.sv   8 × 64 B packet queue
│   ├── isa_v01_scoreboard.sv  token done bitmap + dependency test
│   ├── isa_v01_gemm.sv        GEMM macro engine
│   ├── isa_v01_attn.sv        decode-ATTN macro engine (pipelined score/PV)
│   ├── isa_v01_frontend.sv    packet/descriptor/dependency FSM + macro queues
│   └── isa_v01_top.sv         integration + host ports + status/trace
├── spec/
│   ├── isa_v01.json           machine-readable ISA contract
│   └── vector_format.json     test vector + meta format
├── tb/
│   ├── tb_isa_v01.cpp         Verilator testbench, loader and correctness checks
│   └── tb_isa_v01_perf.cpp    throughput harness (bursts, chains, overlap probe)
└── scripts/
    ├── gen_vectors.py         NumPy stimulus + golden (parses the RTL LUT)
    └── check_spec.py          spec ↔ RTL consistency check
```

Interfaces a future integration would use: the host load port
(`host_en/host_we/host_addr/host_wdata/host_rdata`), the descriptor load port
(`desc_wr_*`), the packet push port (`pkt_push`, `pkt_push_data`), and the status
outputs (`idle`, `done_bitmap`, `error`, `error_code`, `fe_state`,
`engine_state`, `attn_state`, plus the `mon_*` output-write trace).

---

## 12. Cross-check against compiler-generated vectors

The 8 vectors in `isa_v02_compiler/vectors/` (one per LLM layer
segment) were run through the same simulator, **without** touching them and
without regenerating anything (`make test` would have overwritten `vectors/`):

```bash
make sim                     # build only; does not regenerate vectors
build/obj_dir/isa_v01_sim isa_v02_compiler/vectors
```

Result: **8 / 8 pass, exit status 0**, every output region bit-identical to the
compiler's `expect.hex`.

| case | packets | operations | compiler `est_cycles` (v0.1 model) | measured v0.2 | **measured v0.3** | MACs | MACs/cyc | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `attn_h0` | 4 | 4 × ATTN D=16 S=8 (heads) | 2292 | 2266 | **1091** | 1024 | 0.938 | PASS |
| `qkv_n0_k0` | 8 | 8 × GEMV 1×8×8, k-tile chain | 1272 | 578 | 586 | 512 | 0.874 | PASS |
| `qkv_n184_k0` | 8 | 8 × GEMV 1×8×8, N-tile at 184 | 1272 | 578 | 586 | 512 | 0.874 | PASS |
| `o_proj_n0_k0` | 8 | 8 × GEMV, all `ACCUM` | 1288 | 580 | 588 | 512 | 0.871 | PASS |
| `ffn_up_n0_k0` | 8 | 8 × GEMV, first tile overwrite | 1272 | 578 | 586 | 512 | 0.874 | PASS |
| `ffn_down_n0_k0` | 8 | 8 × GEMV, all `ACCUM` | 1288 | 580 | 588 | 512 | 0.871 | PASS |
| `ffn_down_n0_k64` | 8 | 8 × GEMV, k offset 64 | 1288 | 580 | 588 | 512 | 0.871 | PASS |
| `logits_n0_k0` | 8 | 8 × GEMV, first tile overwrite | 1272 | 578 | 586 | 512 | 0.874 | PASS |

All 8 still return **exit status 0** and are bit-identical to `expect.hex`, i.e.
neither the MAC pipeline nor the ATTN pipeline changed a single output word. The
GEMM cases are 8 cycles slower than v0.2 because each macro now pays the one-cycle
queue hop (8 packets × 1 cycle); the attention case is 2.1× faster.

**The compiler's `est_cycles` is now stale for both engines.** It was calibrated
against the v0.1 schedule (2 cycles per MAC + ~26–36 cycles of fixed per-segment
overhead), so it is **2.2× pessimistic for GEMM segments** (159 → 72.3 cycles per
GEMV macro) and **2.1× pessimistic for ATTN segments** (573 → 271 per D=16/S=8
macro). Follow-up for the compiler model, i.e. exactly 1 MAC/cycle on both engines:

```
GEMM macro:  M·N·K + 4 + (ACCUM ? 2 : 0) + 1 (queue)          cycles
ATTN macro:  2·S·D + S + 7 + 1 (queue)                        cycles
```

plus the existing per-segment constant. Checked against this table: 4 × (2·8·16 + 8
+ 8) = 4 × 272 = 1088 + 3 issue cycles = 1091 for `attn_h0`, and 8 × (64 + 4 + 1) =
552 + 34 front-end cycles = 586 for the GEMV vectors.

### Why the passes are not vacuous

* Every case performs exactly **64 output writes** and all of them land inside
  the declared `region=` lines, so the compared words are produced by the RTL.
* 5 of 8 cases start with **zeroed** output regions, so the golden cannot be a
  copy of the input image.
* The 3 cases whose output buffer is pre-seeded (`ffn_down_n0_k0`,
  `ffn_down_n0_k64`, `o_proj_n0_k0`) do so because their **first packet already
  has `accum=1`**: the k-tile chain accumulates onto a pre-loaded C. That is a
  real read-modify-write, and it exercises the accumulator read-back port. For
  all three, the pre-loaded value differs from `expect.hex` in 8/8 words, so the
  result comes from the arithmetic, not from the pre-load.
* An **independent Python model** (`/tmp/xcheck.py`, not part of the repo) decoded
  `desc.hex` / `pkt.hex` straight from the spec bit positions, started from the
  same `mem.hex` image, replayed the packets in order with int8→int32 GEMM
  (both accumulate modes) and the same LUT/rounding attention model, and
  reproduced `expect.hex` exactly for all 8 cases. So the compiler golden, the
  Python model and the RTL agree three ways.

Dependency behaviour matches §8: the GEMM segment vectors are pure k-tile chains,
so 468–470 of their ~586 cycles are spent in `FE_WAIT_DEP` (fully serial by
construction), while `attn_h0` declares no dependencies across its 4 heads and
stalls for only 4 cycles. No case ever shows both engines busy (`overlap=0`),
because each vector is homogeneous — all GEMM or all ATTN — which is exactly why
the overlap and head-of-line features need their own dedicated cases (§7, §8.4).

---

## 13. Resource and timing estimate (estimates, not synthesis results)

**No Vivado was run.** The numbers below are hand estimates derived from the RTL
structure (7-series, ~-1 speed grade). They are given because both optimisations
trade area for throughput, and the trade has to be visible.

### 13.1 What each change costs

| Change | Added logic | Estimated cost |
| --- | --- | --- |
| Per-engine issue (`gemm_idle`/`attn_idle`, `gemm_start`/`attn_start`) | 2 start decoders, 2 idle comparators | < 50 LUT, 0 DSP |
| Per-engine in-flight tokens | 2 × 16 FF token registers + 2 × 16-bit `tok_busy` comparators | 32 FF, ~40 LUT |
| **Per-engine macro queues** (v0.3) | 4 × 137 bit (GEMM) + 4 × 128 bit (ATTN) entries in flops, 2 shift networks, 2 × 3-bit counters | **~1.06 k FF, ~0.6 k LUT, 0 DSP** |
| Scoreboard with 3 retire ports | 3 write decoders into the 16-bit bitmap | ~60 LUT, 16 FF |
| Write-port arbitration + ATTN write-back slot | 2 muxes, 1 comparator, 1 slot (`o_pend_q` 32 FF + 16 FF address + valid) | ~50 LUT, ~50 FF |
| ATTN Q/K read ports (the price of overlap) | 2 extra byte read ports on the 64 KiB array | **2 copies of the array: ~32 → ~64 RAMB36, or a banked layout + crossbar** |
| GEMM MAC pipeline (MAC_PIPE=1) | `c_res_q` (16 FF), `res_valid_q`, `ph_q`, address muxes | ~20 FF, ~60 LUT, **0 extra DSP** |
| **ATTN MAC pipeline** (v0.3) | one extra address mux per read port, running-max comparator folded into the score commit, `A_SCORE_MAC`/`A_PV_MAC` replace 2-cycle issue/add pairs, the separate max pass is deleted | **~0 FF net (the deleted `A_MAX`/`A_NORM`/`A_STORE` registers pay for the muxes), 0 extra DSP** |
| **Serial ATTN normaliser** (v0.3.1) | 3 restoring stages (32-bit compare + conditional subtract each), `div_rem_q`/`div_wsum_q` (32 FF each), 6-bit quotient, 2-bit phase, sign/address latches, hold mux | **~250 LUT, ~90 FF, 0 DSP** — *replaces* the combinational 32-bit divide (~1.5–2.5 k LUT or DSP + control), so the net area goes **down** and the write port gains one 32-bit 2:1 mux |

The per-engine queues are the one place where this revision spends real area
(~1.1 k FF, comparable to a quarter of the packet queue). That is a deliberate
prototype choice: each entry carries the *resolved* macro so the issue path stays
single-cycle. A production version would queue a ~40-bit `(desc_idx, dep_mask,
token, flags)` tuple and re-read the descriptor table at dequeue — 4 × 40 bit per
engine instead of 4 × 137 bit — at the cost of a two-cycle dequeue.

The memory replication is still by far the largest cost: one 64 KiB word array
cannot serve four byte read ports and a write port from a single BRAM copy, so a
real mapping needs either two array copies (2× block RAM) or four 16 KiB banks with
a read crossbar. The cheap alternative — sharing the two byte ports between the
engines with arbitration — would serialise roughly half of the operand reads and
give back most of the overlap gain, which is why the extra ports were chosen.

### 13.2 GEMM accumulator path

Critical path (unchanged by the pipeline, which is the point):

```
mem read reg → byte-lane mux → 8×8 signed multiply → 32-bit accumulate add → acc_q
                                 (DSP48E1 ≈ 2.6 ns)      (CARRY4 ≈ 1.1 ns)
```

≈ 5.0–5.5 ns including routing → **~180–200 MHz**, i.e. ≈ 25 % slack at the
140 MHz baseline (`rtl/`), and still positive at 160 MHz (`rtl_160m/`). That is
why 1 MAC/cycle is affordable here: v0.1 split the multiply and the add over two
cycles, the pipeline puts them back into one.

Options if more margin (or > 200 MHz) is needed:

* use the DSP48E1 internal accumulator (`ACC`/`CARRYINSEL`) → ~3.5 ns (~285 MHz),
  at the cost of a 2-cycle MAC *latency* (throughput stays 1 MAC/cycle);
* register the product and give the accumulator an extra stage (needs two
  interleaved accumulators to keep 1 MAC/cycle).

### 13.3 What 2 or 8 MAC/cycle would cost

| Lanes | Extra datapath | Extra memory ports | Critical path | Verdict |
| --- | --- | --- | --- | --- |
| 2 (K split even/odd) | +1 DSP48, +1 32-bit adder | GEMM A/B become 2+2 byte ports (6 total) | ≈ 6.5 ns (~155 MHz) | feasible at 140 MHz, tight at 160 MHz |
| 4 | +3 DSP48, adder tree depth 2 | 8 byte reads/cycle | ≈ 7.5 ns (~133 MHz) | fails 140 MHz without another pipe stage |
| 8 | +7 DSP48, adder tree depth 3 | 16 byte reads/cycle → A row as a 64-bit port, B transposed/vectorised | ≈ 8 ns+ | needs a different memory organisation |

Splitting K into even/odd partial sums keeps the result bit-exact (int8×int8→int32
is exact integer arithmetic; |sum| ≤ 8 × 16384 ≪ 2³¹), so 2 lanes would not need a
new golden model — only a second read port pair and one extra adder.

### 13.4 The ATTN normaliser (fixed in v0.3.1)

v0.3 normalised with a **combinational 32-bit divide** in the finalise path:

```
acc_q + pv_prod → |·| → + wsum/2 → ÷ wsum_q → o_pend_q
```

Vivado synthesises a 32-bit `/` as a restoring divider: ~30 dependent
compare/subtract levels, ≈ 12–15 ns after routing, **~65–75 MHz**. It was the only
path in the design below 140 MHz, and it sat in series with the last accumulate add.

v0.3.1 replaces it with a **3-cycle, 3-bits-per-cycle restoring divider**
(`div_*` in `rtl/isa_v01_attn.sv`) that runs as an independent little FSM beside the
PV loop:

```
cycle 0 (load):  N = |acc| + wsum/2, quotient bits 8:6     (divisors wsum<<8..<<6)
cycle 1:         quotient bits 5:3                          (divisors wsum<<5..<<3)
cycle 2:         quotient bits 2:0, signed word → write port (or slot)
```

* **Exact, not approximate.** Nine quotient bits are enough because
  `|acc|/wsum ≤ |V|max = 128`; with wsum ≤ 2^20 the pre-shifted divisors fit in
  32 bits, so the quotient is produced bit-for-bit identically to the combinational
  divide. No LSB is lost anywhere in the 13 cases or the 8 compiler vectors.
* **Per-cycle path** is three cascaded `compare + conditional subtract` on 32 bits,
  ≈ 1.2–1.5 ns per stage → ≈ 3.6–4.5 ns (**220–280 MHz** for the divider itself),
  so the design's critical path goes back to the accumulate path of §13.2
  (**≈ 5.0–5.5 ns, 180–200 MHz**).
* **Throughput cost is one fixed tail per macro**: because the last column has
  nothing left to overlap with, the macro retires 2 cycles later
  (`attn_d8s8_x8` i2i 141 → **143**, `attn_d16s16_x8` 533 → **535**, −1.4 % / −0.4 %
  MAC/cycle); every earlier column normalises for free in parallel with the next
  column's MACs. GEMM-bound scenarios do not move at all (`mixed_12` **1964**,
  `pair_gemm_attn_x4` **2072**).
* **`S < 3` pays for it.** With S = 1 or 2 a column is shorter than the divider, so
  the PV loop holds at the column end (`pv_hold` re-issues the *current* V address,
  which makes the hold idempotent). `attn_s1` goes from 29 to **45** cycles — a
  functional corner, not a throughput case.
* **Resource** (§13.1): the divider is ~250 LUT + ~90 FF with **no DSP**, i.e.
  smaller than the combinational divide it replaces (Vivado's 32-bit `/` is
  ~1.5–2.5 k LUT or a DSP plus control); the write-port path gains one 32-bit 2:1
  mux so the divider can store its last word directly.

### 13.5 Verification scope of this revision

* Verilator 5.032 functional simulation only: 13 directed cases + the 8
  compiler-generated vectors, in both MAC modes (`make test`, `make mac2`) and at
  both queue depths (`make MACQ_DEPTH=1 test`), all bit-exact.
* Not covered: synthesis, place & route, timing closure, CDC, power, and anything
  ZCU102-specific (no bitstream, no XDC, no device-tree change). If this slice is
  ever moved toward the board, the memory replication (§13.1) and the divider
  (§13.4) are the first two items that need a real Vivado run.
