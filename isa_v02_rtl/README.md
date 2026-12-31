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

**Revision note (v0.2 prototype).** The v0.1 tree was frozen after it showed that
the design serialised every macro (`ovlp = 0`, 0.47 MAC/cycle). Two measured
optimisations are now in this directory — *file and module names are unchanged*:

* **per-engine issue + per-engine in-flight token tracking** → a GEMM and an ATTN
  macro run concurrently (`gemm_then_attn` 1390 → **1034** cycles at the old MAC
  rate, `ovlp = 292`);
* **MAC pipeline** (`MAC_PIPE=1`, default) → the GEMM issues beat *k+1* while
  accumulating beat *k*: **0.47 → 0.98 MAC/cycle**, `gemm_8x8x8` 1096 → **522**
  cycles, bit-identical results. `MAC_PIPE=0` restores the old schedule so the two
  effects can be measured separately (`make mac2`).

The upstream copy of the same tree is `isa_v02_rtl/`; `rtl/` and `rtl_160m/`
remain untouched.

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
| A packet really blocks on its dependency mask | front-end parked in `FE_WAIT_DEP` for 514 cycles while token 1 was outstanding |
| Completion notification really works | token 1 retires at cycle 521, token 2 at 1039 |
| A never-satisfied dependency never issues | packet waiting on token 7 never writes memory, never retires, core never idles |
| Out-of-bounds descriptors are rejected | `error=1`, `error_code=6`, 0 writes, core halts |
| Fused decode attention is bit-exact vs its own fixed-point model | O compared word by word with a golden that parses the RTL LUT literals |
| ATTN honours the scoreboard in both directions | `attn_dep_chain`: GEMM token → ATTN issue → ATTN token wakes a downstream GEMM |
| ATTN descriptor bounds are enforced | `attn_oob`: `error=1`, `error_code=6`, 0 writes, halt |
| GEMM and ATTN really run concurrently | `overlap_gemm_attn` / `overlap_attn_gemm`: both engines busy for 292 / 286 cycles (`min_overlap=200` in `meta.txt`), both outputs still bit-exact |
| One MAC per cycle is reachable | `gemm_8x8x8_x8`: 0.99 MAC/cycle steady state (was 0.47) |

---

## 2. Architecture

```
tb_isa_v01.cpp (host port / desc load / packet push)
      │
      ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ isa_v01_top                                                              │
│                                                                          │
│  isa_v01_pkt_queue ──► isa_v01_frontend ──┬──► isa_v01_gemm ──┐          │
│   8 × 64 B flops        fetch/decode/     │    int8→int32     │           │
│        ▲                desc/score/issue  │                   ├─► isa_v01_mem
│        │                     │  ▲         └──► isa_v01_attn ──┘    64 KiB  │
│        │                     │  └──────────────┘  fused QK→softmax→PV      │
│        │                     ▼                                           │
│        │              isa_v01_desc_table  (16 × 128 bit, kind-tagged)     │
│        │                     │                                           │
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
| `rtl/isa_v01_attn.sv` | Decode-ATTN macro: scores → max → LUT weights → PV → normalise → store, all in registers; O store waits for the shared write port |
| `rtl/isa_v01_frontend.sv` | Packet FSM: decode → descriptor → validity/kind/bounds checks → dependency wait → per-engine issue; runs ahead of the engines |
| `rtl/isa_v01_top.sv` | Wiring, memory-port assignment, per-engine in-flight tokens, write-port arbitration, `idle`/`busy`, error/status, verification traces |

Key design decisions:

* **The front-end runs ahead of the engines.** After issuing a macro it returns
  to `FE_IDLE` and immediately decodes the next packet, performs the descriptor
  lookup, and parks in `FE_WAIT_DEP` if the dependency mask is not satisfied.
  Without this, "the second packet waits" would only be a side effect of
  sequential execution, not a property of the scoreboard.
* **Descriptor access is a request/response pair** (`rd_en` / `rd_valid` +
  `rd_data`, one cycle of latency) so a descriptor cache can later sit between
  the front-end and the table without changing the FSM.
* **Issue is per engine.** Each of the two engines has its own idle signal and its
  own in-flight completion token register, so an ATTN packet is launched while a
  GEMM is still running (`ovlp = 292` in `gemm_then_attn`). Decode stays in order,
  so a GEMM behind a busy GEMM engine still blocks the queue — no out-of-order
  issue, no reordering hardware.
* **Concurrent macros are given separate read ports.** GEMM owns the A/B byte
  ports, ATTN owns Q/K; the single write port is arbitrated (host → GEMM → ATTN)
  and the ATTN store repeats its `A_STORE` cycle until it is granted. The cost is
  two extra byte read ports (§13).
* **Write and issue are same-edge.** `pkt_pop`, `gemm_start` and `attn_start` are
  combinational functions of the FSM state, so the queue advance and the engine
  launch happen on the clock edge that changes the state.
* **`idle` is exact**: it asserts only after everything retired *and* the
  completion/error-retirement pulse has been absorbed by the scoreboard.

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
cd isa_v01_rtl

make spec     # validate spec/*.json against the RTL constants
make lint     # verilator --lint-only -Wall, no warnings
make test     # spec + lint + vectors + Verilator build + all 12 cases
make run      # same, with per-case cycle traces
make perf     # steady-state throughput measurement (separate binary, no checks)
make mac2     # rebuild and rerun everything with MAC_PIPE=0 (A/B reference)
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
| `gemm_8x8x8` | GEMM 8×8×8 | full GEMM vs golden, token 1 set | 522 |
| `gemv_1x8x8` | GEMM 1×8×8 | GEMV semantics through the same macro | 74 |
| `dependency_2pkt` | GEMM ×2 | blocking + completion ordering across two packets | 1040 |
| `dep_unsatisfied` | GEMM ×3 | a never-satisfied dependency never issues or retires | 8000 (budget) |
| `oob_desc` | GEMM | `base_c + extent` past the store → `ERR_DESC_OOB`, no writes, halt | 5 |
| `accum_4x4x4` | GEMM 4×4×4 ×2 | smaller tile + `ACCUM` (C = A₀B₀ + A₁B₁) | 146 |
| `attn_decode_d8_s8` | ATTN D=8 S=8 | fused attention vs bit-exact fixed-point golden, padded K/V strides | 299 |
| `attn_s1` | ATTN D=8 S=1 | S=1 boundary: O must equal V[0] exactly | 61 |
| `attn_dep_chain` | GEMM → ATTN → GEMM | ATTN waits on a GEMM token, its token wakes a downstream GEMM | 439 |
| `attn_oob` | ATTN D=8 S=8 | O extent past the store → `ERR_DESC_OOB`, 0 writes, halt | 5 |
| `overlap_gemm_attn` | GEMM ∥ ATTN | independent packets: both engines busy together for 292 cycles, both outputs bit-exact | 522 |
| `overlap_attn_gemm` | ATTN ∥ GEMM | same with the short macro issued first (286 overlap cycles) | 528 |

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
    region 0x5000: token 1 @cycle 74, token 2 @cycle 369, dep_stall=356
    region 0x3000: token 2 @cycle 369, token 3 @cycle 439, dep_stall=356
[PASS ] attn_dep_chain  cycles=439
[ RUN  ] overlap_gemm_attn
    overlap: GEMM and ATTN both busy for 292 cycles
[PASS ] overlap_gemm_attn  cycles=522
...
12 case(s), 0 failure(s)
```

Token 1 is the GEMM, token 2 the ATTN, token 3 the downstream GEMM: O is only
written after the GEMM retired, and the last GEMM only after ATTN retired.

### Test strength (mutation checks)

Every numeric and control claim was validated by breaking the RTL on purpose:

| Mutation | Result |
| --- | --- |
| `dep_met = 1'b1` (scoreboard ignores `dep_mask`) | 8 failures: `dep_unsatisfied` writes 64 words into the forbidden region, retires token 3 and idles |
| `oob = 1'b0` (bounds check disabled) | 5 failures: `oob_desc` reports no error, retires the token, writes at `0xff10` |
| ATTN weight forced to `65536` (LUT bypassed) | `attn_decode_d8_s8` and `attn_dep_chain` mismatch on most O words |
| ATTN normalisation truncates instead of rounding | `attn_decode_d8_s8` mismatches by 1 LSB on 2 of 8 words — the golden mirrors the exact rounding rule |
| spec edited (`EXP_SHIFT`, one LUT entry) | `make spec` fails with 2 named errors |
| `can_issue` forced back to "both engines idle" (v0.1 policy) | exactly 2 failures: `overlap_gemm_attn` and `overlap_attn_gemm` report 0 shared cycles and take 815 cycles instead of 522/528 |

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
  final store, drain) → **522 measured**, i.e. 0.98 MAC/cycle.
* **GEMM, MAC_PIPE=0**: identical arithmetic and k order, issue/accumulate
  alternate → `2K` cycles per element, 8×8×8 = **1034 measured**. (v0.1 measured
  1096 for the same tile: it also paid a standalone store cycle per element.)
* **ATTN**: unchanged at `S·(2D+2)` + `D·(2S+2)`; D=S=8 is **299 cycles**,
  D=8/S=1 is 61 cycles. The attention score/PV loops still spend two cycles per
  MAC, which is why ATTN stays at ~0.44 MAC/cycle.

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
| `fe%star` | cycles parked in `FE_ISSUE` — packet decoded, descriptor resolved, waiting for *its* engine |
| `macros/cyc`, `MACs/cyc` | macro and MAC throughput (ATTN counts `2·S·D` MACs) |

A macro's *issue* is the rising edge of its engine leaving `IDLE`; its *retire*
is the falling edge. `gap` (`make perf -v`) is the distance from one macro's
retire to the next macro's issue — negative when the two macros overlap, which is
exactly what the per-engine issue allows.

### 8.3 Measured results, MAC_PIPE=1 (`make perf`)

Verilator 5.032, cycle-accurate, no timing annotation:

| scenario | macros | cycles | i2i_ss | busy% | ovlp | fe%idle | fe%deps | fe%star | MACs/cyc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemm_8x8x8_x1` (isolated) | 1 | 523 | – | 98.5 | 0 | 99.0 | 0.2 | 0.2 | 0.979 |
| `gemm_8x8x8_x8` | 8 | 4135 | **516.0** | 99.6 | 0 | 12.7 | 0.2 | 86.5 | **0.991** |
| `gemv_1x8x8_x8` | 8 | 551 | 68.0 | 97.3 | 0 | 14.0 | 1.5 | 80.2 | 0.929 |
| `tile_4x4x4_x8` | 8 | 551 | 68.0 | 97.3 | 0 | 14.0 | 1.5 | 80.2 | 0.929 |
| `attn_d8s8_x8` | 8 | 2351 | 293.0 | 99.4 | 0 | 12.9 | 0.3 | 85.8 | 0.436 |
| `attn_d16s16_x8` | 8 | 8751 | 1093.0 | 99.8 | 0 | 12.6 | 0.1 | 87.0 | 0.468 |
| `mixed_12` (independent mix) | 12 | 2194 | 172.2 | 99.4 | **643** | 14.0 | 0.6 | 83.9 | 1.050 |
| `gemm_then_attn` (overlap probe) | 2 | **523** | – | 98.5 | **292** | 98.1 | 0.4 | 0.4 | 1.224 |
| `attn_then_gemm` | 2 | 529 | – | 98.5 | **286** | 98.1 | 0.4 | 0.4 | 1.210 |
| `pair_gemm_attn_x4` | 8 | 2071 | 222.0 | 99.5 | **1168** | 25.1 | 0.4 | 73.4 | 1.236 |
| `chain_gemm_attn_gemm` | 3 | 440 | 182.5 | 96.8 | 0 | 16.4 | 80.9 | 0.7 | 0.582 |
| `chain_x3` | 9 | 1306 | 153.9 | 97.9 | 0 | 6.0 | 81.8 | 10.2 | 0.588 |

### 8.4 A/B: the same RTL with `MAC_PIPE=0` (`make mac2`)

| scenario | macros | cycles | i2i_ss | busy% | ovlp | MACs/cyc |
| --- | --- | --- | --- | --- | --- | --- |
| `gemm_8x8x8_x1` | 1 | 1034 | – | 99.2 | 0 | 0.495 |
| `gemm_8x8x8_x8` | 8 | 8223 | 1027.0 | 99.8 | 0 | 0.498 |
| `gemv_1x8x8_x8` | 8 | 1055 | 131.0 | 98.6 | 0 | 0.485 |
| `tile_4x4x4_x8` | 8 | 1055 | 131.0 | 98.6 | 0 | 0.485 |
| `attn_d8s8_x8` | 8 | 2351 | 293.0 | 99.4 | 0 | 0.436 |
| `attn_d16s16_x8` | 8 | 8751 | 1093.0 | 99.8 | 0 | 0.468 |
| `mixed_12` | 12 | 4042 | 340.2 | 99.7 | **708** | 0.570 |
| `gemm_then_attn` | 2 | **1034** | – | 99.2 | **292** | 0.619 |
| `attn_then_gemm` | 2 | 1040 | – | 99.2 | **286** | 0.615 |
| `pair_gemm_attn_x4` | 8 | 4115 | 441.0 | 99.7 | **1168** | 0.622 |
| `chain_gemm_attn_gemm` | 3 | 566 | 214.0 | 97.5 | 0 | 0.452 |
| `chain_x3` | 9 | 1684 | 193.3 | 98.3 | 0 | 0.456 |

The only difference between §8.3 and §8.4 is the parameter, so the two effects
separate cleanly:

| change | `gemm_8x8x8` | `gemm_then_attn` | `ovlp` | MACs/cyc |
| --- | --- | --- | --- | --- |
| v0.1 (no overlap, 2 cycles/MAC) | 1096 | 1390 | 0 | 0.467 |
| + per-engine issue (`MAC_PIPE=0`) | 1034 | **1034** | 292 | 0.495 |
| + MAC pipeline (`MAC_PIPE=1`) | **522** | **523** | 292 | **0.991** |

### 8.5 Conclusion

* **The overlap now happens, and it is worth what it costs.** `gemm_then_attn` is
  523 cycles — exactly the GEMM's own duration — with 292 of the ATTN's 293 busy
  cycles hidden inside it. At the old MAC rate the same statement reads 1390 →
  **1034**, which is the ≈1100 that §8.3 of the v0.1 report predicted from the
  serialisation loss: the ATTN macro (292 cycles) plus 64 cycles of issue/drain
  bubbles disappear.
* **`pair_gemm_attn_x4` shows it in steady state.** 4 GEMMs + 4 ATTN macros cost
  2071 cycles; their durations add up to 4·523 + 4·293 = 3264, so the overlap
  removes **36 %** of the wall-clock time (1168 shared cycles).
* **1 MAC/cycle is reachable with the existing datapath.** `gemm_8x8x8_x8` runs at
  0.991 MAC/cycle (issue-to-issue 516 = 512 MAC cycles + 4). That is a **2.1×**
  throughput gain over v0.1 with the same one multiplier, the same two byte read
  ports and the same single write port; only the schedule changed.
* **ATTN is now the limiter for attention-heavy streams.** Its score/PV loops are
  still two cycles per MAC (0.436 MAC/cycle), so `attn_d16s16_x8` is unchanged at
  8751 cycles. Pipelining those loops is the obvious next step (same trick:
  issue the next Q/K or weight beat while accumulating the current one).
* **Dependencies and in-order issue still cost what they cost.** `chain_x3` spends
  82 % of its cycles in `FE_WAIT_DEP` (a dependency is a hard serialisation), and
  decode is in order, so `mixed_12` still parks 84 % of the time in `FE_ISSUE`
  waiting for the engine its head packet targets. Both are honest limits of this
  design, not measurement artefacts.
* **No numbers were faked.** The v0.1 timing is reproducible from the same source
  tree with `-GMAC_PIPE=0`, and every `ovlp` figure comes from the two engine
  state buses, not from a derived estimate.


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
* **Overlap is per engine, one macro each.** A GEMM and an ATTN can run together,
  but not two GEMMs and not two ATTNs: each engine holds exactly one macro, there
  is no engine-side queue and no out-of-order issue. Decode is in order, so a head
  packet waits for *its* engine even when the other one is free (head-of-line
  blocking on the shared front-end).
* **ATTN is not pipelined.** Its score and PV loops still take two cycles per MAC
  (0.44 MAC/cycle), so it — not the GEMM — is now the throughput limiter for
  attention-heavy streams (§8.5).
* **Memory is a simulation model.** 64 KiB, one word write port and six read
  ports: four byte-granular ports (GEMM A/B + ATTN Q/K, the price of overlap) plus
  C read-back and host read-back.
* **Descriptor table has no cache.** 16-entry flop array, 1-cycle lookup, clean
  req/valid interface for a future cache.
* **Tokens are one-shot** with no re-arm, and there is **no deadlock detection**.
  A token may not be claimed by two concurrently in-flight macros; the front-end
  holds such a packet until the earlier owner retires instead of failing it.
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
* **`≥ 2 MAC/cycle`, PE arrays, multiple macros per engine, out-of-order issue,
  descriptor prefetching, ATTN loop pipelining.**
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
the word, and the LUT is compared entry by entry. Currently 96 entries are
validated. The spec is therefore safe for the compiler-side tasks to consume
without re-deriving bit positions.

A copy of this prototype (`spec/` included, `build/` and the zip excluded) lives
in-tree at `isa_v02_rtl/` for downstream compiler work. The v0.1 copy at
`isa_v01_rtl/` is left untouched, so the compiler side can diff the two
revisions.

---

## 11. File map

```
isa_v01_rtl/
├── Makefile                   spec / lint / vectors / sim / test / perf / mac2 / clean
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
│   ├── isa_v01_attn.sv        decode-ATTN macro engine
│   ├── isa_v01_frontend.sv    packet/descriptor/dependency FSM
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

The 8 vectors in `isa_v02_compiler/vectors/` (one per LLM layer segment) were run
through the same simulator, **without** touching them and without regenerating
anything (`make test` would have overwritten `vectors/`):

```bash
make sim                     # build only; does not regenerate vectors
build/obj_dir/isa_v01_sim isa_v02_compiler/vectors
```

Result: **8 / 8 pass, exit status 0**, every output region bit-identical to the
compiler's `expect.hex`.

| case | packets | operations | compiler `est_cycles` (v0.1 model) | measured v0.2 | MACs | MACs/cyc | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `attn_h0` | 4 | 4 × ATTN D=16 S=8 (heads) | 2292 | 2266 | 1024 | 0.452 | PASS |
| `qkv_n0_k0` | 8 | 8 × GEMV 1×8×8, k-tile chain | 1272 | 578 | 512 | 0.886 | PASS |
| `qkv_n184_k0` | 8 | 8 × GEMV 1×8×8, N-tile at 184 | 1272 | 578 | 512 | 0.886 | PASS |
| `o_proj_n0_k0` | 8 | 8 × GEMV, all `ACCUM` | 1288 | 580 | 512 | 0.883 | PASS |
| `ffn_up_n0_k0` | 8 | 8 × GEMV, first tile overwrite | 1272 | 578 | 512 | 0.886 | PASS |
| `ffn_down_n0_k0` | 8 | 8 × GEMV, all `ACCUM` | 1288 | 580 | 512 | 0.883 | PASS |
| `ffn_down_n0_k64` | 8 | 8 × GEMV, k offset 64 | 1288 | 580 | 512 | 0.883 | PASS |
| `logits_n0_k0` | 8 | 8 × GEMV, first tile overwrite | 1272 | 578 | 512 | 0.886 | PASS |

All 8 still return **exit status 0** and are bit-identical to `expect.hex`, i.e.
the MAC pipeline did not change a single output word.

**The compiler's `est_cycles` is now stale.** It was calibrated against the v0.1
schedule (2 cycles per MAC + ~26–36 cycles of fixed per-segment overhead), so it
is **2.2× pessimistic** for GEMM segments: 159 → 72.3 cycles per GEMV macro. The
ATTN segments are unaffected (the ATTN engine did not change), so `attn_h0` matches
within 26 cycles. Follow-up for the compiler model: per macro
`M·N·K + 4 + (ACCUM ? 2 : 0)` cycles for GEMM, i.e. exactly 1 MAC/cycle, plus the
existing per-segment constant.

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
so 468–470 of their ~580 cycles are spent in `FE_WAIT_DEP` (fully serial by
construction), while `attn_h0` declares no dependencies across its 4 heads and
stalls for only 4 cycles. No case ever shows both engines busy (`overlap=0`),
because each vector is homogeneous — all GEMM or all ATTN — which is exactly why
the overlap feature needs its own dedicated cases (§7).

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
| Scoreboard with 3 retire ports | 3 write decoders into the 16-bit bitmap | ~60 LUT, 16 FF |
| Write-port arbitration + ATTN store stall | 2 muxes, 1 comparator, 1 stall state | ~40 LUT |
| ATTN Q/K read ports (the price of overlap) | 2 extra byte read ports on the 64 KiB array | **2 copies of the array: ~32 → ~64 RAMB36, or a banked layout + crossbar** |
| MAC pipeline (MAC_PIPE=1) | `c_res_q` (16 FF), `res_valid_q`, `ph_q`, address muxes | ~20 FF, ~60 LUT, **0 extra DSP** |

The memory replication is by far the largest cost: one 64 KiB word array cannot
serve four byte read ports and a write port from a single BRAM copy, so a real
mapping needs either two array copies (2× block RAM) or four 16 KiB banks with a
read crossbar. The cheap alternative — sharing the two byte ports between the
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

### 13.4 The one pre-existing timing problem

`isa_v01_attn.sv` normalises with a **combinational 32-bit divide**
(`norm_q = (acc_mag + sum/2) / wsum_q`). That is fine for simulation and is
untouched by this revision, but it is not synthesizable at any useful frequency: it
must become a multi-cycle divide or a reciprocal LUT before a real build. The
estimates in §13.2 therefore cover the GEMM path only.

### 13.5 Verification scope of this revision

* Verilator 5.032 functional simulation only: 12 directed cases + the 8
  compiler-generated vectors, in **both** MAC modes (`make test`,
  `make MAC_PIPE=0 test`), all bit-exact.
* Not covered: synthesis, place & route, timing closure, CDC, power, and anything
  ZCU102-specific (no bitstream, no XDC, no device-tree change). If this slice is
  ever moved toward the board, the memory replication (§13.1) and the divider
  (§13.4) are the first two items that need a real Vivado run.
