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
| A packet really blocks on its dependency mask | front-end parked in `FE_WAIT_DEP` for 1087 cycles while token 1 was outstanding |
| Completion notification really works | token 1 retires at cycle 1096, token 2 at 2188 |
| A never-satisfied dependency never issues | packet waiting on token 7 never writes memory, never retires, core never idles |
| Out-of-bounds descriptors are rejected | `error=1`, `error_code=6`, 0 writes, core halts |
| Fused decode attention is bit-exact vs its own fixed-point model | O compared word by word with a golden that parses the RTL LUT literals |
| ATTN honours the scoreboard in both directions | `attn_dep_chain`: GEMM token → ATTN issue → ATTN token wakes a downstream GEMM |
| ATTN descriptor bounds are enforced | `attn_oob`: `error=1`, `error_code=6`, 0 writes, halt |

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
| `rtl/isa_v01_mem.sv` | 64 KiB unified store. 1 word write port, 2 byte read ports (1-cycle latency), 2 word read ports (C read-back, host read-back) |
| `rtl/isa_v01_desc_table.sv` | 16 × 128 bit descriptors, preloaded by the testbench, 1-cycle `rd_en`/`rd_valid` lookup |
| `rtl/isa_v01_pkt_queue.sv` | 8 × 64 B packet queue in flops, push/pop, combinational head |
| `rtl/isa_v01_scoreboard.sv` | 16-bit `done` bitmap; `dep_met = (done & dep_mask) == dep_mask` |
| `rtl/isa_v01_gemm.sv` | GEMM macro: `G_ISSUE → G_ADD → G_STORE` per output element, K-inner loop, optional C read-back |
| `rtl/isa_v01_attn.sv` | Decode-ATTN macro: scores → max → LUT weights → PV → normalise → store, all in registers |
| `rtl/isa_v01_frontend.sv` | Packet FSM: decode → descriptor → validity/kind/bounds checks → dependency wait → issue; runs ahead of the engines |
| `rtl/isa_v01_top.sv` | Wiring, memory-port merging, host muxing, `idle`/`busy`, error/status, verification trace |

Key design decisions:

* **The front-end runs ahead of the engines.** After issuing a macro it returns
  to `FE_IDLE` and immediately decodes the next packet, performs the descriptor
  lookup, and parks in `FE_WAIT_DEP` if the dependency mask is not satisfied.
  Without this, "the second packet waits" would only be a side effect of
  sequential execution, not a property of the scoreboard.
* **Descriptor access is a request/response pair** (`rd_en` / `rd_valid` +
  `rd_data`, one cycle of latency) so a descriptor cache can later sit between
  the front-end and the table without changing the FSM.
* **One engine at a time.** The front-end only issues when both engines are idle,
  so the A/B read ports and the single write port are merged with priority muxes
  instead of being arbitrated.
* **Write and issue are same-edge.** `pkt_pop` and `engine_start` are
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
make test     # spec + lint + vectors + Verilator build + all 10 cases
make run      # same, with per-case cycle traces
make perf     # steady-state throughput measurement (separate binary, no checks)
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
| `gemm_8x8x8` | GEMM 8×8×8 | full GEMM vs golden, token 1 set | 1096 |
| `gemv_1x8x8` | GEMM 1×8×8 | GEMV semantics through the same macro | 144 |
| `dependency_2pkt` | GEMM ×2 | blocking + completion ordering across two packets | 2188 |
| `dep_unsatisfied` | GEMM ×3 | a never-satisfied dependency never issues or retires | 8000 (budget) |
| `oob_desc` | GEMM | `base_c + extent` past the store → `ERR_DESC_OOB`, no writes, halt | 5 |
| `accum_4x4x4` | GEMM 4×4×4 ×2 | smaller tile + `ACCUM` (C = A₀B₀ + A₁B₁) | 332 |
| `attn_decode_d8_s8` | ATTN D=8 S=8 | fused attention vs bit-exact fixed-point golden, padded K/V strides | 299 |
| `attn_s1` | ATTN D=8 S=1 | S=1 boundary: O must equal V[0] exactly | 61 |
| `attn_dep_chain` | GEMM → ATTN → GEMM | ATTN waits on a GEMM token, its token wakes a downstream GEMM | 595 |
| `attn_oob` | ATTN D=8 S=8 | O extent past the store → `ERR_DESC_OOB`, 0 writes, halt | 5 |

Beyond comparing numbers, every case also checks:

* `error`, `error_code`, `done_bitmap`, `idle` and the final front-end state
  against `meta.txt`;
* every write lands inside a declared expected region (no stray writes);
* no write happens after `idle`;
* for each `watch` constraint: zero writes into the watched region before its
  dependency token retired, and the dependent token completes strictly later;
* `forbid_region` entries received no writes at all;
* at least `min_dep_stall` cycles were spent in `FE_WAIT_DEP`.

### Observed output

```
[ RUN  ] attn_dep_chain
    region 0x5000: token 1 @cycle 152, token 2 @cycle 447, dep_stall=434
    region 0x3000: token 2 @cycle 447, token 3 @cycle 595, dep_stall=434
[PASS ] attn_dep_chain  cycles=595
...
10 case(s), 0 failure(s)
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

All mutations were reverted; the recorded results are from the restored tree.

---

## 8. Cycle model and measured throughput (`make perf`)

The macro engines are unpipelined on purpose (control-plane prototype):

* **GEMM**: per output element `2K + 1` cycles (`2K + 3` with `ACCUM`), so an
  8×8×8 tile is 64 × 17 ≈ 1088 cycles plus a small drain → **~0.47 MAC/cycle**.
* **ATTN**: `S·(2D+2)` for scores/max/LUT + `D·(2S+2)` for PV/normalise/store,
  so D=S=8 is ≈ 288 + 11 = **299 cycles**; D=8, S=1 is 61 cycles.

Single-macro latency is therefore **not** a throughput figure. `make perf` measures
the steady state instead: it streams packets into the queue as the run proceeds
(so the stream never starves) and counts cycles from the status ports only. The
microarchitecture is not modified and no counters are added to the RTL.

### 8.1 What is measured

| Column | Meaning |
| --- | --- |
| `i2i_ss` | steady-state issue-to-issue: `(last_issue − first_issue) / (macros − 1)` |
| `busy%` | cycles with at least one engine non-idle |
| `ovlp` | cycles with GEMM **and** ATTN busy in the same cycle |
| `fe%idle` | cycles the front-end sat in `FE_IDLE` (nothing left to decode) |
| `fe%deps` | cycles stalled in `FE_WAIT_DEP` (dependency not satisfied) |
| `fe%star` | cycles parked in `FE_ISSUE` — packet decoded, descriptor resolved, waiting for an engine |
| `macros/cyc`, `MACs/cyc` | macro and MAC throughput (ATTN counts `2·S·D` MACs) |

A macro's *issue* is the rising edge of its engine leaving `IDLE`; its *retire*
is the falling edge. `bubble` is the gap between one macro's retire and the next
macro's issue.

### 8.2 Measured results

Verilator 5.032, `make perf`, cycle-accurate, no timing annotation:

| scenario | macros | cycles | i2i_ss | busy% | ovlp | fe%idle | fe%deps | fe%star | MACs/cyc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemm_8x8x8_x1` (isolated) | 1 | 1097 | – | 99.3 | 0 | 99.5 | 0.1 | 0.1 | 0.467 |
| `gemm_8x8x8_x8` | 8 | 8727 | **1090.0** | 99.8 | 0 | 12.6 | 0.1 | 87.0 | **0.469** |
| `gemv_1x8x8_x8` | 8 | 1111 | 138.0 | 98.7 | 0 | 13.2 | 0.7 | 83.9 | 0.461 |
| `tile_4x4x4_x8` | 8 | 1175 | 146.0 | 98.7 | 0 | 13.2 | 0.7 | 84.1 | 0.436 |
| `attn_d8s8_x8` | 8 | 2351 | 293.0 | 99.4 | 0 | 12.9 | 0.3 | 85.8 | 0.436 |
| `attn_d16s16_x8` | 8 | 8751 | 1093.0 | 99.8 | 0 | 12.6 | 0.1 | 87.0 | 0.468 |
| `mixed_12` (independent mix) | 12 | 5008 | 428.0 | 99.6 | 0 | 6.1 | 0.2 | 92.9 | 0.460 |
| `gemm_then_attn` (overlap probe) | 2 | 1390 | 1090.0 | 99.4 | 0 | 21.3 | 0.1 | 78.1 | 0.460 |
| `chain_gemm_attn_gemm` | 3 | 596 | 221.5 | 97.7 | 0 | 25.2 | 72.8 | 0.5 | 0.430 |
| `chain_x3` | 9 | 1774 | 202.6 | 98.4 | 0 | 8.8 | 73.4 | 16.3 | 0.433 |

Per-macro detail (`make perf` with `-v`) shows the launch bubble directly:

```
gemm_8x8x8_x8   idx  kind  issue   dur  bubble
                 0   GEMM      7  1089       1
                 1   GEMM   1097  1089       1      -> issue-to-issue 1090
                 ...
gemm_then_attn   0   GEMM      7  1089       1
                 1   ATTN   1097   292       -      -> total 1390
```

### 8.3 Conclusion: the design does not overlap, and the isolated number is the cell limit

* **Back-to-back issue works at the control level.** The launch bubble is
  **1 cycle**: the front-end already holds the next decoded packet and its
  descriptor when the running macro retires (`fe%star` is 84–93 %, i.e. the
  control path is idle-waiting on the engine, not the bottleneck). The
  front-end→descriptor→scoreboard chain costs one cycle per macro, not the
  `FE_IDLE`→`FE_DECODE`→`FE_DESC`→`FE_WAIT_DEP` walk.
* **Nothing overlaps.** `ovlp = 0` in every scenario, including
  `gemm_then_attn`, where the two macros use *different* engines. The cause is
  in the issue policy, not in the engines: `isa_v01_top` drives
  `engine_idle = (gemm idle) AND (attn idle)`, so a macro cannot start until the
  previous one has fully drained, whichever engine it used.
* **Consequence for throughput.** `gemm_then_attn` takes 1390 cycles; with
  per-engine issue gating it would take ≈ max(1089, 292) ≈ 1100, so **≈ 290
  cycles (21 %) are lost** to serialisation. `mixed_12` pays the same tax: its
  total is the plain sum of the member macros.
* **So the 1096-cycle figure is honest but non-scalable.** For a homogeneous
  stream the isolated latency (1097 cycles) is within **0.6 %** of the burst
  average (8727 / 8 = 1090.9 cycles per macro), because there is nothing to
  overlap in the first place. It is a valid *cell* throughput (≈ 0.47 MAC/cycle against a hard cap of
  0.5 for one multiplier doing one MAC every two cycles), but it cannot be scaled
  by issuing more packets: extra in-flight macros buy exactly zero throughput
  today.
* The dependency chain is strictly additive on top of that: `chain_x3` spends
  73 % of its cycles in `FE_WAIT_DEP`, so chained macros pay
  `Σ duration` plus the stall bookkeeping.

**This is reported as-is; the RTL was not changed to fake pipelining.** What a
real design would need is listed in §9.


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
* **One MAC, unpipelined.** No PE array, no systolic tiling, no double buffering.
  Measured consequence (§8.3): the design is a hard 0.44–0.47 MAC/cycle cell, and
  throughput does not improve with more in-flight packets.
* **No engine overlap.** `engine_idle` requires *both* engines idle, so a GEMM
  and an ATTN never run concurrently even though they are separate datapaths
  (`ovlp = 0` in every measurement). Fixing it needs per-engine idle gating plus
  per-engine tracking of the in-flight token, which the front-end does not do.
* **No intra-engine pipelining.** Issue→issue for one macro is its full duration
  plus one bubble; there is no overlap of the K loop with the C store of the
  previous element, and no operand double buffering.
* **Memory is a simulation model.** 64 KiB, one word write port and four read
  ports including two byte-granular ports with byte-lane muxing.
* **Descriptor table has no cache.** 16-entry flop array, 1-cycle lookup, clean
  req/valid interface for a future cache.
* **Tokens are one-shot** with no re-arm, and there is **no deadlock detection**.
* **No host interface.** The "host port" is a testbench-driven word port; there
  is no AXI, DMA, DDR or interrupt line. Packets are pushed into a flop queue.
* **C/O alignment is assumed, not checked.** `base_c`, `stride_c` and `base_o`
  must be multiples of 4; word ports drop the low two address bits, so a
  misaligned descriptor is silently rounded down. A follow-up `ERR_DESC_ALIGN`
  would be a small change.
* Single clock domain, no CDC, no reset synchroniser, no Xilinx primitives.

Explicitly not implemented:

* **Performance work**: no pipelining, no bandwidth modelling, no floorplanning.
  **No Vivado was run**, so there are no area/Fmax/power numbers; only Verilator
  functional results are reported.
* **Multi-engine overlap, out-of-order issue, descriptor prefetching.**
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

This prototype lives in-tree at `isa_v01_rtl/` (including `spec/` and the
generated `vectors/`); the compiler prototype consumes the same contract through
its read-only copy in `isa_v01_compiler/spec/isa_v01.json`.

---

## 11. File map

```
isa_v01_rtl/
├── Makefile                   spec / lint / vectors / sim / test / run / clean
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
