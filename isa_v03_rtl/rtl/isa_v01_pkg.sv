`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// ISA v0.1 slice - global parameters and field positions.
//
// Everything that the testbench, the RTL and scripts/gen_vectors.py must agree
// on lives here (or in the README table). Bit positions are LSB indices into
// the little-endian packet / descriptor words.
// -----------------------------------------------------------------------------
`ifndef ISA_V01_PKG_SV
`define ISA_V01_PKG_SV

package isa_v01_pkg;

    // ---------- global geometry -------------------------------------------------
    localparam integer ADDR_W     = 16;                 // byte address width
    localparam integer MEM_BYTES  = 1 << ADDR_W;        // 64 KiB unified A/B/C store
    localparam integer DATA_W     = 32;                 // int32 accumulator / C word

    localparam integer PKT_BYTES  = 64;                 // 64 B control packet
    localparam integer PKT_W      = PKT_BYTES * 8;      // 512
    localparam integer DESC_W     = 128;                // one descriptor table entry

    localparam integer TOK_W      = 16;                 // completion token + dep bitmap

    localparam integer DESC_DEPTH = 16;
    localparam integer DESC_IDX_W = 4;
    localparam integer PKT_DEPTH  = 8;                  // packets resident in the queue
    localparam integer PKT_CNT_W  = 4;
    // Per-engine macro queue between the front-end and the engines. Decode stays
    // in order, but a decoded macro parks in the queue of *its* engine, so a GEMM
    // that is waiting for a busy GEMM engine no longer blocks an ATTN packet that
    // could already run (head-of-line blocking only when this queue is full).
    localparam integer MACQ_DEPTH = 4;

    // Single-tile macro dimensions supported by the v0.1 GEMM engine.
    localparam integer TILE_M     = 8;
    localparam integer TILE_N     = 8;
    localparam integer TILE_K     = 8;

    // Single-query decode attention: D <= 16, S <= 16.
    localparam integer ATTN_D_MAX = 16;
    localparam integer ATTN_S_MAX = 16;

    // Fixed-point softmax: weight = EXP_LUT[min(63, (max_score-score) >> 10)]
    // with EXP_LUT_FRAC fractional bits. See rtl/luts/isa_v01_exp_lut.svh.
    localparam integer EXP_LUT_DEPTH = 64;
    /* verilator lint_off UNUSEDPARAM */  // Q16 scale, documented for the spec
    localparam integer EXP_LUT_FRAC  = 16;
    /* verilator lint_on UNUSEDPARAM */
    localparam integer EXP_SHIFT     = 10;

    // ---------- opcodes ---------------------------------------------------------
    localparam [7:0] OP_NOP   = 8'h00;
    localparam [7:0] OP_GEMM  = 8'h01;
    localparam [7:0] OP_ATTN  = 8'h02;

    // ---------- 64 B packet field positions ------------------------------------
    // byte 0        [7:0]     opcode
    // byte 1        [15:8]    flags
    // byte 2        [23:16]   desc_idx
    // bytes 3-4     [39:24]   dep_mask
    // bytes 5-6     [55:40]   comp_token
    // byte 7        [63:56]   imm0
    // bytes 8-15    [127:64]  imm1
    // bytes 16-63   [511:128] reserved
    localparam integer PKT_OPCODE_LSB     = 0;
    localparam integer PKT_FLAGS_LSB      = 8;
    localparam integer PKT_DESC_IDX_LSB   = 16;
    localparam integer PKT_DEP_MASK_LSB   = 24;
    localparam integer PKT_COMP_TOKEN_LSB = 40;
    // The immediate slots are reserved in v0.1 (no consumer yet); the constants
    // stay here so the layout is documented in one place.
    /* verilator lint_off UNUSEDPARAM */
    localparam integer PKT_IMM0_LSB       = 56;
    localparam integer PKT_IMM1_LSB       = 64;
    /* verilator lint_on UNUSEDPARAM */

    // flag bit 0: C accumulates (C += A*B) instead of being overwritten
    localparam integer PKT_FLAG_ACCUM     = 0;

    // ---------- descriptor field positions -------------------------------------
    localparam integer DESC_BASE_A_LSB   = 0;
    localparam integer DESC_BASE_B_LSB   = 16;
    localparam integer DESC_BASE_C_LSB   = 32;
    localparam integer DESC_M_LSB        = 48;
    localparam integer DESC_N_LSB        = 56;
    localparam integer DESC_K_LSB        = 64;
    localparam integer DESC_STRIDE_A_LSB = 72;
    localparam integer DESC_STRIDE_B_LSB = 88;
    localparam integer DESC_STRIDE_C_LSB = 104;
    localparam integer DESC_DTYPE_LSB    = 120;
    localparam integer DESC_VALID_LSB    = 122;
    // DESC_KIND_LSB selects the interpretation of the shared 128-bit entry.
    localparam integer DESC_KIND_LSB     = 123;
    localparam integer DESC_STAGE_LSB    = 124;

    localparam [0:0] DESC_KIND_GEMM = 1'b0;
    localparam [0:0] DESC_KIND_ATTN = 1'b1;

    // ATTN (kind=1) field positions: the low three bases alias base_a/b/c, the
    // remaining fields reuse what GEMM calls m/n/k/stride_a/stride_b.
    localparam integer DESC_ATTN_BASE_Q_LSB   = 0;    // = DESC_BASE_A_LSB
    localparam integer DESC_ATTN_BASE_K_LSB   = 16;   // = DESC_BASE_B_LSB
    localparam integer DESC_ATTN_BASE_V_LSB   = 32;   // = DESC_BASE_C_LSB
    localparam integer DESC_ATTN_BASE_O_LSB   = 48;
    localparam integer DESC_ATTN_D_LSB        = 64;
    localparam integer DESC_ATTN_S_LSB        = 72;
    localparam integer DESC_ATTN_STRIDE_K_LSB = 80;
    localparam integer DESC_ATTN_STRIDE_V_LSB = 96;
    /* verilator lint_off UNUSEDPARAM */  // layout documentation only
    localparam integer DESC_ATTN_RESERVED_LSB = 112;
    /* verilator lint_on UNUSEDPARAM */

    // stage 0 = fused QK -> softmax -> PV. Split-KV staging is not implemented.
    localparam [1:0] STAGE_FUSED = 2'd0;

    localparam [1:0] DTYPE_INT8_INT32 = 2'd0;

    // ---------- error codes -----------------------------------------------------
    localparam [3:0] ERR_NONE         = 4'd0;
    localparam [3:0] ERR_OPCODE       = 4'd1;  // opcode not implemented in v0.1
    localparam [3:0] ERR_DESC_INDEX   = 4'd2;  // desc_idx >= DESC_DEPTH
    localparam [3:0] ERR_DESC_INVALID = 4'd3;  // descriptor valid bit clear
    localparam [3:0] ERR_DTYPE        = 4'd4;  // unsupported dtype encoding
    localparam [3:0] ERR_DIMS         = 4'd5;  // M/N/K zero or beyond the tile
    localparam [3:0] ERR_DESC_OOB     = 4'd6;  // base+extent outside MEM_BYTES
    localparam [3:0] ERR_TOKEN        = 4'd7;  // completion token outside the scoreboard
    localparam [3:0] ERR_DESC_KIND    = 4'd8;  // descriptor kind does not match the opcode
    localparam [3:0] ERR_STAGE        = 4'd9;  // ATTN stage != 0 (split-KV not implemented)

    // ---------- front-end states (exposed for the testbench trace) --------------
    localparam [3:0] FE_IDLE      = 4'd0;
    localparam [3:0] FE_DECODE    = 4'd1;
    localparam [3:0] FE_DESC      = 4'd2;
    localparam [3:0] FE_DESC_WAIT = 4'd3;
    localparam [3:0] FE_WAIT_DEP  = 4'd4;
    localparam [3:0] FE_ISSUE     = 4'd5;
    localparam [3:0] FE_HALT      = 4'd6;

    // ---------- ATTN engine states ---------------------------------------------
    // v0.3: the score and PV loops use the same issue||accumulate schedule as the
    // GEMM engine (A_SCORE_PRIME -> A_SCORE_MAC, A_PV_PRIME -> A_PV_MAC, one beat
    // per cycle). The separate max pass is folded into the score commit and the O
    // store drains through a one-word write-back slot (A_DRAIN).
    localparam [3:0] A_IDLE        = 4'd0;
    localparam [3:0] A_SCORE_PRIME = 4'd1;
    localparam [3:0] A_SCORE_MAC   = 4'd2;
    localparam [3:0] A_LUT         = 4'd3;
    localparam [3:0] A_PV_PRIME    = 4'd4;
    localparam [3:0] A_PV_MAC      = 4'd5;
    localparam [3:0] A_DRAIN       = 4'd6;
    localparam [3:0] A_DONE        = 4'd7;

    // ---------- GEMM engine states ---------------------------------------------
    // G_PRIME issues the first A/B beat of an output element; G_MAC then consumes
    // one beat and issues the next in the same cycle, so a K-long reduction costs
    // K cycles (1 MAC/cycle) instead of 2K. MAC_PIPE=0 falls back to the
    // 2-cycle-per-MAC schedule for A/B comparisons (same arithmetic, same order).
    localparam [2:0] G_IDLE   = 3'd0;
    localparam [2:0] G_LOAD   = 3'd1;
    localparam [2:0] G_LOAD2  = 3'd2;
    localparam [2:0] G_PRIME  = 3'd3;
    localparam [2:0] G_MAC    = 3'd4;
    localparam [2:0] G_STORE  = 3'd5;
    localparam [2:0] G_DONE   = 3'd6;

endpackage

`endif
