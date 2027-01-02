`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// Packet front-end: fetch -> decode -> descriptor lookup -> dependency score
// -> per-engine macro queue -> issue.
//
// The front-end runs ahead of the macro engines: as soon as a macro is queued it
// returns to FE_IDLE and starts decoding the next packet, then parks in
// FE_WAIT_DEP (dependency not met) or FE_ISSUE (the target engine's macro queue
// is full). That is what makes the dependency tests meaningful: the dependent
// packet is visibly stalled on the scoreboard while the previous macro is still
// running.
//
// v0.3 issue model - one in-flight queue per engine (depth MACQ_DEPTH):
//
//   * decode and the descriptor/dependency check stay strictly in order, so the
//     scoreboard semantics are unchanged (a packet only enters a queue once its
//     dep_mask is satisfied);
//   * the resolved macro then parks in the queue of *its* engine and leaves it
//     when that engine is idle, so a GEMM at the head of the packet stream no
//     longer blocks an ATTN packet behind it - the head-of-line block that v0.2
//     showed in `mixed_12` (fe%star 84 %) is removed;
//   * inside one queue the order is preserved (no reordering hardware), and a
//     queued macro still refuses to start while its completion token is owned by
//     the other in-flight macro (`*_tok_busy`).
//
// The completion token is published per engine (`gemm_token` / `attn_token` are
// the queue heads), because both engines can start a macro in the same cycle.
//
// Descriptor access is an explicit req/ack pair so a descriptor cache can later
// sit between this FSM and the table.
//
// Two macros are decoded here: GEMM (opcode 0x01, descriptor kind 0) and ATTN
// (opcode 0x02, descriptor kind 1). Opcode and descriptor kind must agree.
// -----------------------------------------------------------------------------
module isa_v01_frontend #(
    parameter integer ADDR_W     = isa_v01_pkg::ADDR_W,
    parameter integer TOK_W      = isa_v01_pkg::TOK_W,
    parameter integer DESC_W     = isa_v01_pkg::DESC_W,
    parameter integer PKT_W      = isa_v01_pkg::PKT_W,
    parameter integer DESC_IDX_W = isa_v01_pkg::DESC_IDX_W,
    parameter integer TILE_M     = isa_v01_pkg::TILE_M,
    parameter integer TILE_N     = isa_v01_pkg::TILE_N,
    parameter integer TILE_K     = isa_v01_pkg::TILE_K,
    parameter integer ATTN_D_MAX = isa_v01_pkg::ATTN_D_MAX,
    parameter integer ATTN_S_MAX = isa_v01_pkg::ATTN_S_MAX,
    parameter integer MEM_BYTES  = isa_v01_pkg::MEM_BYTES,
    parameter integer MACQ_DEPTH = isa_v01_pkg::MACQ_DEPTH
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               run,

    // packet queue
    input  logic [PKT_W-1:0]   pkt_head,
    input  logic               pkt_empty,
    output logic               pkt_pop,

    // descriptor table
    output logic               desc_rd_en,
    output logic [DESC_IDX_W-1:0] desc_rd_idx,
    input  logic               desc_rd_valid,
    input  logic [DESC_W-1:0]  desc_rd_data,

    // scoreboard
    output logic [TOK_W-1:0]   dep_mask,
    input  logic               dep_met,
    output logic [TOK_W-1:0]   err_token,
    output logic               err_retire,

    // per-engine issue: the queue head of each engine starts when that engine is
    // idle and its completion token is not owned by the other in-flight macro
    input  logic               gemm_idle,
    input  logic               attn_idle,
    output logic               gemm_start,
    output logic               attn_start,
    output logic [TOK_W-1:0]   gemm_token,
    output logic [TOK_W-1:0]   attn_token,
    input  logic               gemm_tok_busy,
    input  logic               attn_tok_busy,
    output logic               gemm_q_empty,
    output logic               attn_q_empty,

    // GEMM engine (queue head)
    output logic [ADDR_W-1:0]  gemm_base_a,
    output logic [ADDR_W-1:0]  gemm_base_b,
    output logic [ADDR_W-1:0]  gemm_base_c,
    output logic [7:0]         gemm_m,
    output logic [7:0]         gemm_n,
    output logic [7:0]         gemm_k,
    output logic [ADDR_W-1:0]  gemm_stride_a,
    output logic [ADDR_W-1:0]  gemm_stride_b,
    output logic [ADDR_W-1:0]  gemm_stride_c,
    output logic               gemm_accum,

    // ATTN engine (queue head)
    output logic [ADDR_W-1:0]  attn_base_q,
    output logic [ADDR_W-1:0]  attn_base_k,
    output logic [ADDR_W-1:0]  attn_base_v,
    output logic [ADDR_W-1:0]  attn_base_o,
    output logic [7:0]         attn_d,
    output logic [7:0]         attn_s,
    output logic [ADDR_W-1:0]  attn_stride_k,
    output logic [ADDR_W-1:0]  attn_stride_v,

    // status
    output logic [3:0]         fe_state,
    output logic               error_sticky,
    output logic [3:0]         error_code
);

    localparam [3:0] FE_IDLE      = isa_v01_pkg::FE_IDLE;
    localparam [3:0] FE_DECODE    = isa_v01_pkg::FE_DECODE;
    localparam [3:0] FE_DESC      = isa_v01_pkg::FE_DESC;
    localparam [3:0] FE_DESC_WAIT = isa_v01_pkg::FE_DESC_WAIT;
    localparam [3:0] FE_WAIT_DEP  = isa_v01_pkg::FE_WAIT_DEP;
    localparam [3:0] FE_ISSUE     = isa_v01_pkg::FE_ISSUE;
    localparam [3:0] FE_HALT      = isa_v01_pkg::FE_HALT;

    localparam [7:0]  TILE_M_MAX = 8'(TILE_M);
    localparam [7:0]  TILE_N_MAX = 8'(TILE_N);
    localparam [7:0]  TILE_K_MAX = 8'(TILE_K);
    localparam [7:0]  ATTN_D_MAX8 = 8'(ATTN_D_MAX);
    localparam [7:0]  ATTN_S_MAX8 = 8'(ATTN_S_MAX);
    localparam [31:0] MEM_END    = 32'(MEM_BYTES);
    // DESC_DEPTH and the token count are both 16, i.e. they need 8-bit / TOK_W
    // wide comparators (they do not fit into DESC_IDX_W / the token id itself).
    localparam [7:0]       DESC_DEPTH_LIMIT = 8'(isa_v01_pkg::DESC_DEPTH);
    localparam [TOK_W-1:0] TOKEN_LIMIT      = TOK_W'(TOK_W);

    // macro queue geometry
    localparam integer QD     = MACQ_DEPTH;
    localparam integer QIDX_W = (QD > 1) ? $clog2(QD) : 1;
    localparam integer QCNT_W = $clog2(QD + 1);
    localparam [QCNT_W-1:0] QD_C = QCNT_W'(QD);

    // -------------------------------------------------------------------------
    // Macro queue entry: everything the engine needs to start, resolved at
    // decode time. A real design would queue a 32-bit (desc_idx, token, dep)
    // tuple and re-read the descriptor instead; this prototype keeps the
    // resolved fields so the issue path stays single-cycle (see README §13).
    // -------------------------------------------------------------------------
    typedef struct packed {
        logic              accum;
        logic [TOK_W-1:0]  token;
        logic [ADDR_W-1:0] base_a;
        logic [ADDR_W-1:0] base_b;
        logic [ADDR_W-1:0] base_c;
        logic [ADDR_W-1:0] stride_a;
        logic [ADDR_W-1:0] stride_b;
        logic [ADDR_W-1:0] stride_c;
        logic [7:0]        m;
        logic [7:0]        n;
        logic [7:0]        k;
    } gemm_q_t;

    typedef struct packed {
        logic [TOK_W-1:0]  token;
        logic [ADDR_W-1:0] base_q;
        logic [ADDR_W-1:0] base_k;
        logic [ADDR_W-1:0] base_v;
        logic [ADDR_W-1:0] base_o;
        logic [ADDR_W-1:0] stride_k;
        logic [ADDR_W-1:0] stride_v;
        logic [7:0]        d;
        logic [7:0]        s;
    } attn_q_t;

    // -------------------------------------------------------------------------
    // State
    // -------------------------------------------------------------------------
    logic [3:0]        state_q;
    // The full 64 B packet is latched into the decode register even though only
    // opcode, flags[0], desc_idx, dep_mask and comp_token are consumed.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [PKT_W-1:0]  pkt_q;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [DESC_IDX_W-1:0] desc_idx_q;
    logic [TOK_W-1:0]  dep_mask_q;
    logic [TOK_W-1:0]  comp_token_q;
    logic              accum_q;
    logic              kind_q;

    logic [ADDR_W-1:0] desc_base_a_q, desc_base_b_q, desc_base_c_q;
    logic [ADDR_W-1:0] desc_stride_a_q, desc_stride_b_q, desc_stride_c_q;
    logic [7:0]        desc_m_q, desc_n_q, desc_k_q;

    logic [ADDR_W-1:0] at_q_base_q_q, at_k_base_q, at_v_base_q, at_o_base_q;
    logic [ADDR_W-1:0] at_stride_k_q, at_stride_v_q;
    logic [7:0]        at_d_q, at_s_q;

    logic              err_retire_q;
    logic [TOK_W-1:0]  err_token_q;

    assign fe_state     = state_q;
    assign dep_mask     = dep_mask_q;

    assign err_retire   = err_retire_q;
    assign err_token    = err_token_q;

    // -------------------------------------------------------------------------
    // Per-engine macro queues
    // -------------------------------------------------------------------------
    gemm_q_t gq [0:QD-1];
    attn_q_t aq [0:QD-1];
    logic [QCNT_W-1:0] gq_cnt_q, aq_cnt_q;

    wire gq_empty = (gq_cnt_q == '0);
    wire aq_empty = (aq_cnt_q == '0);
    wire gq_full  = (gq_cnt_q == QD_C);
    wire aq_full  = (aq_cnt_q == QD_C);

    assign gemm_q_empty = gq_empty;
    assign attn_q_empty = aq_empty;

    // head of each queue leaves as soon as its engine is free; both can start in
    // the same cycle, which is why the token is published per engine
    assign gemm_start = !gq_empty && gemm_idle && !gemm_tok_busy;
    assign attn_start = !aq_empty && attn_idle && !attn_tok_busy;

    assign gemm_token = gq[0].token;
    assign attn_token = aq[0].token;

    assign gemm_base_a   = gq[0].base_a;
    assign gemm_base_b   = gq[0].base_b;
    assign gemm_base_c   = gq[0].base_c;
    assign gemm_stride_a = gq[0].stride_a;
    assign gemm_stride_b = gq[0].stride_b;
    assign gemm_stride_c = gq[0].stride_c;
    assign gemm_m        = gq[0].m;
    assign gemm_n        = gq[0].n;
    assign gemm_k        = gq[0].k;
    assign gemm_accum    = gq[0].accum;

    assign attn_base_q   = aq[0].base_q;
    assign attn_base_k   = aq[0].base_k;
    assign attn_base_v   = aq[0].base_v;
    assign attn_base_o   = aq[0].base_o;
    assign attn_d        = aq[0].d;
    assign attn_s        = aq[0].s;
    assign attn_stride_k = aq[0].stride_k;
    assign attn_stride_v = aq[0].stride_v;

    // enqueue in FE_ISSUE, only when the target queue has room
    wire enq_gemm = (state_q == FE_ISSUE) && !kind_q && !gq_full;
    wire enq_attn = (state_q == FE_ISSUE) &&  kind_q && !aq_full;
    wire enq_ok   = enq_gemm || enq_attn;

    wire [QIDX_W-1:0] gq_wr_idx = gq_cnt_q[QIDX_W-1:0] - QIDX_W'(gemm_start);
    wire [QIDX_W-1:0] aq_wr_idx = aq_cnt_q[QIDX_W-1:0] - QIDX_W'(attn_start);

    gemm_q_t gemm_new;
    attn_q_t attn_new;
    assign gemm_new = '{accum: accum_q,      token: comp_token_q,
                        base_a: desc_base_a_q, base_b: desc_base_b_q, base_c: desc_base_c_q,
                        stride_a: desc_stride_a_q, stride_b: desc_stride_b_q,
                        stride_c: desc_stride_c_q,
                        m: desc_m_q, n: desc_n_q, k: desc_k_q};
    assign attn_new = '{token: comp_token_q,
                        base_q: at_q_base_q_q, base_k: at_k_base_q,
                        base_v: at_v_base_q,   base_o: at_o_base_q,
                        stride_k: at_stride_k_q, stride_v: at_stride_v_q,
                        d: at_d_q, s: at_s_q};

    // Shift-register queues: the head is visible combinationally and a pop shifts
    // the entries down, so no pointers/state machine is needed. A real design
    // would use a pointer-based array or a small RAM.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gq_cnt_q <= '0;
            aq_cnt_q <= '0;
            for (int i = 0; i < QD; i++) begin
                gq[i] <= '0;
                aq[i] <= '0;
            end
        end else begin
            if (gemm_start) begin
                for (int i = 0; i < QD - 1; i++) gq[i] <= gq[i + 1];
                gq[QD-1] <= '0;
            end
            if (enq_gemm) gq[gq_wr_idx] <= gemm_new;

            if (attn_start) begin
                for (int i = 0; i < QD - 1; i++) aq[i] <= aq[i + 1];
                aq[QD-1] <= '0;
            end
            if (enq_attn) aq[aq_wr_idx] <= attn_new;

            case ({enq_gemm, gemm_start})
                2'b10:   gq_cnt_q <= gq_cnt_q + 1'b1;
                2'b01:   gq_cnt_q <= gq_cnt_q - 1'b1;
                default: gq_cnt_q <= gq_cnt_q;
            endcase
            case ({enq_attn, attn_start})
                2'b10:   aq_cnt_q <= aq_cnt_q + 1'b1;
                2'b01:   aq_cnt_q <= aq_cnt_q - 1'b1;
                default: aq_cnt_q <= aq_cnt_q;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Packet fields
    // -------------------------------------------------------------------------
    wire [7:0]       p_opcode     = pkt_q[isa_v01_pkg::PKT_OPCODE_LSB     +: 8];
    wire [7:0]       p_flags      = pkt_q[isa_v01_pkg::PKT_FLAGS_LSB      +: 8];
    wire [7:0]       p_desc_idx   = pkt_q[isa_v01_pkg::PKT_DESC_IDX_LSB   +: 8];
    wire [TOK_W-1:0] p_dep_mask   = pkt_q[isa_v01_pkg::PKT_DEP_MASK_LSB   +: TOK_W];
    wire [TOK_W-1:0] p_comp_token = pkt_q[isa_v01_pkg::PKT_COMP_TOKEN_LSB +: TOK_W];

    // -------------------------------------------------------------------------
    // Common descriptor fields
    // -------------------------------------------------------------------------
    wire [1:0]        d_dtype  = desc_rd_data[isa_v01_pkg::DESC_DTYPE_LSB +: 2];
    wire              d_valid  = desc_rd_data[isa_v01_pkg::DESC_VALID_LSB];
    wire              d_kind   = desc_rd_data[isa_v01_pkg::DESC_KIND_LSB];
    wire [1:0]        d_stage  = desc_rd_data[isa_v01_pkg::DESC_STAGE_LSB +: 2];

    // -------------------------------------------------------------------------
    // GEMM interpretation (kind = 0)
    // -------------------------------------------------------------------------
    wire [ADDR_W-1:0] d_base_a = desc_rd_data[isa_v01_pkg::DESC_BASE_A_LSB   +: ADDR_W];
    wire [ADDR_W-1:0] d_base_b = desc_rd_data[isa_v01_pkg::DESC_BASE_B_LSB   +: ADDR_W];
    wire [ADDR_W-1:0] d_base_c = desc_rd_data[isa_v01_pkg::DESC_BASE_C_LSB   +: ADDR_W];
    wire [7:0]        d_m      = desc_rd_data[isa_v01_pkg::DESC_M_LSB        +: 8];
    wire [7:0]        d_n      = desc_rd_data[isa_v01_pkg::DESC_N_LSB        +: 8];
    wire [7:0]        d_k      = desc_rd_data[isa_v01_pkg::DESC_K_LSB        +: 8];
    wire [ADDR_W-1:0] d_sa     = desc_rd_data[isa_v01_pkg::DESC_STRIDE_A_LSB +: ADDR_W];
    wire [ADDR_W-1:0] d_sb     = desc_rd_data[isa_v01_pkg::DESC_STRIDE_B_LSB +: ADDR_W];
    wire [ADDR_W-1:0] d_sc     = desc_rd_data[isa_v01_pkg::DESC_STRIDE_C_LSB +: ADDR_W];

    wire dims_bad = (d_m == 8'd0) || (d_m > TILE_M_MAX) ||
                    (d_n == 8'd0) || (d_n > TILE_N_MAX) ||
                    (d_k == 8'd0) || (d_k > TILE_K_MAX);

    // Byte extents. Evaluated only after dims_bad has been ruled out, so the
    // (m-1)/(n-1)/(k-1) terms cannot underflow on the accepting path.
    wire [31:0] ext_a = (({24'd0, d_m} - 32'd1) * {16'd0, d_sa}) + {24'd0, d_k};
    wire [31:0] ext_b = (({24'd0, d_k} - 32'd1) * {16'd0, d_sb}) + {24'd0, d_n};
    wire [31:0] ext_c = (({24'd0, d_m} - 32'd1) * {16'd0, d_sc}) + ({24'd0, d_n} * 32'd4);

    wire [31:0] end_a = {16'd0, d_base_a} + ext_a;
    wire [31:0] end_b = {16'd0, d_base_b} + ext_b;
    wire [31:0] end_c = {16'd0, d_base_c} + ext_c;

    wire gemm_oob = (end_a > MEM_END) || (end_b > MEM_END) || (end_c > MEM_END);

    // -------------------------------------------------------------------------
    // ATTN interpretation (kind = 1)
    // -------------------------------------------------------------------------
    wire [ADDR_W-1:0] a_base_q = desc_rd_data[isa_v01_pkg::DESC_ATTN_BASE_Q_LSB   +: ADDR_W];
    wire [ADDR_W-1:0] a_base_k = desc_rd_data[isa_v01_pkg::DESC_ATTN_BASE_K_LSB   +: ADDR_W];
    wire [ADDR_W-1:0] a_base_v = desc_rd_data[isa_v01_pkg::DESC_ATTN_BASE_V_LSB   +: ADDR_W];
    wire [ADDR_W-1:0] a_base_o = desc_rd_data[isa_v01_pkg::DESC_ATTN_BASE_O_LSB   +: ADDR_W];
    wire [7:0]        a_d      = desc_rd_data[isa_v01_pkg::DESC_ATTN_D_LSB        +: 8];
    wire [7:0]        a_s      = desc_rd_data[isa_v01_pkg::DESC_ATTN_S_LSB        +: 8];
    wire [ADDR_W-1:0] a_sk     = desc_rd_data[isa_v01_pkg::DESC_ATTN_STRIDE_K_LSB +: ADDR_W];
    wire [ADDR_W-1:0] a_sv     = desc_rd_data[isa_v01_pkg::DESC_ATTN_STRIDE_V_LSB +: ADDR_W];

    wire attn_dims_bad = (a_d == 8'd0) || (a_d > ATTN_D_MAX8) ||
                         (a_s == 8'd0) || (a_s > ATTN_S_MAX8);

    wire [31:0] x_q = {24'd0, a_d};
    wire [31:0] x_k = (({24'd0, a_s} - 32'd1) * {16'd0, a_sk}) + {24'd0, a_d};
    wire [31:0] x_v = (({24'd0, a_s} - 32'd1) * {16'd0, a_sv}) + {24'd0, a_d};
    wire [31:0] x_o = {24'd0, a_d} * 32'd4;

    wire [31:0] aend_q = {16'd0, a_base_q} + x_q;
    wire [31:0] aend_k = {16'd0, a_base_k} + x_k;
    wire [31:0] aend_v = {16'd0, a_base_v} + x_v;
    wire [31:0] aend_o = {16'd0, a_base_o} + x_o;

    wire attn_oob = (aend_q > MEM_END) || (aend_k > MEM_END) ||
                    (aend_v > MEM_END) || (aend_o > MEM_END);

    // -------------------------------------------------------------------------
    // Descriptor lookup request
    // -------------------------------------------------------------------------
    assign desc_rd_en  = (state_q == FE_DESC);
    assign desc_rd_idx = desc_idx_q;

    // -------------------------------------------------------------------------
    // The head packet is consumed in the cycle it is decoded (it then lives in
    // pkt_q and the descriptor registers) and enqueued into the per-engine queue
    // in the last FE_ISSUE cycle. Both are combinational so the queue advance and
    // the enqueue happen on the same clock edge as the state change; a registered
    // pulse would leave a one-cycle window in which `idle` looks true while work
    // is still pending.
    // -------------------------------------------------------------------------
    assign pkt_pop = (state_q == FE_DECODE);

    // -------------------------------------------------------------------------
    // Control
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q        <= FE_IDLE;
            pkt_q          <= '0;
            desc_idx_q     <= '0;
            dep_mask_q     <= '0;
            comp_token_q   <= '0;
            accum_q        <= 1'b0;
            kind_q         <= 1'b0;
            desc_base_a_q  <= '0;
            desc_base_b_q  <= '0;
            desc_base_c_q  <= '0;
            desc_stride_a_q<= '0;
            desc_stride_b_q<= '0;
            desc_stride_c_q<= '0;
            desc_m_q       <= '0;
            desc_n_q       <= '0;
            desc_k_q       <= '0;
            at_q_base_q_q  <= '0;
            at_k_base_q    <= '0;
            at_v_base_q    <= '0;
            at_o_base_q    <= '0;
            at_stride_k_q  <= '0;
            at_stride_v_q  <= '0;
            at_d_q         <= '0;
            at_s_q         <= '0;
            err_retire_q   <= 1'b0;
            err_token_q    <= '0;
            error_sticky   <= 1'b0;
            error_code     <= isa_v01_pkg::ERR_NONE;
        end else begin
            err_retire_q <= 1'b0;

            case (state_q)
                FE_IDLE: begin
                    if (run && !pkt_empty) begin
                        pkt_q   <= pkt_head;
                        state_q <= FE_DECODE;
                    end
                end

                FE_DECODE: begin
                    if (p_opcode == isa_v01_pkg::OP_GEMM ||
                        p_opcode == isa_v01_pkg::OP_ATTN) begin
                        desc_idx_q   <= p_desc_idx[DESC_IDX_W-1:0];
                        dep_mask_q   <= p_dep_mask;
                        comp_token_q <= p_comp_token;
                        accum_q      <= p_flags[isa_v01_pkg::PKT_FLAG_ACCUM];
                        kind_q       <= (p_opcode == isa_v01_pkg::OP_ATTN)
                                        ? isa_v01_pkg::DESC_KIND_ATTN
                                        : isa_v01_pkg::DESC_KIND_GEMM;
                        if (p_desc_idx >= DESC_DEPTH_LIMIT) begin
                            error_sticky <= 1'b1;
                            error_code   <= isa_v01_pkg::ERR_DESC_INDEX;
                            err_token_q  <= p_comp_token;
                            err_retire_q <= 1'b1;
                            state_q      <= FE_HALT;
                        end else if (p_comp_token >= TOKEN_LIMIT) begin
                            error_sticky <= 1'b1;
                            error_code   <= isa_v01_pkg::ERR_TOKEN;
                            err_token_q  <= '0;
                            state_q      <= FE_HALT;
                        end else begin
                            state_q <= FE_DESC;
                        end
                    end else if (p_opcode == isa_v01_pkg::OP_NOP) begin
                        state_q <= FE_IDLE;
                    end else begin
                        error_sticky <= 1'b1;
                        error_code   <= isa_v01_pkg::ERR_OPCODE;
                        err_token_q  <= p_comp_token;
                        err_retire_q <= 1'b1;
                        state_q      <= FE_HALT;
                    end
                end

                FE_DESC: begin
                    state_q <= FE_DESC_WAIT;
                end

                FE_DESC_WAIT: begin
                    if (desc_rd_valid) begin
                        if (!d_valid) begin
                            error_sticky <= 1'b1;
                            error_code   <= isa_v01_pkg::ERR_DESC_INVALID;
                            err_token_q  <= comp_token_q;
                            err_retire_q <= 1'b1;
                            state_q      <= FE_HALT;
                        end else if (d_dtype != isa_v01_pkg::DTYPE_INT8_INT32) begin
                            error_sticky <= 1'b1;
                            error_code   <= isa_v01_pkg::ERR_DTYPE;
                            err_token_q  <= comp_token_q;
                            err_retire_q <= 1'b1;
                            state_q      <= FE_HALT;
                        end else if (d_kind != kind_q) begin
                            // opcode and descriptor type must agree
                            error_sticky <= 1'b1;
                            error_code   <= isa_v01_pkg::ERR_DESC_KIND;
                            err_token_q  <= comp_token_q;
                            err_retire_q <= 1'b1;
                            state_q      <= FE_HALT;
                        end else if (kind_q == isa_v01_pkg::DESC_KIND_GEMM) begin
                            if (dims_bad) begin
                                error_sticky <= 1'b1;
                                error_code   <= isa_v01_pkg::ERR_DIMS;
                                err_token_q  <= comp_token_q;
                                err_retire_q <= 1'b1;
                                state_q      <= FE_HALT;
                            end else if (gemm_oob) begin
                                error_sticky <= 1'b1;
                                error_code   <= isa_v01_pkg::ERR_DESC_OOB;
                                err_token_q  <= comp_token_q;
                                err_retire_q <= 1'b1;
                                state_q      <= FE_HALT;
                            end else begin
                                desc_base_a_q   <= d_base_a;
                                desc_base_b_q   <= d_base_b;
                                desc_base_c_q   <= d_base_c;
                                desc_stride_a_q <= d_sa;
                                desc_stride_b_q <= d_sb;
                                desc_stride_c_q <= d_sc;
                                desc_m_q        <= d_m;
                                desc_n_q        <= d_n;
                                desc_k_q        <= d_k;
                                state_q         <= FE_WAIT_DEP;
                            end
                        end else begin
                            // ATTN: stage 0 is the only implemented mode
                            if (d_stage != isa_v01_pkg::STAGE_FUSED) begin
                                error_sticky <= 1'b1;
                                error_code   <= isa_v01_pkg::ERR_STAGE;
                                err_token_q  <= comp_token_q;
                                err_retire_q <= 1'b1;
                                state_q      <= FE_HALT;
                            end else if (attn_dims_bad) begin
                                error_sticky <= 1'b1;
                                error_code   <= isa_v01_pkg::ERR_DIMS;
                                err_token_q  <= comp_token_q;
                                err_retire_q <= 1'b1;
                                state_q      <= FE_HALT;
                            end else if (attn_oob) begin
                                error_sticky <= 1'b1;
                                error_code   <= isa_v01_pkg::ERR_DESC_OOB;
                                err_token_q  <= comp_token_q;
                                err_retire_q <= 1'b1;
                                state_q      <= FE_HALT;
                            end else begin
                                at_q_base_q_q <= a_base_q;
                                at_k_base_q   <= a_base_k;
                                at_v_base_q   <= a_base_v;
                                at_o_base_q   <= a_base_o;
                                at_stride_k_q <= a_sk;
                                at_stride_v_q <= a_sv;
                                at_d_q        <= a_d;
                                at_s_q        <= a_s;
                                state_q       <= FE_WAIT_DEP;
                            end
                        end
                    end
                end

                FE_WAIT_DEP: begin
                    if (dep_met) state_q <= FE_ISSUE;
                end

                FE_ISSUE: begin
                    // park here only while the target engine's queue is full; the
                    // other engine keeps draining its own queue meanwhile
                    if (enq_ok) state_q <= FE_IDLE;
                end

                FE_HALT: begin
                    state_q <= FE_HALT;
                end

                default: begin
                    state_q <= FE_IDLE;
                end
            endcase
        end
    end

endmodule
