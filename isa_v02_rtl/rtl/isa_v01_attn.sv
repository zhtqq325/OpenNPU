`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// Decode attention macro (single query token, single head, D <= 16, S <= 16).
//
//   Q: 1 x D int8      K: S x D int8      V: S x D int8      O: 1 x D int32
//
// Fused dataflow - no intermediate score/weight tensor ever reaches memory:
//
//   A_SCORE  score[s] = sum_d Q[d] * K[s][d]              (int32, in registers)
//   A_MAX    m = max_s score[s]                           (numerical stabiliser)
//   A_LUT    w[s] = EXP_LUT[min(63, (m - score[s]) >> 10)] (Q16, in registers)
//            sum = sum_s w[s]
//   A_PV     acc[d] = sum_s w[s] * V[s][d]                 (int32)
//   A_NORM   O[d] = round_half_away(acc[d] / sum)
//
// Only Q/K/V reads and O writes touch the memory ports; the S x D score matrix
// and the S weights live in flop arrays.
// -----------------------------------------------------------------------------
`include "isa_v01_exp_lut.svh"

module isa_v01_attn #(
    parameter integer ADDR_W = isa_v01_pkg::ADDR_W,
    parameter integer S_MAX  = isa_v01_pkg::ATTN_S_MAX
) (
    input  logic              clk,
    input  logic              rst_n,

    input  logic              start,
    input  logic [ADDR_W-1:0] base_q,
    input  logic [ADDR_W-1:0] base_k,
    input  logic [ADDR_W-1:0] base_v,
    input  logic [ADDR_W-1:0] base_o,
    input  logic [7:0]        dim_d,
    input  logic [7:0]        dim_s,
    input  logic [ADDR_W-1:0] stride_k,
    input  logic [ADDR_W-1:0] stride_v,

    output logic              busy,
    output logic              done,
    output logic [3:0]        state,

    // Q / K use the two byte read ports that belong to the ATTN engine, so a GEMM
    // macro can read A/B in the same cycles
    output logic              rd_a_en,
    output logic [ADDR_W-1:0] rd_a_addr,
    input  logic [7:0]        rd_a_data,

    output logic              rd_b_en,
    output logic [ADDR_W-1:0] rd_b_addr,
    input  logic [7:0]        rd_b_data,

    // O store: shares the single write port with the GEMM C store, so the last
    // A_STORE cycle is repeated until the port is granted
    output logic              wr_o_en,
    output logic [ADDR_W-1:0] wr_o_addr,
    output logic [31:0]       wr_o_data,
    input  logic              wr_gnt
);

    localparam [3:0] A_IDLE        = isa_v01_pkg::A_IDLE;
    localparam [3:0] A_SCORE_ISSUE = isa_v01_pkg::A_SCORE_ISSUE;
    localparam [3:0] A_SCORE_ADD   = isa_v01_pkg::A_SCORE_ADD;
    localparam [3:0] A_MAX_INIT    = isa_v01_pkg::A_MAX_INIT;
    localparam [3:0] A_MAX         = isa_v01_pkg::A_MAX;
    localparam [3:0] A_LUT_INIT    = isa_v01_pkg::A_LUT_INIT;
    localparam [3:0] A_LUT         = isa_v01_pkg::A_LUT;
    localparam [3:0] A_PV_INIT     = isa_v01_pkg::A_PV_INIT;
    localparam [3:0] A_PV_ISSUE    = isa_v01_pkg::A_PV_ISSUE;
    localparam [3:0] A_PV_ADD      = isa_v01_pkg::A_PV_ADD;
    localparam [3:0] A_NORM        = isa_v01_pkg::A_NORM;
    localparam [3:0] A_STORE       = isa_v01_pkg::A_STORE;
    localparam [3:0] A_DONE        = isa_v01_pkg::A_DONE;

    localparam integer SHIFT     = isa_v01_pkg::EXP_SHIFT;
    localparam [31:0]  LUT_LAST  = 32'(isa_v01_pkg::EXP_LUT_DEPTH - 1);
    // D is bounded by ATTN_D_MAX in the front-end (the engine only needs the
    // loop counters), the same split used for the GEMM tile parameters.

    logic [3:0]        state_q;
    logic [ADDR_W-1:0] base_q_q, base_k_q, base_v_q, base_o_q;
    logic [ADDR_W-1:0] stride_k_q, stride_v_q;
    logic [ADDR_W-1:0] d_q, s_q;          // D and S
    logic [ADDR_W-1:0] si_q, di_q;        // loop indices over S and D

    logic signed [31:0] score_q [0:S_MAX-1];
    logic signed [31:0] sc_acc_q;
    logic signed [31:0] max_q;
    logic [31:0]        weight_q [0:S_MAX-1];
    logic [31:0]        wsum_q;
    logic signed [31:0] acc_q;
    logic signed [31:0] o_q;

    assign state = state_q;

    // -------------------------------------------------------------------------
    // Address generation
    // -------------------------------------------------------------------------
    wire [ADDR_W-1:0] q_addr = base_q_q + di_q;
    wire [ADDR_W-1:0] k_addr = base_k_q + (si_q * stride_k_q) + di_q;
    wire [ADDR_W-1:0] v_addr = base_v_q + (si_q * stride_v_q) + di_q;
    wire [ADDR_W-1:0] o_addr = base_o_q + (di_q << 2);

    assign rd_a_en   = (state_q == A_SCORE_ISSUE);
    assign rd_a_addr = q_addr;
    assign rd_b_en   = (state_q == A_SCORE_ISSUE) || (state_q == A_PV_ISSUE);
    assign rd_b_addr = (state_q == A_SCORE_ISSUE) ? k_addr : v_addr;

    assign wr_o_en   = (state_q == A_STORE) && wr_gnt;
    assign wr_o_addr = o_addr;
    assign wr_o_data = o_q;

    wire signed [15:0] qk_prod = $signed(rd_a_data) * $signed(rd_b_data);
    wire signed [31:0] pv_prod = $signed(weight_q[si_q[3:0]]) * $signed({{24{rd_b_data[7]}}, rd_b_data});

    // -------------------------------------------------------------------------
    // Softmax fixed point
    // -------------------------------------------------------------------------
    wire signed [31:0] diff    = max_q - score_q[si_q[3:0]];
    wire [31:0]        diff_u  = diff[31:0] >> SHIFT;          // diff >= 0 on this path
    wire [5:0]         lut_idx = (diff_u > LUT_LAST) ? LUT_LAST[5:0] : diff_u[5:0];
    wire [31:0]        w_lut   = isa_v01_exp_lut(lut_idx);

    // round-half-away-from-zero of acc / wsum, wsum is always >= 25
    wire [31:0]        acc_mag = acc_q[31] ? -acc_q[31:0] : acc_q[31:0];
    wire [31:0]        norm_q  = (acc_mag + (wsum_q >> 1)) / wsum_q;
    wire signed [31:0] o_calc  = acc_q[31] ? -$signed(norm_q) : $signed(norm_q);

    // -------------------------------------------------------------------------
    // Control
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q    <= A_IDLE;
            base_q_q   <= '0;
            base_k_q   <= '0;
            base_v_q   <= '0;
            base_o_q   <= '0;
            stride_k_q <= '0;
            stride_v_q <= '0;
            d_q        <= '0;
            s_q        <= '0;
            si_q       <= '0;
            di_q       <= '0;
            sc_acc_q   <= '0;
            max_q      <= '0;
            wsum_q     <= '0;
            acc_q      <= '0;
            o_q        <= '0;
            busy       <= 1'b0;
            done       <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state_q)
                A_IDLE: begin
                    if (start) begin
                        base_q_q   <= base_q;
                        base_k_q   <= base_k;
                        base_v_q   <= base_v;
                        base_o_q   <= base_o;
                        stride_k_q <= stride_k;
                        stride_v_q <= stride_v;
                        d_q        <= ADDR_W'(dim_d);
                        s_q        <= ADDR_W'(dim_s);
                        si_q       <= '0;
                        di_q       <= '0;
                        sc_acc_q   <= '0;
                        wsum_q     <= '0;
                        acc_q      <= '0;
                        busy       <= 1'b1;
                        state_q    <= A_SCORE_ISSUE;
                    end
                end

                A_SCORE_ISSUE: begin
                    state_q <= A_SCORE_ADD;
                end

                A_SCORE_ADD: begin
                    sc_acc_q <= sc_acc_q + {{16{qk_prod[15]}}, qk_prod};
                    if (di_q == d_q - ADDR_W'(1)) begin
                        // last element of row s: commit the score
                        score_q[si_q[3:0]] <= sc_acc_q + {{16{qk_prod[15]}}, qk_prod};
                        sc_acc_q <= '0;
                        di_q     <= '0;
                        if (si_q == s_q - ADDR_W'(1)) begin
                            si_q    <= '0;
                            state_q <= A_MAX_INIT;
                        end else begin
                            si_q    <= si_q + ADDR_W'(1);
                            state_q <= A_SCORE_ISSUE;
                        end
                    end else begin
                        di_q    <= di_q + ADDR_W'(1);
                        state_q <= A_SCORE_ISSUE;
                    end
                end

                A_MAX_INIT: begin
                    // si_q restarts at 0 so that S=1 terminates: the first A_MAX
                    // cycle re-compares score_q[0] (harmless) and then sees
                    // si_q == s_q-1.
                    max_q   <= score_q[0];
                    si_q    <= '0;
                    state_q <= A_MAX;
                end

                A_MAX: begin
                    if (score_q[si_q[3:0]] > max_q) max_q <= score_q[si_q[3:0]];
                    if (si_q == s_q - ADDR_W'(1)) begin
                        si_q    <= '0;
                        state_q <= A_LUT_INIT;
                    end else begin
                        si_q    <= si_q + ADDR_W'(1);
                        state_q <= A_MAX;
                    end
                end

                A_LUT_INIT: begin
                    wsum_q  <= '0;
                    si_q    <= '0;
                    state_q <= A_LUT;
                end

                A_LUT: begin
                    weight_q[si_q[3:0]] <= w_lut;
                    wsum_q <= wsum_q + w_lut;
                    if (si_q == s_q - ADDR_W'(1)) begin
                        si_q    <= '0;
                        state_q <= A_PV_INIT;
                    end else begin
                        si_q    <= si_q + ADDR_W'(1);
                        state_q <= A_LUT;
                    end
                end

                A_PV_INIT: begin
                    di_q    <= '0;
                    acc_q   <= '0;
                    state_q <= A_PV_ISSUE;
                end

                A_PV_ISSUE: begin
                    state_q <= A_PV_ADD;
                end

                A_PV_ADD: begin
                    acc_q <= acc_q + pv_prod;
                    if (si_q == s_q - ADDR_W'(1)) begin
                        si_q    <= '0;
                        state_q <= A_NORM;
                    end else begin
                        si_q    <= si_q + ADDR_W'(1);
                        state_q <= A_PV_ISSUE;
                    end
                end

                A_NORM: begin
                    o_q     <= o_calc;
                    state_q <= A_STORE;
                end

                A_STORE: begin
                    acc_q <= '0;
                    if (wr_gnt) begin
                        if (di_q == d_q - ADDR_W'(1)) begin
                            state_q <= A_DONE;
                        end else begin
                            di_q    <= di_q + ADDR_W'(1);
                            state_q <= A_PV_ISSUE;
                        end
                    end
                end

                A_DONE: begin
                    busy    <= 1'b0;
                    done    <= 1'b1;
                    state_q <= A_IDLE;
                end

                default: begin
                    state_q <= A_IDLE;
                    busy    <= 1'b0;
                end
            endcase
        end
    end

endmodule
