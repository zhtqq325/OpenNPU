`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// Decode attention macro (single query token, single head, D <= 16, S <= 16).
//
//   Q: 1 x D int8      K: S x D int8      V: S x D int8      O: 1 x D int32
//
// Fused dataflow - no intermediate score/weight tensor ever reaches memory:
//
//   A_SCORE  score[s] = sum_d Q[d] * K[s][d]              (int32, in registers)
//            m = max_s score[s]                           (running max, free)
//   A_LUT    w[s] = EXP_LUT[min(63, (m - score[s]) >> 10)] (Q16, in registers)
//            sum = sum_s w[s]
//   A_PV     acc[d] = sum_s w[s] * V[s][d]                 (int32)
//   O[d] = round_half_away(acc[d] / sum)
//
// Only Q/K/V reads and O writes touch the memory ports; the S x D score matrix
// and the S weights live in flop arrays.
//
// v0.3 MAC pipeline - the same issue||accumulate schedule as the GEMM engine:
//
//   A_SCORE_PRIME  issue Q[0], K[0][0]
//   A_SCORE_MAC    consume beat (s,d), issue beat (s,d+1) - or the first beat of
//                  row s+1 - in the same cycle   ->  S*D cycles for S*D MACs
//   A_PV_PRIME     issue V[0][0] (weights are already in weight_q)
//   A_PV_MAC       consume beat (s,d), issue beat (s+1,d) - or the first beat of
//                  column d+1 - in the same cycle  ->  S*D cycles for S*D MACs
//
// Two things make the loops stay at one beat per cycle:
//
// * the running maximum is folded into the score commit, so the separate A_MAX
//   pass of v0.2 (S cycles) disappears - the max over the *same* scores is
//   computed in the *same* order, so the result is bit-identical;
// * the O write-back is a single "pending word" slot that drains through the
//   shared write port in parallel with the PV loop (it is issued at the first
//   beat of the next column, exactly like the GEMM C write). If the slot is
//   still full when the next column finishes, the loop holds one cycle; holding
//   is safe because the held state re-issues the same read address, so the beat
//   is simply consumed again with the accumulator frozen.
//
// The accumulate order is unchanged (d ascending inside a score row, s ascending
// inside a PV column), the LUT index, the Q16 weights and the round-half-away
// division are unchanged, so every output word is identical to v0.2.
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

    // O store: shares the single write port with the GEMM C store. A granted
    // cycle writes the pending word; the PV loop keeps running while the slot is
    // busy, so a GEMM that owns the port only delays the store, not the MACs.
    output logic              wr_o_en,
    output logic [ADDR_W-1:0] wr_o_addr,
    output logic [31:0]       wr_o_data,
    input  logic              wr_gnt
);

    localparam [3:0] A_IDLE        = isa_v01_pkg::A_IDLE;
    localparam [3:0] A_SCORE_PRIME = isa_v01_pkg::A_SCORE_PRIME;
    localparam [3:0] A_SCORE_MAC   = isa_v01_pkg::A_SCORE_MAC;
    localparam [3:0] A_LUT         = isa_v01_pkg::A_LUT;
    localparam [3:0] A_PV_PRIME    = isa_v01_pkg::A_PV_PRIME;
    localparam [3:0] A_PV_MAC      = isa_v01_pkg::A_PV_MAC;
    localparam [3:0] A_DRAIN       = isa_v01_pkg::A_DRAIN;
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

    // O write-back slot
    logic              o_val_q;           // o_pend_q still needs the write port
    logic [31:0]       o_pend_q;
    logic [ADDR_W-1:0] o_pend_addr_q;

    assign state = state_q;

    // -------------------------------------------------------------------------
    // Beat / frame position
    // -------------------------------------------------------------------------
    wire last_d      = (di_q == d_q - ADDR_W'(1));   // last Q/K element of a row
    wire last_s      = (si_q == s_q - ADDR_W'(1));   // last key / value row
    wire score_frame = last_d;                       // a score row is finished
    wire score_last  = last_d && last_s;             // whole macro finished
    wire pv_frame    = last_s;                       // an O column is finished
    wire pv_last     = last_s && last_d;

    // -------------------------------------------------------------------------
    // Address generation
    // -------------------------------------------------------------------------
    wire [ADDR_W-1:0] q_addr = base_q_q + di_q;
    wire [ADDR_W-1:0] k_addr = base_k_q + (si_q * stride_k_q) + di_q;
    wire [ADDR_W-1:0] v_addr = base_v_q + (si_q * stride_v_q) + di_q;

    // issue side: one beat ahead, or beat 0 of the next row / column
    wire score_issue = (state_q == A_SCORE_PRIME) ||
                       ((state_q == A_SCORE_MAC) && !score_last);
    wire pv_issue    = (state_q == A_PV_PRIME) ||
                       ((state_q == A_PV_MAC) && !pv_last);

    wire [ADDR_W-1:0] q_issue = last_d ? base_q_q : (q_addr + ADDR_W'(1));
    wire [ADDR_W-1:0] k_issue = last_d ? (base_k_q + ((si_q + ADDR_W'(1)) * stride_k_q))
                                       : (k_addr + ADDR_W'(1));
    wire [ADDR_W-1:0] v_issue = last_s ? (base_v_q + (di_q + ADDR_W'(1)))
                                       : (v_addr + stride_v_q);

    // While the normaliser is busy the PV loop holds at a column end: the beat
    // being consumed is re-issued instead of the next one, so the hold is
    // idempotent (the accumulator is frozen and the same V byte is re-read).
    wire pv_hold     = (state_q == A_PV_MAC) && pv_frame && div_busy_q;

    assign rd_a_en   = score_issue;
    assign rd_a_addr = (state_q == A_SCORE_PRIME) ? base_q_q : q_issue;
    assign rd_b_en   = score_issue || pv_issue;
    assign rd_b_addr = (state_q == A_SCORE_PRIME) ? base_k_q :
                       (state_q == A_SCORE_MAC)   ? k_issue :
                       (state_q == A_PV_PRIME)    ? base_v_q :
                       pv_hold                    ? v_addr   : v_issue;

    // -------------------------------------------------------------------------
    // Write-back slot: one word per granted cycle, independent of the MAC loop
    // -------------------------------------------------------------------------
    wire flush_now   = o_val_q && wr_gnt;
    wire slot_free   = !o_val_q || flush_now;

    // the divider's last phase can write the port directly (no slot round trip)
    wire div_store   = div_busy_q && div_last && slot_free && wr_gnt;
    wire slot_store  = ((state_q == A_PV_MAC) || (state_q == A_DRAIN)) && flush_now;

    assign wr_o_en   = div_store || slot_store;
    assign wr_o_addr = div_store ? div_addr_q : o_pend_addr_q;
    assign wr_o_data = div_store ? div_word   : o_pend_q;

    wire signed [15:0] qk_prod = $signed(rd_a_data) * $signed(rd_b_data);
    wire signed [31:0] qk_ext  = {{16{qk_prod[15]}}, qk_prod};
    wire signed [31:0] pv_prod = $signed(weight_q[si_q[3:0]]) *
                                 $signed({{24{rd_b_data[7]}}, rd_b_data});

    wire signed [31:0] score_new = sc_acc_q + qk_ext;
    wire signed [31:0] acc_new   = acc_q + pv_prod;

    // -------------------------------------------------------------------------
    // Softmax fixed point (maximum is folded into the score commit)
    // -------------------------------------------------------------------------
    wire signed [31:0] diff    = max_q - score_q[si_q[3:0]];
    wire [31:0]        diff_u  = diff[31:0] >> SHIFT;          // diff >= 0 here
    wire [5:0]         lut_idx = (diff_u > LUT_LAST) ? LUT_LAST[5:0] : diff_u[5:0];
    wire [31:0]        w_lut   = isa_v01_exp_lut(lut_idx);

    // -------------------------------------------------------------------------
    // Output normalisation O[d] = round_half_away(acc[d] / wsum)
    //
    // v0.3.1 replaces the *combinational* 32-bit divide - the critical path of the
    // whole design - with a 3-cycle restoring divider that runs in parallel with
    // the PV loop. The quotient is bounded by |acc|/wsum <= |V|max = 128, so nine
    // quotient bits are enough; three bits are produced per cycle with the
    // pre-shifted divisors wsum<<8 .. wsum<<0, which is exact (not an
    // approximation), so every output word is unchanged.
    //
    //   cycle 0: load N = |acc| + wsum/2, produce quotient bits 8:6
    //   cycle 1: bits 5:3
    //   cycle 2: bits 2:0, park sign(N_neg) * quotient in the write-back slot
    //
    // The divider only has to retire one word per output column (S cycles), so for
    // S >= 4 the normalisation costs no cycle at all - the ATTN cycle counts of
    // v0.3 are unchanged. If the write port is still busy at the last phase the
    // divider holds (its registers simply do not advance) and the same word is
    // stored when the port is granted.
    // -------------------------------------------------------------------------
    logic              div_busy_q;
    logic [1:0]        div_ph_q;
    logic [31:0]       div_rem_q;
    logic [31:0]       div_wsum_q;
    logic [5:0]        div_quo_q;   // low bits only: the top bits shift out
    logic              div_neg_q;
    logic [ADDR_W-1:0] div_addr_q;

    wire [31:0]        acc_mag = acc_new[31] ? -acc_new[31:0] : acc_new[31:0];
    wire [31:0]        div_num = acc_mag + (wsum_q >> 1);

    // the first phase is folded into the load cycle, so the quotient bits 8:6 are
    // produced in the same cycle the numerator is taken from the accumulator
    wire               div_load = (state_q == A_PV_MAC) && pv_frame && !div_busy_q;
    wire [31:0]        div_rem_in  = div_load ? div_num : div_rem_q;
    wire [31:0]        div_wsum_in = div_load ? wsum_q  : div_wsum_q;

    wire [3:0]         div_hi  = (div_load || (div_ph_q == 2'd0)) ? 4'd8 :
                                 (div_ph_q == 2'd1) ? 4'd5 : 4'd2;
    wire [31:0]        div_d2  = div_wsum_in << div_hi;
    wire [31:0]        div_d1  = div_wsum_in << (div_hi - 4'd1);
    wire [31:0]        div_d0  = div_wsum_in << (div_hi - 4'd2);

    wire               div_b2  = (div_rem_in >= div_d2);
    wire [31:0]        div_r2  = div_b2 ? (div_rem_in - div_d2) : div_rem_in;
    wire               div_b1  = (div_r2 >= div_d1);
    wire [31:0]        div_r1  = div_b1 ? (div_r2 - div_d1) : div_r2;
    wire               div_b0  = (div_r1 >= div_d0);
    wire [31:0]        div_r0  = div_b0 ? (div_r1 - div_d0) : div_r1;

    wire [8:0]         div_quo_n = {div_quo_q[5:0], div_b2, div_b1, div_b0};
    wire               div_last  = (div_ph_q == 2'd2);
    wire signed [31:0] div_word  = div_neg_q ? -$signed({23'd0, div_quo_n})
                                             :  $signed({23'd0, div_quo_n});

    // -------------------------------------------------------------------------
    // Control
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q      <= A_IDLE;
            base_q_q     <= '0;
            base_k_q     <= '0;
            base_v_q     <= '0;
            base_o_q     <= '0;
            stride_k_q   <= '0;
            stride_v_q   <= '0;
            d_q          <= '0;
            s_q          <= '0;
            si_q         <= '0;
            di_q         <= '0;
            sc_acc_q     <= '0;
            max_q        <= '0;
            wsum_q       <= '0;
            acc_q        <= '0;
            o_val_q      <= 1'b0;
            o_pend_q     <= '0;
            o_pend_addr_q<= '0;
            div_busy_q   <= 1'b0;
            div_ph_q     <= 2'd0;
            div_rem_q    <= '0;
            div_wsum_q   <= '0;
            div_quo_q    <= '0;
            div_neg_q    <= 1'b0;
            div_addr_q   <= '0;
            busy         <= 1'b0;
            done         <= 1'b0;
        end else begin
            done <= 1'b0;
            if (flush_now) o_val_q <= 1'b0;

            // serial normaliser, runs in parallel with the PV loop
            if (div_busy_q) begin
                if (!div_last) begin
                    div_rem_q <= div_r0;
                    div_quo_q <= div_quo_n[5:0];
                    div_ph_q  <= div_ph_q + 2'd1;
                end else if (slot_free) begin
                    // quotient complete. `div_store` writes it straight out when
                    // the port is granted this cycle; otherwise it is parked in
                    // the slot. If the slot is still full the phase holds.
                    if (!wr_gnt) begin
                        o_pend_q      <= div_word;
                        o_pend_addr_q <= div_addr_q;
                        o_val_q       <= 1'b1;
                    end
                    div_busy_q <= 1'b0;
                end
            end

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
                        max_q      <= '0;
                        wsum_q     <= '0;
                        acc_q      <= '0;
                        o_val_q    <= 1'b0;
                        busy       <= 1'b1;
                        state_q    <= A_SCORE_PRIME;
                    end
                end

                A_SCORE_PRIME: begin
                    // Q[0] / K[0][0] issued, both land in the first A_SCORE_MAC
                    state_q <= A_SCORE_MAC;
                end

                A_SCORE_MAC: begin
                    sc_acc_q <= score_new;
                    if (score_frame) begin
                        score_q[si_q[3:0]] <= score_new;
                        // running maximum, same scores in the same order as the
                        // separate A_MAX pass of v0.2
                        max_q    <= (si_q == '0) ? score_new :
                                    ((score_new > max_q) ? score_new : max_q);
                        sc_acc_q <= '0;
                        di_q     <= '0;
                        if (score_last) begin
                            si_q    <= '0;
                            wsum_q  <= '0;
                            state_q <= A_LUT;
                        end else begin
                            si_q    <= si_q + ADDR_W'(1);
                        end
                    end else begin
                        di_q <= di_q + ADDR_W'(1);
                    end
                end

                A_LUT: begin
                    weight_q[si_q[3:0]] <= w_lut;
                    wsum_q <= wsum_q + w_lut;
                    if (si_q == s_q - ADDR_W'(1)) begin
                        si_q    <= '0;
                        di_q    <= '0;
                        acc_q   <= '0;
                        state_q <= A_PV_PRIME;
                    end else begin
                        si_q <= si_q + ADDR_W'(1);
                    end
                end

                A_PV_PRIME: begin
                    // V[0][0] issued; weights are already resident
                    state_q <= A_PV_MAC;
                end

                A_PV_MAC: begin
                    if (!pv_frame) begin
                        acc_q <= acc_new;
                        si_q  <= si_q + ADDR_W'(1);
                    end else if (!div_busy_q) begin
                        // end of an O column: hand the raw accumulator to the
                        // serial normaliser, which parks the word in the
                        // write-back slot three cycles later
                        div_busy_q <= 1'b1;
                        div_ph_q   <= 2'd1;      // phase 0 is computed this cycle
                        div_rem_q  <= div_r0;
                        div_wsum_q <= wsum_q;
                        div_quo_q  <= {3'b000, div_b2, div_b1, div_b0};
                        div_neg_q  <= acc_new[31];
                        div_addr_q <= base_o_q + (di_q << 2);
                        acc_q      <= '0;
                        si_q       <= '0;
                        if (pv_last) begin
                            state_q <= A_DRAIN;
                        end else begin
                            di_q    <= di_q + ADDR_W'(1);
                        end
                    end
                    // normaliser still running: hold state, indices and
                    // accumulator. The same V address is re-issued, so the beat
                    // is reproduced and the accumulator is not double counted.
                end

                A_DRAIN: begin
                    // wait for the normaliser and for the last O word to drain
                    if (!div_busy_q && (!o_val_q || flush_now)) state_q <= A_DONE;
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
