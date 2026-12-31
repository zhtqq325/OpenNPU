`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// Token scoreboard.
//
// One bit per completion token. A packet is allowed to issue when every bit set
// in its dependency mask is already set in the done bitmap. Tokens are one-shot
// for a run: v0.1 has no token re-arm / wrapping (documented limitation).
//
// Completion is no longer a single broadcast: the GEMM and the ATTN engine each
// own a retire port, so both can finish in the same cycle (they run concurrently)
// and a rejected packet has a third port of its own. A token issued to an engine
// is tracked by that engine (isa_v01_top keeps one in-flight token register per
// engine), which is what lets the two macros be in flight at once.
// -----------------------------------------------------------------------------
module isa_v01_scoreboard #(
    parameter integer TOK_W = isa_v01_pkg::TOK_W
) (
    input  logic             clk,
    input  logic             rst_n,

    input  logic [TOK_W-1:0] dep_mask,
    output logic             dep_met,

    // GEMM engine retire
    input  logic             gemm_retire,
    input  logic [TOK_W-1:0] gemm_token,
    // ATTN engine retire
    input  logic             attn_retire,
    input  logic [TOK_W-1:0] attn_token,
    // rejected packet retire (front-end fault)
    input  logic             err_retire,
    input  logic [TOK_W-1:0] err_token,

    output logic [TOK_W-1:0] done_bitmap
);

    localparam integer IDX_W = (TOK_W > 1) ? $clog2(TOK_W) : 1;
    localparam [TOK_W-1:0] TOK_LIMIT = TOK_W'(TOK_W);

    logic [TOK_W-1:0] done_q;

    assign done_bitmap = done_q;
    assign dep_met     = ((done_q & dep_mask) == dep_mask);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            done_q <= '0;
        end else begin
            if (gemm_retire && (gemm_token < TOK_LIMIT))
                done_q[gemm_token[IDX_W-1:0]] <= 1'b1;
            if (attn_retire && (attn_token < TOK_LIMIT))
                done_q[attn_token[IDX_W-1:0]] <= 1'b1;
            if (err_retire && (err_token < TOK_LIMIT))
                done_q[err_token[IDX_W-1:0]] <= 1'b1;
        end
    end

endmodule
