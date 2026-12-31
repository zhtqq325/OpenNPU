`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// Token scoreboard.
//
// One bit per completion token. A packet is allowed to issue when every bit set
// in its dependency mask is already set in the done bitmap. Tokens are one-shot
// for a run: v0.1 has no token re-arm / wrapping (documented limitation).
// -----------------------------------------------------------------------------
module isa_v01_scoreboard #(
    parameter integer TOK_W = isa_v01_pkg::TOK_W
) (
    input  logic             clk,
    input  logic             rst_n,

    input  logic [TOK_W-1:0] dep_mask,
    output logic             dep_met,

    input  logic             complete_pulse,
    input  logic [TOK_W-1:0] complete_token,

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
        end else if (complete_pulse && (complete_token < TOK_LIMIT)) begin
            done_q[complete_token[IDX_W-1:0]] <= 1'b1;
        end
    end

endmodule
