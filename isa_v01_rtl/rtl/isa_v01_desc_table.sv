`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// Descriptor table (v0.1: plain register file, no cache).
//
// The read interface is an explicit request/response pair (rd_en / rd_valid +
// rd_data with one cycle of latency) so that a descriptor cache can later be
// dropped in front of it without touching the front-end FSM.
// -----------------------------------------------------------------------------
module isa_v01_desc_table #(
    parameter integer DESC_W   = isa_v01_pkg::DESC_W,
    parameter integer DEPTH    = isa_v01_pkg::DESC_DEPTH,
    parameter integer IDX_W    = isa_v01_pkg::DESC_IDX_W
) (
    input  logic              clk,
    input  logic              rst_n,

    // host preload port
    input  logic              wr_en,
    input  logic [IDX_W-1:0]  wr_idx,
    input  logic [DESC_W-1:0] wr_data,

    // lookup port (1 cycle latency)
    input  logic              rd_en,
    input  logic [IDX_W-1:0]  rd_idx,
    output logic              rd_valid,
    output logic [DESC_W-1:0] rd_data
);

    logic [DESC_W-1:0] tbl [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (wr_en) tbl[wr_idx] <= wr_data;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) rd_valid <= 1'b0;
        else        rd_valid <= rd_en;
        if (rd_en)  rd_data  <= tbl[rd_idx];
    end

endmodule
