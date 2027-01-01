`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// Unified on-chip A/B/C storage for the ISA v0.1 slice.
//
// Word organised (32 bit) with byte-granular read ports so that int8 A/B tiles
// can use arbitrary byte strides. Reads are synchronous with one cycle of
// latency; the write, C-read and host-read ports are word aligned, so they
// ignore the low two address bits by definition.
//
// FPGA note: the original behavioural array was single-write/multi-read, which
// no block RAM primitive can map directly. This version keeps the identical
// interface and cycle behaviour (1-cycle synchronous reads, read-first
// read-during-write) but stores the array in six replicated simple-dual-port
// BRAMs: every replica sees the same broadcast write port and serves exactly
// one read port, so all replicas stay identical by construction. Cost is 6x
// MEM_BYTES of block RAM: at the default 64 KB that needs ~112 BRAM36 and fits
// an Artix-7 100T (135 BRAM36); for an Artix-7 35T (50 BRAM36) override
// MEM_BYTES to 16 KB (or less) at instantiation.
//
// There is no AXI/DDR path: the host port is the only way in or out and it is
// driven directly by the testbench.
// -----------------------------------------------------------------------------
// Simple-dual-port RAM: one write port + one read port, both synchronous.
// Read-first semantics: a read and a write to the same address in the same
// cycle return the OLD data, matching the behavioural model this replaces.
// The pattern infers a block RAM in Vivado / yosys (no reset on rdata).
module isa_v01_bram_sdp #(
    parameter integer WIDTH = 32,
    parameter integer AW    = 14
) (
    input  logic         clk,
    input  logic         we,
    input  logic [AW-1:0] waddr,
    input  logic [WIDTH-1:0] wdata,
    input  logic         re,
    input  logic [AW-1:0] raddr,
    output logic [WIDTH-1:0] rdata
);
    logic [WIDTH-1:0] ram [0:(1<<AW)-1];

    always_ff @(posedge clk) begin
        if (we)   ram[waddr] <= wdata;
        if (re)   rdata      <= ram[raddr];
    end
endmodule

module isa_v01_mem #(
    parameter integer ADDR_W    = isa_v01_pkg::ADDR_W,
    parameter integer MEM_BYTES = isa_v01_pkg::MEM_BYTES,
    parameter integer DATA_W    = isa_v01_pkg::DATA_W
) (
    input  logic                clk,

    // single word write port: host preload, GEMM C store and ATTN O store are
    // arbitrated upstream (GEMM priority, ATTN stalls until granted)
    input  logic                wr_en,
    /* verilator lint_off UNUSEDSIGNAL */  // word aligned: byte lane is ignored
    input  logic [ADDR_W-1:0]   wr_addr,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic [DATA_W-1:0]   wr_data,

    // byte read port A (GEMM activations)
    input  logic                rd_a_en,
    input  logic [ADDR_W-1:0]   rd_a_addr,
    output logic [7:0]          rd_a_data,

    // byte read port B (GEMM weights)
    input  logic                rd_b_en,
    input  logic [ADDR_W-1:0]   rd_b_addr,
    output logic [7:0]          rd_b_data,

    // byte read port Q (ATTN queries) - dedicated to the ATTN engine so that a
    // GEMM and an ATTN macro can be in flight at the same time.
    input  logic                rd_q_en,
    input  logic [ADDR_W-1:0]   rd_q_addr,
    output logic [7:0]          rd_q_data,

    // byte read port K (ATTN keys / values)
    input  logic                rd_k_en,
    input  logic [ADDR_W-1:0]   rd_k_addr,
    output logic [7:0]          rd_k_data,

    // word read port C (int32 accumulator read-back for accumulate mode)
    input  logic                rd_c_en,
    /* verilator lint_off UNUSEDSIGNAL */  // word aligned: byte lane is ignored
    input  logic [ADDR_W-1:0]   rd_c_addr,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [DATA_W-1:0]   rd_c_data,

    // host read-back port
    input  logic                host_rd_en,
    /* verilator lint_off UNUSEDSIGNAL */  // word aligned: byte lane is ignored
    input  logic [ADDR_W-1:0]   host_rd_addr,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [DATA_W-1:0]   host_rd_data
);

    localparam integer WORDS = MEM_BYTES / 4;
    localparam integer AW    = ADDR_W - 2;   // word address width

    function automatic [7:0] byte_of(input logic [DATA_W-1:0] word, input logic [1:0] sel);
        case (sel)
            2'd0: byte_of = word[7:0];
            2'd1: byte_of = word[15:8];
            2'd2: byte_of = word[23:16];
            default: byte_of = word[31:24];
        endcase
    endfunction

    wire [AW-1:0] wr_word   = wr_addr[ADDR_W-1:2];
    wire [AW-1:0] rd_a_word = rd_a_addr[ADDR_W-1:2];
    wire [AW-1:0] rd_b_word = rd_b_addr[ADDR_W-1:2];
    wire [AW-1:0] rd_q_word = rd_q_addr[ADDR_W-1:2];
    wire [AW-1:0] rd_k_word = rd_k_addr[ADDR_W-1:2];
    wire [AW-1:0] rd_c_word = rd_c_addr[ADDR_W-1:2];
    wire [AW-1:0] hst_word  = host_rd_addr[ADDR_W-1:2];

    // Byte selection is applied after the word register so the byte lane is
    // pipelined together with the address it belongs to.
    logic [DATA_W-1:0] rd_a_word_q, rd_b_word_q, rd_q_word_q, rd_k_word_q;
    logic [1:0]        rd_a_sel_q,  rd_b_sel_q,  rd_q_sel_q,  rd_k_sel_q;
    always_ff @(posedge clk) begin
        if (rd_a_en) rd_a_sel_q <= rd_a_addr[1:0];
        if (rd_b_en) rd_b_sel_q <= rd_b_addr[1:0];
        if (rd_q_en) rd_q_sel_q <= rd_q_addr[1:0];
        if (rd_k_en) rd_k_sel_q <= rd_k_addr[1:0];
    end

    assign rd_a_data = byte_of(rd_a_word_q, rd_a_sel_q);
    assign rd_b_data = byte_of(rd_b_word_q, rd_b_sel_q);
    assign rd_q_data = byte_of(rd_q_word_q, rd_q_sel_q);
    assign rd_k_data = byte_of(rd_k_word_q, rd_k_sel_q);

    // Six replicated BRAMs: broadcast write, one dedicated read port each.
    isa_v01_bram_sdp #(.WIDTH(DATA_W), .AW(AW)) u_bram_a (
        .clk, .we(wr_en), .waddr(wr_word), .wdata(wr_data),
        .re(rd_a_en), .raddr(rd_a_word), .rdata(rd_a_word_q));

    isa_v01_bram_sdp #(.WIDTH(DATA_W), .AW(AW)) u_bram_b (
        .clk, .we(wr_en), .waddr(wr_word), .wdata(wr_data),
        .re(rd_b_en), .raddr(rd_b_word), .rdata(rd_b_word_q));

    isa_v01_bram_sdp #(.WIDTH(DATA_W), .AW(AW)) u_bram_q (
        .clk, .we(wr_en), .waddr(wr_word), .wdata(wr_data),
        .re(rd_q_en), .raddr(rd_q_word), .rdata(rd_q_word_q));

    isa_v01_bram_sdp #(.WIDTH(DATA_W), .AW(AW)) u_bram_k (
        .clk, .we(wr_en), .waddr(wr_word), .wdata(wr_data),
        .re(rd_k_en), .raddr(rd_k_word), .rdata(rd_k_word_q));

    isa_v01_bram_sdp #(.WIDTH(DATA_W), .AW(AW)) u_bram_c (
        .clk, .we(wr_en), .waddr(wr_word), .wdata(wr_data),
        .re(rd_c_en), .raddr(rd_c_word), .rdata(rd_c_data));

    isa_v01_bram_sdp #(.WIDTH(DATA_W), .AW(AW)) u_bram_host (
        .clk, .we(wr_en), .waddr(wr_word), .wdata(wr_data),
        .re(host_rd_en), .raddr(hst_word), .rdata(host_rd_data));

endmodule
