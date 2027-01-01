`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// Unified on-chip A/B/C storage for the ISA v0.1 slice.
//
// Word organised (32 bit) with byte-granular read ports so that int8 A/B tiles
// can use arbitrary byte strides. Reads are synchronous with one cycle of
// latency; the write, C-read and host-read ports are word aligned, so they
// ignore the low two address bits by definition.
//
// There is no AXI/DDR path: the host port is the only way in or out and it is
// driven directly by the testbench.
// -----------------------------------------------------------------------------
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

    // wide B read port (MAC_J=8 GEMM path): 8 consecutive bytes at a 4-aligned
    // address, rd_wb_data[8*l +: 8] = B row byte l. One cycle latency.
    input  logic                rd_wb_en,
    /* verilator lint_off UNUSEDSIGNAL */  // 4 aligned: low bits are ignored
    input  logic [ADDR_W-1:0]   rd_wb_addr,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [63:0]         rd_wb_data,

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

    logic [DATA_W-1:0] mem [0:WORDS-1];

    function automatic [7:0] byte_of(input logic [DATA_W-1:0] word, input logic [1:0] sel);
        case (sel)
            2'd0: byte_of = word[7:0];
            2'd1: byte_of = word[15:8];
            2'd2: byte_of = word[23:16];
            default: byte_of = word[31:24];
        endcase
    endfunction

    wire [ADDR_W-3:0] wr_word   = wr_addr[ADDR_W-1:2];
    wire [ADDR_W-3:0] rd_a_word = rd_a_addr[ADDR_W-1:2];
    wire [ADDR_W-3:0] rd_b_word = rd_b_addr[ADDR_W-1:2];
    wire [ADDR_W-3:0] rd_q_word = rd_q_addr[ADDR_W-1:2];
    wire [ADDR_W-3:0] rd_k_word = rd_k_addr[ADDR_W-1:2];
    wire [ADDR_W-3:0] rd_c_word = rd_c_addr[ADDR_W-1:2];
    wire [ADDR_W-3:0] hst_word  = host_rd_addr[ADDR_W-1:2];

    always_ff @(posedge clk) begin
        if (wr_en) mem[wr_word] <= wr_data;
    end

    // Byte selection is applied after the word register so the array itself
    // stays a plain single-write/multi-read SRAM model. The byte lane is
    // pipelined together with the address it belongs to.
    logic [DATA_W-1:0] rd_a_word_q, rd_b_word_q, rd_q_word_q, rd_k_word_q;
    logic [1:0]        rd_a_sel_q,  rd_b_sel_q,  rd_q_sel_q,  rd_k_sel_q;
    always_ff @(posedge clk) begin
        if (rd_a_en) begin
            rd_a_word_q <= mem[rd_a_word];
            rd_a_sel_q  <= rd_a_addr[1:0];
        end
        if (rd_b_en) begin
            rd_b_word_q <= mem[rd_b_word];
            rd_b_sel_q  <= rd_b_addr[1:0];
        end
        if (rd_q_en) begin
            rd_q_word_q <= mem[rd_q_word];
            rd_q_sel_q  <= rd_q_addr[1:0];
        end
        if (rd_k_en) begin
            rd_k_word_q <= mem[rd_k_word];
            rd_k_sel_q  <= rd_k_addr[1:0];
        end
    end

    assign rd_a_data = byte_of(rd_a_word_q, rd_a_sel_q);
    assign rd_b_data = byte_of(rd_b_word_q, rd_b_sel_q);
    assign rd_q_data = byte_of(rd_q_word_q, rd_q_sel_q);
    assign rd_k_data = byte_of(rd_k_word_q, rd_k_sel_q);

    // wide B port: two consecutive words, 1 cycle latency. The address is
    // 4-aligned (checked by the GEMM engine), so the 8-byte window never
    // straddles more than two words and byte l of the window is bit [8*l+:8]
    // of {word1, word0}.
    logic [DATA_W-1:0] rd_wb_word0_q, rd_wb_word1_q;
    always_ff @(posedge clk) begin
        if (rd_wb_en) begin
            rd_wb_word0_q <= mem[rd_wb_addr[ADDR_W-1:2]];
            rd_wb_word1_q <= mem[rd_wb_addr[ADDR_W-1:2] + 1'b1];
        end
    end
    assign rd_wb_data = {rd_wb_word1_q, rd_wb_word0_q};

    always_ff @(posedge clk) begin
        if (rd_c_en)    rd_c_data    <= mem[rd_c_word];
        if (host_rd_en) host_rd_data <= mem[hst_word];
    end

endmodule
