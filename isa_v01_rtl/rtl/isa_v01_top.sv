`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// ISA v0.1 slice top level: memory + descriptor table + packet queue +
// scoreboard + GEMM/ATTN macros + packet front-end.
//
// There is no AXI/DDR/host interface. The testbench drives the host load port,
// the descriptor table load port and the packet push port directly, which is
// exactly how a future host interface would fill the same structures.
//
// Exactly one macro engine runs at a time (the front-end only issues when both
// are idle), so the A/B read ports and the single write port are merged with
// priority muxes instead of being arbitrated.
// -----------------------------------------------------------------------------
module isa_v01_top #(
    parameter integer ADDR_W     = isa_v01_pkg::ADDR_W,
    parameter integer MEM_BYTES  = isa_v01_pkg::MEM_BYTES,
    parameter integer PKT_W      = isa_v01_pkg::PKT_W,
    parameter integer DESC_W     = isa_v01_pkg::DESC_W,
    parameter integer DESC_IDX_W = isa_v01_pkg::DESC_IDX_W,
    parameter integer PKT_CNT_W  = isa_v01_pkg::PKT_CNT_W,
    parameter integer TOK_W      = isa_v01_pkg::TOK_W,
    parameter integer TILE_M     = isa_v01_pkg::TILE_M,
    parameter integer TILE_N     = isa_v01_pkg::TILE_N,
    parameter integer TILE_K     = isa_v01_pkg::TILE_K,
    parameter integer ATTN_D_MAX = isa_v01_pkg::ATTN_D_MAX,
    parameter integer ATTN_S_MAX = isa_v01_pkg::ATTN_S_MAX
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    run,

    // host load / read-back port (word aligned byte addresses)
    input  logic                    host_en,
    input  logic                    host_we,
    input  logic [ADDR_W-1:0]       host_addr,
    input  logic [31:0]             host_wdata,
    output logic [31:0]             host_rdata,

    // descriptor table preload
    input  logic                    desc_wr_en,
    input  logic [DESC_IDX_W-1:0]   desc_wr_idx,
    input  logic [DESC_W-1:0]       desc_wr_data,

    // packet push
    input  logic                    pkt_push,
    input  logic [PKT_W-1:0]        pkt_push_data,
    output logic [PKT_CNT_W-1:0]    pkt_count,
    output logic                    pkt_full,

    // status
    output logic                    idle,
    output logic                    busy,
    output logic [TOK_W-1:0]        done_bitmap,
    output logic                    error,
    output logic [3:0]              error_code,
    output logic [31:0]             cycle_count,
    output logic [3:0]              fe_state,
    output logic [2:0]              engine_state,
    output logic [3:0]              attn_state,

    // verification trace: the real memory write port of the macro output path
    output logic                    mon_c_wr_en,
    output logic [ADDR_W-1:0]       mon_c_wr_addr,
    output logic [31:0]             mon_c_wr_data,
    output logic                    mon_complete,
    output logic [TOK_W-1:0]        mon_complete_token
);

    // -------------------------------------------------------------------------
    // Interconnect
    // -------------------------------------------------------------------------
    logic             pkt_pop;
    logic [PKT_W-1:0] pkt_head;
    logic             pkt_empty;

    logic             desc_rd_en;
    logic [DESC_IDX_W-1:0] desc_rd_idx;
    logic             desc_rd_valid;
    logic [DESC_W-1:0] desc_rd_data;

    logic [TOK_W-1:0] dep_mask;
    logic             dep_met;
    logic [TOK_W-1:0] issue_token;
    logic             err_retire;
    logic [TOK_W-1:0] err_token;

    logic             engine_idle;
    logic             engine_start;
    logic             macro_kind;
    logic             gemm_start, attn_start;

    logic             engine_busy;
    logic             engine_done;
    logic [ADDR_W-1:0] g_base_a, g_base_b, g_base_c;
    logic [ADDR_W-1:0] g_stride_a, g_stride_b, g_stride_c;
    logic [7:0]       g_m, g_n, g_k;
    logic             g_accum;

    logic             attn_busy, attn_done;
    logic [ADDR_W-1:0] a_base_q, a_base_k, a_base_v, a_base_o;
    logic [ADDR_W-1:0] a_stride_k, a_stride_v;
    logic [7:0]       a_d, a_s;

    // per-engine memory requests
    logic             g_rd_a_en, g_rd_b_en, g_rd_c_en, g_wr_c_en;
    logic [ADDR_W-1:0] g_rd_a_addr, g_rd_b_addr, g_rd_c_addr, g_wr_c_addr;
    logic [31:0]      g_wr_c_data;

    logic             a_rd_a_en, a_rd_b_en, a_wr_o_en;
    logic [ADDR_W-1:0] a_rd_a_addr, a_rd_b_addr, a_wr_o_addr;
    logic [31:0]      a_wr_o_data;

    // merged memory ports
    logic             rd_a_en, rd_b_en, rd_c_en, wr_c_en;
    logic [ADDR_W-1:0] rd_a_addr, rd_b_addr, rd_c_addr, wr_c_addr;
    logic [7:0]       rd_a_data, rd_b_data;
    logic [31:0]      rd_c_data, wr_c_data;

    logic             mem_wr_en;
    logic [ADDR_W-1:0] mem_wr_addr;
    logic [31:0]      mem_wr_data;
    logic             host_rd_en;

    logic             complete_pulse;
    logic [TOK_W-1:0] complete_token;
    logic             error_sticky;

    // -------------------------------------------------------------------------
    // Complete-token publication: a macro retires its token when its engine
    // finishes, and a rejected packet retires its token as well so that packets
    // depending on it cannot hang forever.
    // -------------------------------------------------------------------------
    assign complete_pulse = engine_done | attn_done | err_retire;
    assign complete_token = engine_done ? issue_token :
                            (attn_done   ? issue_token : err_token);

    assign mon_complete       = complete_pulse;
    assign mon_complete_token = complete_token;

    assign engine_idle = (engine_state == isa_v01_pkg::G_IDLE) &&
                         (attn_state   == isa_v01_pkg::A_IDLE);
    assign gemm_start  = engine_start & ~macro_kind;
    assign attn_start  = engine_start &  macro_kind;

    assign error       = error_sticky;
    assign busy        = !idle;
    // `idle` only asserts once every macro has retired AND the completion /
    // error-retirement pulse has been absorbed by the scoreboard, so a monitor
    // that stops on idle always observes the final token bitmap.
    assign idle        = ((fe_state == isa_v01_pkg::FE_IDLE) && pkt_empty &&
                          !engine_busy && !attn_busy && !engine_done && !attn_done &&
                          !err_retire) ||
                         ((fe_state == isa_v01_pkg::FE_HALT) && !err_retire);

    // -------------------------------------------------------------------------
    // Memory port merging (one engine active at a time)
    // -------------------------------------------------------------------------
    assign rd_a_en   = g_rd_a_en | a_rd_a_en;
    assign rd_a_addr = a_rd_a_en ? a_rd_a_addr : g_rd_a_addr;
    assign rd_b_en   = g_rd_b_en | a_rd_b_en;
    assign rd_b_addr = a_rd_b_en ? a_rd_b_addr : g_rd_b_addr;
    assign rd_c_en   = g_rd_c_en;
    assign rd_c_addr = g_rd_c_addr;

    assign wr_c_en   = g_wr_c_en;
    assign wr_c_addr = g_wr_c_addr;
    assign wr_c_data = g_wr_c_data;

    assign mon_c_wr_en   = g_wr_c_en | a_wr_o_en;
    assign mon_c_wr_addr = a_wr_o_en ? a_wr_o_addr : g_wr_c_addr;
    assign mon_c_wr_data = a_wr_o_en ? a_wr_o_data : g_wr_c_data;

    // Single write port: host preload wins over the macro output store (they
    // never overlap in a run, but the mux keeps the memory a plain
    // one-write-port SRAM).
    assign mem_wr_en   = (host_en && host_we) | wr_c_en | a_wr_o_en;
    assign mem_wr_addr = (host_en && host_we) ? host_addr :
                         (a_wr_o_en ? a_wr_o_addr : wr_c_addr);
    assign mem_wr_data = (host_en && host_we) ? host_wdata :
                         (a_wr_o_en ? a_wr_o_data : wr_c_data);
    assign host_rd_en  = host_en && !host_we;

    // -------------------------------------------------------------------------
    // Blocks
    // -------------------------------------------------------------------------
    isa_v01_pkt_queue #(
        .PKT_W (PKT_W),
        .DEPTH (isa_v01_pkg::PKT_DEPTH),
        .CNT_W (PKT_CNT_W)
    ) u_queue (
        .clk       (clk),
        .rst_n     (rst_n),
        .push      (pkt_push),
        .push_data (pkt_push_data),
        .pop       (pkt_pop),
        .head_data (pkt_head),
        .count     (pkt_count),
        .empty     (pkt_empty),
        .full      (pkt_full)
    );

    isa_v01_desc_table #(
        .DESC_W (DESC_W),
        .DEPTH  (isa_v01_pkg::DESC_DEPTH),
        .IDX_W  (DESC_IDX_W)
    ) u_desc (
        .clk      (clk),
        .rst_n    (rst_n),
        .wr_en    (desc_wr_en),
        .wr_idx   (desc_wr_idx),
        .wr_data  (desc_wr_data),
        .rd_en    (desc_rd_en),
        .rd_idx   (desc_rd_idx),
        .rd_valid (desc_rd_valid),
        .rd_data  (desc_rd_data)
    );

    isa_v01_scoreboard #(
        .TOK_W (TOK_W)
    ) u_scoreboard (
        .clk            (clk),
        .rst_n          (rst_n),
        .dep_mask       (dep_mask),
        .dep_met        (dep_met),
        .complete_pulse (complete_pulse),
        .complete_token (complete_token),
        .done_bitmap    (done_bitmap)
    );

    isa_v01_gemm #(
        .ADDR_W (ADDR_W)
    ) u_gemm (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (gemm_start),
        .base_a    (g_base_a),
        .base_b    (g_base_b),
        .base_c    (g_base_c),
        .m         (g_m),
        .n         (g_n),
        .k         (g_k),
        .stride_a  (g_stride_a),
        .stride_b  (g_stride_b),
        .stride_c  (g_stride_c),
        .accum     (g_accum),
        .busy      (engine_busy),
        .done      (engine_done),
        .state     (engine_state),
        .rd_a_en   (g_rd_a_en),
        .rd_a_addr (g_rd_a_addr),
        .rd_a_data (rd_a_data),
        .rd_b_en   (g_rd_b_en),
        .rd_b_addr (g_rd_b_addr),
        .rd_b_data (rd_b_data),
        .rd_c_en   (g_rd_c_en),
        .rd_c_addr (g_rd_c_addr),
        .rd_c_data (rd_c_data),
        .wr_c_en   (g_wr_c_en),
        .wr_c_addr (g_wr_c_addr),
        .wr_c_data (g_wr_c_data)
    );

    isa_v01_attn #(
        .ADDR_W (ADDR_W),
        .S_MAX  (ATTN_S_MAX)
    ) u_attn (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (attn_start),
        .base_q     (a_base_q),
        .base_k     (a_base_k),
        .base_v     (a_base_v),
        .base_o     (a_base_o),
        .dim_d      (a_d),
        .dim_s      (a_s),
        .stride_k   (a_stride_k),
        .stride_v   (a_stride_v),
        .busy       (attn_busy),
        .done       (attn_done),
        .state      (attn_state),
        .rd_a_en    (a_rd_a_en),
        .rd_a_addr  (a_rd_a_addr),
        .rd_a_data  (rd_a_data),
        .rd_b_en    (a_rd_b_en),
        .rd_b_addr  (a_rd_b_addr),
        .rd_b_data  (rd_b_data),
        .wr_o_en    (a_wr_o_en),
        .wr_o_addr  (a_wr_o_addr),
        .wr_o_data  (a_wr_o_data)
    );

    isa_v01_frontend #(
        .ADDR_W     (ADDR_W),
        .TOK_W      (TOK_W),
        .DESC_W     (DESC_W),
        .PKT_W      (PKT_W),
        .DESC_IDX_W (DESC_IDX_W),
        .TILE_M     (TILE_M),
        .TILE_N     (TILE_N),
        .TILE_K     (TILE_K),
        .ATTN_D_MAX (ATTN_D_MAX),
        .ATTN_S_MAX (ATTN_S_MAX),
        .MEM_BYTES  (MEM_BYTES)
    ) u_frontend (
        .clk          (clk),
        .rst_n        (rst_n),
        .run          (run),
        .pkt_head     (pkt_head),
        .pkt_empty    (pkt_empty),
        .pkt_pop      (pkt_pop),
        .desc_rd_en   (desc_rd_en),
        .desc_rd_idx  (desc_rd_idx),
        .desc_rd_valid(desc_rd_valid),
        .desc_rd_data (desc_rd_data),
        .dep_mask     (dep_mask),
        .dep_met      (dep_met),
        .issue_token  (issue_token),
        .err_retire   (err_retire),
        .err_token    (err_token),
        .engine_idle  (engine_idle),
        .engine_start (engine_start),
        .macro_kind   (macro_kind),
        .gemm_base_a  (g_base_a),
        .gemm_base_b  (g_base_b),
        .gemm_base_c  (g_base_c),
        .gemm_m       (g_m),
        .gemm_n       (g_n),
        .gemm_k       (g_k),
        .gemm_stride_a(g_stride_a),
        .gemm_stride_b(g_stride_b),
        .gemm_stride_c(g_stride_c),
        .gemm_accum   (g_accum),
        .attn_base_q  (a_base_q),
        .attn_base_k  (a_base_k),
        .attn_base_v  (a_base_v),
        .attn_base_o  (a_base_o),
        .attn_d       (a_d),
        .attn_s       (a_s),
        .attn_stride_k(a_stride_k),
        .attn_stride_v(a_stride_v),
        .fe_state     (fe_state),
        .error_sticky (error_sticky),
        .error_code   (error_code)
    );

    isa_v01_mem #(
        .ADDR_W    (ADDR_W),
        .MEM_BYTES (MEM_BYTES)
    ) u_mem (
        .clk          (clk),
        .wr_en        (mem_wr_en),
        .wr_addr      (mem_wr_addr),
        .wr_data      (mem_wr_data),
        .rd_a_en      (rd_a_en),
        .rd_a_addr    (rd_a_addr),
        .rd_a_data    (rd_a_data),
        .rd_b_en      (rd_b_en),
        .rd_b_addr    (rd_b_addr),
        .rd_b_data    (rd_b_data),
        .rd_c_en      (rd_c_en),
        .rd_c_addr    (rd_c_addr),
        .rd_c_data    (rd_c_data),
        .host_rd_en   (host_rd_en),
        .host_rd_addr (host_addr),
        .host_rd_data (host_rdata)
    );

    // -------------------------------------------------------------------------
    // Free running cycle counter (simulation / profiling aid)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) cycle_count <= 32'd0;
        else        cycle_count <= cycle_count + 32'd1;
    end

endmodule
