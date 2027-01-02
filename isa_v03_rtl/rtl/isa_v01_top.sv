`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// ISA v0.1 slice top level: memory + descriptor table + packet queue +
// scoreboard + GEMM/ATTN macros + packet front-end.
//
// There is no AXI/DDR/host interface. The testbench drives the host load port,
// the descriptor table load port and the packet push port directly, which is
// exactly how a future host interface would fill the same structures.
//
// Concurrency: the front-end issues per engine, so one GEMM and one ATTN macro
// can be in flight at the same time. v0.3 adds one macro queue per engine, so a
// GEMM that is waiting for a busy GEMM engine no longer blocks an ATTN packet
// behind it.
//   * each engine has its own in-flight completion token register, and the
//     scoreboard has one retire port per engine (plus one for rejected packets)
//   * the two engine read port pairs are separate (GEMM: A/B, ATTN: Q/K), so the
//     store needs four byte read ports in total
//   * the single write port is arbitrated with GEMM priority; the ATTN engine
//     keeps the pending O word in a slot and drains it in any cycle the port is
//     granted, so the arbitration never stops its MAC loop
//   * `idle` waits for both engines and both macro queues, since either may
//     still be running or hold work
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
    parameter integer ATTN_S_MAX = isa_v01_pkg::ATTN_S_MAX,
    // 1 = MAC-pipelined GEMM (1 MAC/cycle), 0 = 2 cycles per MAC (A/B mode)
    parameter integer MAC_PIPE   = 1,
    // depth of the per-engine macro queue; 1 reproduces the v0.2 in-order issue
    // policy (the front-end waits for the engine), so the head-of-line effect can
    // be measured on the identical tree
    parameter integer MACQ_DEPTH = isa_v01_pkg::MACQ_DEPTH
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

    // verification trace: one stream per engine (both use the single write port)
    output logic                    mon_c_wr_en,
    output logic [ADDR_W-1:0]       mon_c_wr_addr,
    output logic [31:0]             mon_c_wr_data,
    output logic                    mon_o_wr_en,
    output logic [ADDR_W-1:0]       mon_o_wr_addr,
    output logic [31:0]             mon_o_wr_data,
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
    logic [TOK_W-1:0] g_issue_token, a_issue_token;
    logic             err_retire;
    logic [TOK_W-1:0] err_token;

    logic             gemm_idle, attn_idle;
    logic             gemm_start, attn_start;
    logic             gemm_tok_busy, attn_tok_busy;
    logic             gemm_q_empty, attn_q_empty;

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

    // ATTN byte read ports (separate from the GEMM pair)
    logic [7:0]       rd_a_data, rd_b_data;
    logic [7:0]       rd_q_data, rd_k_data;
    logic [31:0]      rd_c_data;

    logic             mem_wr_en;
    logic [ADDR_W-1:0] mem_wr_addr;
    logic [31:0]      mem_wr_data;
    logic             host_wr;
    logic             host_rd_en;
    logic             wr_gnt_attn;

    logic             complete_gemm, complete_attn;
    logic [TOK_W-1:0] gemm_tok_q, attn_tok_q;
    logic             error_sticky;

    // -------------------------------------------------------------------------
    // Complete-token publication: each engine retires the token it was started
    // with; a rejected packet retires its own token as well so that packets
    // depending on it cannot hang forever.
    //
    // The per-engine token registers are what makes concurrent macros legal: the
    // completion of the GEMM engine can never retire the ATTN engine's token.
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gemm_tok_q <= '0;
            attn_tok_q <= '0;
        end else begin
            // both engines can start in the same cycle, so each latches the head
            // token of its own macro queue
            if (gemm_start) gemm_tok_q <= g_issue_token;
            if (attn_start) attn_tok_q <= a_issue_token;
        end
    end

    assign complete_gemm = engine_done;
    assign complete_attn = attn_done;

    assign mon_complete       = complete_gemm | complete_attn | err_retire;
    assign mon_complete_token = complete_gemm ? gemm_tok_q :
                                (complete_attn ? attn_tok_q : err_token);

    assign gemm_idle = (engine_state == isa_v01_pkg::G_IDLE);
    assign attn_idle = (attn_state   == isa_v01_pkg::A_IDLE);
    // a queued macro may not start while its completion token is still owned by
    // the *other* in-flight macro (two macros must never share one token); the
    // own engine is idle by definition when its queue head is selected
    assign gemm_tok_busy = !attn_idle && (attn_tok_q == g_issue_token);
    assign attn_tok_busy = !engine_busy && (gemm_tok_q == a_issue_token);

    assign error       = error_sticky;
    assign busy        = !idle;
    // `idle` only asserts once every macro has retired AND the completion /
    // error-retirement pulse has been absorbed by the scoreboard, so a monitor
    // that stops on idle always observes the final token bitmap.
    wire engines_quiet = !engine_busy && !attn_busy && !engine_done && !attn_done;
    wire queues_quiet  = gemm_q_empty && attn_q_empty;
    assign idle        = !err_retire && engines_quiet && queues_quiet &&
                         (((fe_state == isa_v01_pkg::FE_IDLE) && pkt_empty) ||
                          (fe_state == isa_v01_pkg::FE_HALT));

    // -------------------------------------------------------------------------
    // Memory port assignment
    //
    // Reads are fully parallel (GEMM A/B + ATTN Q/K). The single write port is
    // arbitrated: host preload wins (it only happens while idle), then GEMM, then
    // ATTN. The ATTN store holds A_STORE until it is granted, so no O word is
    // ever lost.
    // -------------------------------------------------------------------------
    assign host_wr     = host_en && host_we;
    assign host_rd_en  = host_en && !host_we;
    assign wr_gnt_attn = !host_wr && !g_wr_c_en;

    assign mem_wr_en   = host_wr | g_wr_c_en | a_wr_o_en;
    assign mem_wr_addr = host_wr    ? host_addr :
                         (g_wr_c_en ? g_wr_c_addr : a_wr_o_addr);
    assign mem_wr_data = host_wr    ? host_wdata :
                         (g_wr_c_en ? g_wr_c_data : a_wr_o_data);

    assign mon_c_wr_en   = g_wr_c_en;
    assign mon_c_wr_addr = g_wr_c_addr;
    assign mon_c_wr_data = g_wr_c_data;
    assign mon_o_wr_en   = a_wr_o_en;
    assign mon_o_wr_addr = a_wr_o_addr;
    assign mon_o_wr_data = a_wr_o_data;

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
        .gemm_retire    (complete_gemm),
        .gemm_token     (gemm_tok_q),
        .attn_retire    (complete_attn),
        .attn_token     (attn_tok_q),
        .err_retire     (err_retire),
        .err_token      (err_token),
        .done_bitmap    (done_bitmap)
    );

    isa_v01_gemm #(
        .ADDR_W   (ADDR_W),
        .MAC_PIPE (MAC_PIPE)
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
        .rd_a_data  (rd_q_data),
        .rd_b_en    (a_rd_b_en),
        .rd_b_addr  (a_rd_b_addr),
        .rd_b_data  (rd_k_data),
        .wr_o_en    (a_wr_o_en),
        .wr_o_addr  (a_wr_o_addr),
        .wr_o_data  (a_wr_o_data),
        .wr_gnt     (wr_gnt_attn)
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
        .MEM_BYTES  (MEM_BYTES),
        .MACQ_DEPTH (MACQ_DEPTH)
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
        .err_retire   (err_retire),
        .err_token    (err_token),
        .gemm_idle    (gemm_idle),
        .attn_idle    (attn_idle),
        .gemm_start   (gemm_start),
        .attn_start   (attn_start),
        .gemm_token   (g_issue_token),
        .attn_token   (a_issue_token),
        .gemm_tok_busy(gemm_tok_busy),
        .attn_tok_busy(attn_tok_busy),
        .gemm_q_empty (gemm_q_empty),
        .attn_q_empty (attn_q_empty),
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
        .rd_a_en      (g_rd_a_en),
        .rd_a_addr    (g_rd_a_addr),
        .rd_a_data    (rd_a_data),
        .rd_b_en      (g_rd_b_en),
        .rd_b_addr    (g_rd_b_addr),
        .rd_b_data    (rd_b_data),
        .rd_q_en      (a_rd_a_en),
        .rd_q_addr    (a_rd_a_addr),
        .rd_q_data    (rd_q_data),
        .rd_k_en      (a_rd_b_en),
        .rd_k_addr    (a_rd_b_addr),
        .rd_k_data    (rd_k_data),
        .rd_c_en      (g_rd_c_en),
        .rd_c_addr    (g_rd_c_addr),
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
