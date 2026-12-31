`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// GEMM macro engine (int8 x int8 -> int32, single tile).
//
// One output element is produced by a sequential K loop:
//   G_ISSUE presents A[i][k] and B[k][j] to the memory read ports
//   G_ADD   consumes the data one cycle later and accumulates
//   G_STORE writes the 32-bit accumulator to C
// That is one MAC every two cycles; the pipeline is deliberately unpipelined so
// that the control sequence stays readable (see README "simplifications").
//
// GEMV is the same macro with M=1 (or N=1); there is no separate opcode.
//
// The M/N/K tile bound is enforced by isa_v01_frontend before the engine is
// started, so the engine itself only needs the loop counters.
// -----------------------------------------------------------------------------
module isa_v01_gemm #(
    parameter integer ADDR_W = isa_v01_pkg::ADDR_W
) (
    input  logic              clk,
    input  logic              rst_n,

    input  logic              start,
    input  logic [ADDR_W-1:0] base_a,
    input  logic [ADDR_W-1:0] base_b,
    input  logic [ADDR_W-1:0] base_c,
    input  logic [7:0]        m,
    input  logic [7:0]        n,
    input  logic [7:0]        k,
    input  logic [ADDR_W-1:0] stride_a,
    input  logic [ADDR_W-1:0] stride_b,
    input  logic [ADDR_W-1:0] stride_c,
    input  logic              accum,

    output logic              busy,
    output logic              done,
    output logic [2:0]        state,

    // memory A/B byte reads
    output logic              rd_a_en,
    output logic [ADDR_W-1:0] rd_a_addr,
    input  logic [7:0]        rd_a_data,
    output logic              rd_b_en,
    output logic [ADDR_W-1:0] rd_b_addr,
    input  logic [7:0]        rd_b_data,

    // memory C word read / write (byte addresses, word aligned)
    output logic              rd_c_en,
    output logic [ADDR_W-1:0] rd_c_addr,
    input  logic [31:0]       rd_c_data,
    output logic              wr_c_en,
    output logic [ADDR_W-1:0] wr_c_addr,
    output logic [31:0]       wr_c_data
);

    localparam [2:0] G_IDLE  = isa_v01_pkg::G_IDLE;
    localparam [2:0] G_LOAD  = isa_v01_pkg::G_LOAD;
    localparam [2:0] G_LOAD2 = isa_v01_pkg::G_LOAD2;
    localparam [2:0] G_ISSUE = isa_v01_pkg::G_ISSUE;
    localparam [2:0] G_ADD   = isa_v01_pkg::G_ADD;
    localparam [2:0] G_STORE = isa_v01_pkg::G_STORE;
    localparam [2:0] G_DONE  = isa_v01_pkg::G_DONE;

    logic [2:0]        state_q;
    logic [ADDR_W-1:0] base_a_q, base_b_q, base_c_q;
    logic [ADDR_W-1:0] stride_a_q, stride_b_q, stride_c_q;
    logic [ADDR_W-1:0] m_q, n_q, k_q;
    logic [ADDR_W-1:0] i_q, j_q, kk_q;
    logic              accum_q;
    logic signed [31:0] acc_q;

    assign state = state_q;

    // -------------------------------------------------------------------------
    // Address generation (combinational from the live loop indices). The bounds
    // check in the front-end guarantees these stay inside MEM_BYTES, so 16-bit
    // arithmetic cannot wrap on a legal descriptor.
    // -------------------------------------------------------------------------
    wire [ADDR_W-1:0] a_addr = base_a_q + (i_q * stride_a_q) + kk_q;
    wire [ADDR_W-1:0] b_addr = base_b_q + (kk_q * stride_b_q) + j_q;
    wire [ADDR_W-1:0] c_addr = base_c_q + (i_q * stride_c_q) + (j_q << 2);

    assign rd_a_en   = (state_q == G_ISSUE);
    assign rd_b_en   = (state_q == G_ISSUE);
    assign rd_a_addr = a_addr;
    assign rd_b_addr = b_addr;

    assign rd_c_en   = (state_q == G_LOAD);
    assign rd_c_addr = c_addr;

    assign wr_c_en   = (state_q == G_STORE);
    assign wr_c_addr = c_addr;
    assign wr_c_data = acc_q;

    wire signed [15:0] prod = $signed(rd_a_data) * $signed(rd_b_data);

    // -------------------------------------------------------------------------
    // Control
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q    <= G_IDLE;
            base_a_q   <= '0;
            base_b_q   <= '0;
            base_c_q   <= '0;
            stride_a_q <= '0;
            stride_b_q <= '0;
            stride_c_q <= '0;
            m_q        <= '0;
            n_q        <= '0;
            k_q        <= '0;
            i_q        <= '0;
            j_q        <= '0;
            kk_q       <= '0;
            accum_q    <= 1'b0;
            acc_q      <= '0;
            busy       <= 1'b0;
            done       <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state_q)
                G_IDLE: begin
                    if (start) begin
                        base_a_q   <= base_a;
                        base_b_q   <= base_b;
                        base_c_q   <= base_c;
                        stride_a_q <= stride_a;
                        stride_b_q <= stride_b;
                        stride_c_q <= stride_c;
                        m_q        <= ADDR_W'(m);
                        n_q        <= ADDR_W'(n);
                        k_q        <= ADDR_W'(k);
                        accum_q    <= accum;
                        i_q        <= '0;
                        j_q        <= '0;
                        kk_q       <= '0;
                        acc_q      <= '0;
                        busy       <= 1'b1;
                        state_q    <= accum ? G_LOAD : G_ISSUE;
                    end
                end

                G_LOAD: begin
                    // rd_c_en asserted for this cycle; data lands in G_LOAD2
                    state_q <= G_LOAD2;
                end

                G_LOAD2: begin
                    acc_q   <= rd_c_data;
                    state_q <= G_ISSUE;
                end

                G_ISSUE: begin
                    // A[i][k] / B[k][j] presented; data arrives in G_ADD
                    state_q <= G_ADD;
                end

                G_ADD: begin
                    acc_q <= acc_q + {{16{prod[15]}}, prod};
                    if (kk_q == k_q - ADDR_W'(1)) begin
                        state_q <= G_STORE;
                    end else begin
                        kk_q    <= kk_q + ADDR_W'(1);
                        state_q <= G_ISSUE;
                    end
                end

                G_STORE: begin
                    kk_q  <= '0;
                    acc_q <= '0;
                    if (j_q == n_q - ADDR_W'(1)) begin
                        j_q <= '0;
                        if (i_q == m_q - ADDR_W'(1)) begin
                            state_q <= G_DONE;
                        end else begin
                            i_q     <= i_q + ADDR_W'(1);
                            state_q <= accum_q ? G_LOAD : G_ISSUE;
                        end
                    end else begin
                        j_q     <= j_q + ADDR_W'(1);
                        state_q <= accum_q ? G_LOAD : G_ISSUE;
                    end
                end

                G_DONE: begin
                    busy    <= 1'b0;
                    done    <= 1'b1;
                    state_q <= G_IDLE;
                end

                default: begin
                    state_q <= G_IDLE;
                    busy    <= 1'b0;
                end
            endcase
        end
    end

endmodule
