`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// GEMM macro engine (int8 x int8 -> int32, single tile).
//
// MAC pipeline (MAC_PIPE=1, default): the address issue of beat k+1 and the
// multiply-accumulate of beat k happen in the same cycle, so a K-long reduction
// costs K cycles instead of 2K:
//
//   G_PRIME  issue A[i][0], B[0][j]
//   G_MAC    acc += A[i][k] * B[k][j]      (data of the previous issue)
//            issue A[i][k+1], B[k+1][j]    (or the next element's beat 0)
//
// The last beat of an element issues the first beat of the *next* element, and
// the finished accumulator is written one cycle later - in the first G_MAC cycle
// of that next element - so the write costs no extra cycle either. Steady state
// is exactly K cycles per output element, i.e. 1 MAC/cycle, with the *same* two
// byte read ports, one C read port and one C write port as before.
//
// MAC_PIPE=0 keeps the arithmetic and the k order identical but alternates
// issue/accumulate, reproducing the old 2-cycle-per-MAC schedule. It exists so
// that the throughput testbench can separate the effect of the MAC pipeline from
// the effect of per-engine issue; both modes are bit-exact.
//
// GEMV is the same macro with M=1 (or N=1); there is no separate opcode.
//
// The C word write port is shared with the ATTN engine. GEMM owns the port (it
// never stalls); the ATTN store waits for a grant (see isa_v01_top).
//
// The M/N/K tile bound is enforced by isa_v01_frontend before the engine is
// started, so the engine itself only needs the loop counters.
// -----------------------------------------------------------------------------
module isa_v01_gemm #(
    parameter integer ADDR_W   = isa_v01_pkg::ADDR_W,
    // 1 = pipelined issue/MAC (1 MAC/cycle), 0 = 2 cycles per MAC (A/B mode)
    parameter integer MAC_PIPE = 1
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
    localparam [2:0] G_PRIME = isa_v01_pkg::G_PRIME;
    localparam [2:0] G_MAC   = isa_v01_pkg::G_MAC;
    localparam [2:0] G_STORE = isa_v01_pkg::G_STORE;
    localparam [2:0] G_DONE  = isa_v01_pkg::G_DONE;

    logic [2:0]        state_q;
    logic [ADDR_W-1:0] base_a_q, base_b_q, base_c_q;
    logic [ADDR_W-1:0] stride_a_q, stride_b_q, stride_c_q;
    logic [ADDR_W-1:0] m_q, n_q, k_q;
    logic [ADDR_W-1:0] i_q, j_q, kk_q;
    logic              accum_q;
    logic signed [31:0] acc_q;
    logic [ADDR_W-1:0] c_res_q;      // C address of the result sitting in acc_q
    logic              res_valid_q;  // acc_q holds a result that still needs a write
    logic              ph_q;         // MAC_PIPE=0 only: 1 = data outstanding

    assign state = state_q;

    // -------------------------------------------------------------------------
    // Element / beat position
    // -------------------------------------------------------------------------
    wire with_pipe  = (MAC_PIPE != 0);
    wire last_k     = (kk_q == k_q - ADDR_W'(1));
    wire last_j     = (j_q == n_q - ADDR_W'(1));
    wire last_i     = (i_q == m_q - ADDR_W'(1));
    wire macro_last = last_k && last_j && last_i;

    wire [ADDR_W-1:0] i_nx = last_j ? (i_q + ADDR_W'(1)) : i_q;
    wire [ADDR_W-1:0] j_nx = last_j ? '0 : (j_q + ADDR_W'(1));

    wire [ADDR_W-1:0] c_cur = base_c_q + (i_q * stride_c_q) + (j_q << 2);
    wire [ADDR_W-1:0] c_nx  = base_c_q + (i_nx * stride_c_q) + (j_nx << 2);

    // -------------------------------------------------------------------------
    // Address generation. a_cur/b_cur address the beat being consumed, the issue
    // side looks one beat ahead (or at beat 0 of the next element).
    // -------------------------------------------------------------------------
    wire [ADDR_W-1:0] a_cur = base_a_q + (i_q * stride_a_q) + kk_q;
    wire [ADDR_W-1:0] b_cur = base_b_q + (kk_q * stride_b_q) + j_q;

    wire issue_next_elem = with_pipe && last_k;
    wire [ADDR_W-1:0] a_issue = issue_next_elem ? (base_a_q + (i_nx * stride_a_q)) :
                                (with_pipe ? (a_cur + ADDR_W'(1)) : a_cur);
    wire [ADDR_W-1:0] b_issue = issue_next_elem ? (base_b_q + j_nx) :
                                (with_pipe ? (b_cur + stride_b_q) : b_cur);

    // one consume per issued beat; one issue per MAC cycle (MAC_PIPE=1), or on
    // the alternate cycle (MAC_PIPE=0)
    wire do_consume = with_pipe || ph_q;
    wire do_issue   = with_pipe ? !macro_last : !ph_q;

    assign rd_a_en   = (state_q == G_PRIME) || ((state_q == G_MAC) && do_issue);
    assign rd_a_addr = (state_q == G_PRIME) ? (base_a_q + (i_q * stride_a_q)) : a_issue;
    assign rd_b_en   = (state_q == G_PRIME) || ((state_q == G_MAC) && do_issue);
    assign rd_b_addr = (state_q == G_PRIME) ? (base_b_q + j_q) : b_issue;

    // accumulate read-back: once before the first element, then once per element
    // boundary, overlapping with the last beat of the previous element
    assign rd_c_en   = (state_q == G_LOAD) ||
                       ((state_q == G_MAC) && do_consume && accum_q && last_k && !macro_last);
    assign rd_c_addr = (state_q == G_LOAD) ? c_cur : c_nx;

    // the finished element of the previous round is written in the first G_MAC
    // cycle of the next one (the accumulator is still the old value on this edge)
    assign wr_c_en   = ((state_q == G_MAC) && do_consume && (kk_q == {ADDR_W{1'b0}}) && res_valid_q) ||
                       (state_q == G_STORE);
    assign wr_c_addr = c_res_q;
    assign wr_c_data = acc_q;

    wire signed [15:0] prod     = $signed(rd_a_data) * $signed(rd_b_data);
    wire signed [31:0] prod_ext = {{16{prod[15]}}, prod};
    wire signed [31:0] base_val = accum_q ? $signed(rd_c_data) : 32'sd0;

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
            c_res_q    <= '0;
            res_valid_q<= 1'b0;
            ph_q       <= 1'b0;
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
                        c_res_q    <= '0;
                        res_valid_q<= 1'b0;
                        ph_q       <= 1'b1;      // G_PRIME leaves one beat in flight
                        busy       <= 1'b1;
                        state_q    <= accum ? G_LOAD : G_PRIME;
                    end
                end

                G_LOAD: begin
                    // rd_c_en asserted for this cycle; data lands in G_LOAD2
                    state_q <= G_LOAD2;
                end

                G_LOAD2: begin
                    state_q <= G_PRIME;
                end

                G_PRIME: begin
                    // A[i][0] / B[0][j] issued; data arrives in the first G_MAC
                    state_q <= G_MAC;
                end

                G_MAC: begin
                    if (do_consume) begin
                        if (kk_q == {ADDR_W{1'b0}}) acc_q <= base_val + prod_ext;
                        else                       acc_q <= acc_q + prod_ext;

                        if (last_k) begin
                            kk_q        <= '0;
                            c_res_q     <= c_cur;
                            res_valid_q <= 1'b1;
                            if (macro_last) begin
                                state_q <= G_STORE;
                            end else begin
                                i_q <= i_nx;
                                j_q <= j_nx;
                            end
                        end else begin
                            kk_q <= kk_q + ADDR_W'(1);
                        end

                        if (!with_pipe) ph_q <= 1'b0;
                    end else begin
                        ph_q <= 1'b1;
                    end
                end

                G_STORE: begin
                    state_q <= G_DONE;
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
