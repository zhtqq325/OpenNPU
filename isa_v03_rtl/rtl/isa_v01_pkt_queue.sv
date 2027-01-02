`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// Packet queue: PKT_DEPTH entries of 64 B, push from the host/scoreboard side,
// pop from the front-end. The head entry is visible combinationally because the
// queue lives in flops (it models the packet fifo of the control core, not a
// DRAM ring).
// -----------------------------------------------------------------------------
module isa_v01_pkt_queue #(
    parameter integer PKT_W   = isa_v01_pkg::PKT_W,
    parameter integer DEPTH   = isa_v01_pkg::PKT_DEPTH,
    parameter integer CNT_W   = isa_v01_pkg::PKT_CNT_W
) (
    input  logic             clk,
    input  logic             rst_n,

    input  logic             push,
    input  logic [PKT_W-1:0] push_data,

    input  logic             pop,
    output logic [PKT_W-1:0] head_data,

    output logic [CNT_W-1:0] count,
    output logic             empty,
    output logic             full
);

    localparam integer IDX_W   = (DEPTH > 1) ? $clog2(DEPTH) : 1;
    localparam [CNT_W-1:0] DEPTH_C = CNT_W'(DEPTH);
    localparam [CNT_W-1:0] LAST_C  = CNT_W'(DEPTH - 1);

    logic [PKT_W-1:0] q [0:DEPTH-1];
    logic [CNT_W-1:0] head, tail;

    assign empty     = (count == '0);
    assign full      = (count == DEPTH_C);
    assign head_data = q[head[IDX_W-1:0]];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            head  <= '0;
            tail  <= '0;
            count <= '0;
        end else begin
            if (push && !full) begin
                q[tail[IDX_W-1:0]] <= push_data;
                tail <= (tail == LAST_C) ? '0 : tail + 1'b1;
            end
            if (pop && !empty) begin
                head <= (head == LAST_C) ? '0 : head + 1'b1;
            end
            case ({push && !full, pop && !empty})
                2'b10:   count <= count + 1'b1;
                2'b01:   count <= count - 1'b1;
                default: count <= count;
            endcase
        end
    end

endmodule
