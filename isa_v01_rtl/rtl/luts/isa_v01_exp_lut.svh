`timescale 1ns/1ps
// -----------------------------------------------------------------------------
// Fixed-point exponential LUT for the ISA v0.1 attention macro.
//
//   EXP_LUT[u] = round_half_up( 2^16 * exp(-u / 8) ),  u = 0 .. 63
//
// This file is the single source of truth for the softmax approximation: RTL
// uses it directly and scripts/gen_vectors.py parses these same literals to
// build the bit-exact golden model. Regenerate with:
//
//   python3 -c "import math;[print(i, math.floor(65536*math.exp(-i/8)+0.5))
//               for i in range(64)]"
//
// Properties: EXP_LUT[0] = 65536 (exactly 1.0 in Q16), the last entry is 25,
// so a normalisation sum can never be zero.
// -----------------------------------------------------------------------------
`ifndef ISA_V01_EXP_LUT_SVH
`define ISA_V01_EXP_LUT_SVH

// EXP_LUT_DEPTH = 64 entries, EXP_LUT_FRAC = 16 fractional bits (Q16).
function automatic [31:0] isa_v01_exp_lut(input logic [5:0] u);
    case (u)
            6'd0: isa_v01_exp_lut = 32'd65536;
            6'd1: isa_v01_exp_lut = 32'd57835;
            6'd2: isa_v01_exp_lut = 32'd51039;
            6'd3: isa_v01_exp_lut = 32'd45042;
            6'd4: isa_v01_exp_lut = 32'd39750;
            6'd5: isa_v01_exp_lut = 32'd35079;
            6'd6: isa_v01_exp_lut = 32'd30957;
            6'd7: isa_v01_exp_lut = 32'd27319;
            6'd8: isa_v01_exp_lut = 32'd24109;
            6'd9: isa_v01_exp_lut = 32'd21276;
            6'd10: isa_v01_exp_lut = 32'd18776;
            6'd11: isa_v01_exp_lut = 32'd16570;
            6'd12: isa_v01_exp_lut = 32'd14623;
            6'd13: isa_v01_exp_lut = 32'd12905;
            6'd14: isa_v01_exp_lut = 32'd11388;
            6'd15: isa_v01_exp_lut = 32'd10050;
            6'd16: isa_v01_exp_lut = 32'd8869;
            6'd17: isa_v01_exp_lut = 32'd7827;
            6'd18: isa_v01_exp_lut = 32'd6907;
            6'd19: isa_v01_exp_lut = 32'd6096;
            6'd20: isa_v01_exp_lut = 32'd5380;
            6'd21: isa_v01_exp_lut = 32'd4747;
            6'd22: isa_v01_exp_lut = 32'd4190;
            6'd23: isa_v01_exp_lut = 32'd3697;
            6'd24: isa_v01_exp_lut = 32'd3263;
            6'd25: isa_v01_exp_lut = 32'd2879;
            6'd26: isa_v01_exp_lut = 32'd2541;
            6'd27: isa_v01_exp_lut = 32'd2243;
            6'd28: isa_v01_exp_lut = 32'd1979;
            6'd29: isa_v01_exp_lut = 32'd1746;
            6'd30: isa_v01_exp_lut = 32'd1541;
            6'd31: isa_v01_exp_lut = 32'd1360;
            6'd32: isa_v01_exp_lut = 32'd1200;
            6'd33: isa_v01_exp_lut = 32'd1059;
            6'd34: isa_v01_exp_lut = 32'd935;
            6'd35: isa_v01_exp_lut = 32'd825;
            6'd36: isa_v01_exp_lut = 32'd728;
            6'd37: isa_v01_exp_lut = 32'd642;
            6'd38: isa_v01_exp_lut = 32'd567;
            6'd39: isa_v01_exp_lut = 32'd500;
            6'd40: isa_v01_exp_lut = 32'd442;
            6'd41: isa_v01_exp_lut = 32'd390;
            6'd42: isa_v01_exp_lut = 32'd344;
            6'd43: isa_v01_exp_lut = 32'd303;
            6'd44: isa_v01_exp_lut = 32'd268;
            6'd45: isa_v01_exp_lut = 32'd236;
            6'd46: isa_v01_exp_lut = 32'd209;
            6'd47: isa_v01_exp_lut = 32'd184;
            6'd48: isa_v01_exp_lut = 32'd162;
            6'd49: isa_v01_exp_lut = 32'd143;
            6'd50: isa_v01_exp_lut = 32'd127;
            6'd51: isa_v01_exp_lut = 32'd112;
            6'd52: isa_v01_exp_lut = 32'd99;
            6'd53: isa_v01_exp_lut = 32'd87;
            6'd54: isa_v01_exp_lut = 32'd77;
            6'd55: isa_v01_exp_lut = 32'd68;
            6'd56: isa_v01_exp_lut = 32'd60;
            6'd57: isa_v01_exp_lut = 32'd53;
            6'd58: isa_v01_exp_lut = 32'd47;
            6'd59: isa_v01_exp_lut = 32'd41;
            6'd60: isa_v01_exp_lut = 32'd36;
            6'd61: isa_v01_exp_lut = 32'd32;
            6'd62: isa_v01_exp_lut = 32'd28;
            6'd63: isa_v01_exp_lut = 32'd25;
        default: isa_v01_exp_lut = 32'd25;
    endcase
endfunction

`endif
