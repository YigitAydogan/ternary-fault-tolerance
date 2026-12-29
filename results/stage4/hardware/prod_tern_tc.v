module prod_tern_tc(input signed [7:0] a, input [1:0] w, output reg signed [9:0] p);
  wire signed [9:0] ae = a;
  always @* case (w)
    2'b00: p = 10'sd0;
    2'b01: p = ae;
    2'b11: p = -ae;
    default: p = -(ae <<< 1);
  endcase
endmodule
