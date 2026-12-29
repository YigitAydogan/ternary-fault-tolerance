module ref_sm(input signed [7:0] a, input [1:0] w, input signed [23:0] acc, output signed [23:0] y);
  wire signed [23:0] ae = a;
  assign y = (w == 2'b01) ? acc + ae : (w == 2'b11) ? acc - ae : acc;
endmodule
module ref_tc(input signed [7:0] a, input [1:0] w, input signed [23:0] acc, output signed [23:0] y);
  wire signed [23:0] ae = a;
  assign y = (w == 2'b01) ? acc + ae : (w == 2'b11) ? acc - ae : (w == 2'b10) ? acc - 2 * ae : acc;
endmodule
module ref_psm(input signed [7:0] a, input [1:0] w, output signed [8:0] p);
  wire signed [8:0] ae = a;
  assign p = (w == 2'b01) ? ae : (w == 2'b11) ? -ae : 9'sd0;
endmodule
module ref_ptc(input signed [7:0] a, input [1:0] w, output signed [9:0] p);
  wire signed [9:0] ae = a;
  assign p = (w == 2'b01) ? ae : (w == 2'b11) ? -ae : (w == 2'b10) ? -2 * ae : 10'sd0;
endmodule
module ref_dot(input [127:0] A, input [31:0] W, input signed [23:0] acc,
               output reg signed [23:0] y);
  integer i; reg signed [23:0] ae;
  always @* begin
    y = acc;
    for (i = 0; i < 16; i = i + 1) begin
      ae = $signed(A[i*8 +: 8]);
      if (W[2*i +: 2] == 2'b01) y = y + ae; else if (W[2*i +: 2] == 2'b11) y = y - ae;
    end
  end
endmodule
