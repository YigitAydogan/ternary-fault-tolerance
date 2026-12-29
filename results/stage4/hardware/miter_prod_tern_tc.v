module miter_prod_tern_tc(input [127:0] A, input [31:0] W, input signed [7:0] a, input [1:0] w, input signed [23:0] acc, output ok);
  wire signed [9:0] y1, y2; ref_ptc r(a, w, y1); prod_tern_tc d(a, w, y2);
  assign ok = (y1 == y2);
endmodule
