module miter_mac_tern_sm(input [127:0] A, input [31:0] W, input signed [7:0] a, input [1:0] w, input signed [23:0] acc, output ok);
  wire signed [23:0] y1, y2; ref_sm r(a, w, acc, y1); mac_tern_sm d(a, w, acc, y2);
  assign ok = (y1 == y2);
endmodule
