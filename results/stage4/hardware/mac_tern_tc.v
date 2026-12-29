module mac_tern_tc(input signed [7:0] a, input [1:0] w, input signed [23:0] acc,
                   output signed [23:0] y);
  wire neg = w[1]; wire nz = w[0] | w[1]; wire dbl = w[1] & ~w[0];
  wire signed [9:0] ae = a;
  wire signed [9:0] m = dbl ? (ae <<< 1) : ae;
  wire signed [9:0] t = nz ? (m ^ {10{neg}}) : 10'sd0;
  assign y = acc + {{14{t[9]}}, t} + (neg & nz);
endmodule
