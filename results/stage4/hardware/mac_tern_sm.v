module mac_tern_sm(input signed [7:0] a, input [1:0] w, input signed [23:0] acc,
                   output signed [23:0] y);
  wire nz = w[0]; wire s = w[1] & w[0];
  wire signed [8:0] ae = a;
  wire signed [8:0] t = nz ? (ae ^ {9{s}}) : 9'sd0;
  assign y = acc + {{15{t[8]}}, t} + s;
endmodule
