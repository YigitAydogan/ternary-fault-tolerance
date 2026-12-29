module prod_tern_sm(input signed [7:0] a, input [1:0] w, output signed [8:0] p);
  wire signed [8:0] ae = a;
  assign p = w[0] ? (w[1] ? -ae : ae) : 9'sd0;
endmodule
