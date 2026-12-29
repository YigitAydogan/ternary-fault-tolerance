module prod_int4(input signed [7:0] a, input signed [3:0] w, output signed [11:0] p);
  assign p = a * w;
endmodule
