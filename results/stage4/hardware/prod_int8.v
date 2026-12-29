module prod_int8(input signed [7:0] a, input signed [7:0] w, output signed [15:0] p);
  assign p = a * w;
endmodule
