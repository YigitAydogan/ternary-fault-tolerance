module mac_int8(input signed [7:0] a, input signed [7:0] w, input signed [23:0] acc,
                output signed [23:0] y);
  assign y = acc + a * w;
endmodule
