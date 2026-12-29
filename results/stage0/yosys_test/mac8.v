module mac8(input signed [7:0] a, input signed [7:0] b, input signed [19:0] acc,
            output signed [19:0] y);
  assign y = acc + a * b;
endmodule
