module dot16_int4(input [127:0] A, input [63:0] W,
                     input signed [23:0] acc, output reg signed [23:0] y);
  integer i;
  always @* begin
    y = acc;
    for (i = 0; i < 16; i = i + 1)
      y = y + $signed(A[i*8 +: 8]) * $signed(W[i*4 +: 4]);
  end
endmodule
