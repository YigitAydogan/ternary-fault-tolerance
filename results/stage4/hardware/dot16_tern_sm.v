module dot16_tern_sm(input [127:0] A, input [31:0] W,
                         input signed [23:0] acc, output reg signed [23:0] y);
  integer i;
  reg signed [8:0] t; reg s; reg nz;
  always @* begin
    y = acc;
    for (i = 0; i < 16; i = i + 1) begin
      nz = W[2*i]; s = W[2*i] & W[2*i+1];
      t = nz ? ($signed({A[i*8+7], A[i*8 +: 8]}) ^ {9{s}}) : 9'sd0;
      y = y + {{15{t[8]}}, t} + s;
    end
  end
endmodule
