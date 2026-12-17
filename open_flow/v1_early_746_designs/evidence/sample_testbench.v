module mbist_top(clk, rst_n, bist_start, bist_done, bist_fail, f0_we0, f0_wa0, f0_wd0, f0_we1, f0_wa1, f0_wd1, f0_re0, f0_ra0, f0_rd0, f0_re1, f0_ra1, f0_rd1, f1_we0, f1_wa0, f1_wd0, f1_we1, f1_wa1, f1_wd1, f1_re0, f1_ra0, f1_rd0, f1_re1, f1_ra1, f1_rd1, f2_we0, f2_wa0, f2_wd0, f2_wm0, f2_we1, f2_wa1, f2_wd1, f2_wm1, f2_re0, f2_ra0, f2_rd0, f2_re1, f2_ra1, f2_rd1, x0_we0, x0_wa0, x0_wd0, x0_we1, x0_wa1, x0_wd1, x0_re0, x0_ra0, x0_rd0, x0_re1, x0_ra1, x0_rd1);
  input clk, rst_n, bist_start;
  output bist_done;
  output bist_fail;
  input f0_we0;
  input [5:0] f0_wa0;
  input [7:0] f0_wd0;
  input f0_we1;
  input [5:0] f0_wa1;
  input [7:0] f0_wd1;
  input f0_re0;
  input [5:0] f0_ra0;
  output [7:0] f0_rd0;
  input f0_re1;
  input [5:0] f0_ra1;
  output [7:0] f0_rd1;
  input f1_we0;
  input [5:0] f1_wa0;
  input [7:0] f1_wd0;
  input f1_we1;
  input [5:0] f1_wa1;
  input [7:0] f1_wd1;
  input f1_re0;
  input [5:0] f1_ra0;
  output [7:0] f1_rd0;
  input f1_re1;
  input [5:0] f1_ra1;
  output [7:0] f1_rd1;
  input f2_we0;
  input [5:0] f2_wa0;
  input [7:0] f2_wd0;
  input [7:0] f2_wm0;
  input f2_we1;
  input [5:0] f2_wa1;
  input [7:0] f2_wd1;
  input [7:0] f2_wm1;
  input f2_re0;
  input [5:0] f2_ra0;
  output [7:0] f2_rd0;
  input f2_re1;
  input [5:0] f2_ra1;
  output [7:0] f2_rd1;
  input x0_we0;
  input [5:0] x0_wa0;
  input [7:0] x0_wd0;
  input x0_we1;
  input [5:0] x0_wa1;
  input [7:0] x0_wd1;
  input x0_re0;
  input [5:0] x0_ra0;
  output [7:0] x0_rd0;
  input x0_re1;
  input [5:0] x0_ra1;
  output [7:0] x0_rd1;
  MEM_R xm0(.clk(clk), .we0(x0_we0), .wa0(x0_wa0), .wd0(x0_wd0), .wm0({8{1'b1}}), .we1(x0_we1), .wa1(x0_wa1), .wd1(x0_wd1), .wm1({8{1'b1}}), .re0(x0_re0), .ra0(x0_ra0), .rd0(x0_rd0), .re1(x0_re1), .ra1(x0_ra1), .rd1(x0_rd1));
  // ---------------- controller 0: 2 memories ----------------
  reg run0, fin0, fin0_q, fin0_qq;
  reg [0:0] mi0;
  reg [2:0] el0;
  reg [1:0] sp0;
  reg [5:0] ad0;
  reg dr0;
  reg isw0, dbit0, wpt0; reg [1:0] last0;
  always @* begin
    isw0=1'b0; dbit0=1'b0; wpt0=1'b0;
    case ({el0, sp0})
      {3'd0, 2'd0}: begin isw0=1'b1; dbit0=1'b0; wpt0=1'b0; end
      {3'd0, 2'd1}: begin isw0=1'b1; dbit0=1'b0; wpt0=1'b1; end
      {3'd1, 2'd0}: begin isw0=1'b0; dbit0=1'b0; wpt0=1'b0; end
      {3'd1, 2'd1}: begin isw0=1'b1; dbit0=1'b1; wpt0=1'b0; end
      {3'd1, 2'd2}: begin isw0=1'b1; dbit0=1'b1; wpt0=1'b1; end
      {3'd2, 2'd0}: begin isw0=1'b0; dbit0=1'b1; wpt0=1'b0; end
      {3'd2, 2'd1}: begin isw0=1'b1; dbit0=1'b0; wpt0=1'b0; end
      {3'd2, 2'd2}: begin isw0=1'b1; dbit0=1'b0; wpt0=1'b1; end
      {3'd3, 2'd0}: begin isw0=1'b0; dbit0=1'b0; wpt0=1'b0; end
      {3'd3, 2'd1}: begin isw0=1'b1; dbit0=1'b1; wpt0=1'b0; end
      {3'd3, 2'd2}: begin isw0=1'b1; dbit0=1'b1; wpt0=1'b1; end
      {3'd4, 2'd0}: begin isw0=1'b0; dbit0=1'b1; wpt0=1'b0; end
      {3'd4, 2'd1}: begin isw0=1'b1; dbit0=1'b0; wpt0=1'b0; end
      {3'd4, 2'd2}: begin isw0=1'b1; dbit0=1'b0; wpt0=1'b1; end
      {3'd5, 2'd0}: begin isw0=1'b0; dbit0=1'b0; wpt0=1'b0; end
      default: ;
    endcase
    case (el0)
      3'd0: last0 = 2'd1;
      3'd1: last0 = 2'd2;
      3'd2: last0 = 2'd2;
      3'd3: last0 = 2'd2;
      3'd4: last0 = 2'd2;
      3'd5: last0 = 2'd0;
      default: last0 = 2'd0;
    endcase
  end
  wire step_end0 = (sp0 == last0);
  wire addr_end0 = dr0 ? (ad0 == 6'd0) : (ad0 == 6'd63);
  wire elem_end0 = step_end0 & addr_end0;
  wire mem_end0 = elem_end0 & (el0 == 3'd5);
  wire last_mem0 = (mi0 == 1'd1);
  wire [2:0] nel0 = el0 + 3'd1;
  wire ndr0 = (nel0 >= 3'd3);
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin run0<=0; fin0<=0; fin0_q<=0; fin0_qq<=0; mi0<=0; el0<=0; sp0<=0; ad0<=0; dr0<=0; end
    else begin
      fin0_q <= fin0; fin0_qq <= fin0_q;
      if (!run0 && !fin0) begin if (bist_start) begin run0<=1; mi0<=0; el0<=0; sp0<=0; ad0<=0; dr0<=0; end end
      else if (run0) begin
        if (!step_end0) sp0 <= sp0 + 1'b1;
        else begin
          sp0 <= 0;
          if (!addr_end0) ad0 <= dr0 ? ad0 - 1'b1 : ad0 + 1'b1;
          else if (!mem_end0) begin el0 <= nel0; dr0 <= ndr0; ad0 <= ndr0 ? 6'd63 : 6'd0; end
          else if (!last_mem0) begin mi0 <= mi0 + 1'b1; el0 <= 0; dr0 <= 0; ad0 <= 0; end
          else begin run0 <= 0; fin0 <= 1; end
        end
      end
    end
  end
  reg rq0, eq0; reg [0:0] mq0;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin rq0<=0; eq0<=0; mq0<=0; end
    else begin rq0 <= run0 & ~isw0; eq0 <= dbit0; mq0 <= mi0; end
  end
  // memory 0 (SRAM) collar
  wire b0_we0 = ((mi0 == 1'd0) & run0) & isw0 & (wpt0 == 1'b0);
  wire m0_we0 = run0 ? b0_we0 : f0_we0;
  wire [5:0] m0_wa0 = run0 ? ad0 : f0_wa0;
  wire [7:0] m0_wd0 = run0 ? {8{dbit0}} : f0_wd0;
  wire b0_we1 = ((mi0 == 1'd0) & run0) & isw0 & (wpt0 == 1'b1);
  wire m0_we1 = run0 ? b0_we1 : f0_we1;
  wire [5:0] m0_wa1 = run0 ? ad0 : f0_wa1;
  wire [7:0] m0_wd1 = run0 ? {8{dbit0}} : f0_wd1;
  wire m0_re0 = run0 ? (((mi0 == 1'd0) & run0) & ~isw0) : f0_re0;
  wire [5:0] m0_ra0 = run0 ? ad0 : f0_ra0;
  wire [7:0] r0_0;
  assign f0_rd0 = r0_0;
  wire m0_re1 = run0 ? (((mi0 == 1'd0) & run0) & ~isw0) : f0_re1;
  wire [5:0] m0_ra1 = run0 ? ad0 : f0_ra1;
  wire [7:0] r0_1;
  assign f0_rd1 = r0_1;
  MEM_S xm_k0(.clk(clk), .we0(m0_we0), .wa0(m0_wa0), .wd0(m0_wd0), .we1(m0_we1), .wa1(m0_wa1), .wd1(m0_wd1), .re0(m0_re0), .ra0(m0_ra0), .rd0(r0_0), .re1(m0_re1), .ra1(m0_ra1), .rd1(r0_1));
  reg fail0;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) fail0 <= 1'b0;
    else if (rq0 && mq0 == 1'd0 && ((r0_0 != {8{eq0}}) | (r0_1 != {8{eq0}}))) fail0 <= 1'b1;
  end
  // memory 2 (RF) collar
  wire b2_we0 = ((mi0 == 1'd1) & run0) & isw0 & (wpt0 == 1'b0);
  wire m2_we0 = run0 ? b2_we0 : f2_we0;
  wire [5:0] m2_wa0 = run0 ? ad0 : f2_wa0;
  wire [7:0] m2_wd0 = run0 ? {8{dbit0}} : f2_wd0;
  wire [7:0] m2_wm0 = run0 ? {8{1'b1}} : f2_wm0;
  wire b2_we1 = ((mi0 == 1'd1) & run0) & isw0 & (wpt0 == 1'b1);
  wire m2_we1 = run0 ? b2_we1 : f2_we1;
  wire [5:0] m2_wa1 = run0 ? ad0 : f2_wa1;
  wire [7:0] m2_wd1 = run0 ? {8{dbit0}} : f2_wd1;
  wire [7:0] m2_wm1 = run0 ? {8{1'b1}} : f2_wm1;
  wire m2_re0 = run0 ? (((mi0 == 1'd1) & run0) & ~isw0) : f2_re0;
  wire [5:0] m2_ra0 = run0 ? ad0 : f2_ra0;
  wire [7:0] r2_0;
  assign f2_rd0 = r2_0;
  wire m2_re1 = run0 ? (((mi0 == 1'd1) & run0) & ~isw0) : f2_re1;
  wire [5:0] m2_ra1 = run0 ? ad0 : f2_ra1;
  wire [7:0] r2_1;
  assign f2_rd1 = r2_1;
  MEM_R xm_k2(.clk(clk), .we0(m2_we0), .wa0(m2_wa0), .wd0(m2_wd0), .wm0(m2_wm0), .we1(m2_we1), .wa1(m2_wa1), .wd1(m2_wd1), .wm1(m2_wm1), .re0(m2_re0), .ra0(m2_ra0), .rd0(r2_0), .re1(m2_re1), .ra1(m2_ra1), .rd1(r2_1));
  reg fail2;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) fail2 <= 1'b0;
    else if (rq0 && mq0 == 1'd1 && ((r2_0 != {8{eq0}}) | (r2_1 != {8{eq0}}))) fail2 <= 1'b1;
  end
  // ---------------- controller 1: 1 memories ----------------
  reg run1, fin1, fin1_q, fin1_qq;
  reg [0:0] mi1;
  reg [2:0] el1;
  reg [1:0] sp1;
  reg [5:0] ad1;
  reg dr1;
  reg isw1, dbit1, wpt1; reg [1:0] last1;
  always @* begin
    isw1=1'b0; dbit1=1'b0; wpt1=1'b0;
    case ({el1, sp1})
      {3'd0, 2'd0}: begin isw1=1'b1; dbit1=1'b0; wpt1=1'b0; end
      {3'd0, 2'd1}: begin isw1=1'b1; dbit1=1'b0; wpt1=1'b1; end
      {3'd1, 2'd0}: begin isw1=1'b0; dbit1=1'b0; wpt1=1'b0; end
      {3'd1, 2'd1}: begin isw1=1'b1; dbit1=1'b1; wpt1=1'b0; end
      {3'd1, 2'd2}: begin isw1=1'b1; dbit1=1'b1; wpt1=1'b1; end
      {3'd2, 2'd0}: begin isw1=1'b0; dbit1=1'b1; wpt1=1'b0; end
      {3'd2, 2'd1}: begin isw1=1'b1; dbit1=1'b0; wpt1=1'b0; end
      {3'd2, 2'd2}: begin isw1=1'b1; dbit1=1'b0; wpt1=1'b1; end
      {3'd3, 2'd0}: begin isw1=1'b0; dbit1=1'b0; wpt1=1'b0; end
      {3'd3, 2'd1}: begin isw1=1'b1; dbit1=1'b1; wpt1=1'b0; end
      {3'd3, 2'd2}: begin isw1=1'b1; dbit1=1'b1; wpt1=1'b1; end
      {3'd4, 2'd0}: begin isw1=1'b0; dbit1=1'b1; wpt1=1'b0; end
      {3'd4, 2'd1}: begin isw1=1'b1; dbit1=1'b0; wpt1=1'b0; end
      {3'd4, 2'd2}: begin isw1=1'b1; dbit1=1'b0; wpt1=1'b1; end
      {3'd5, 2'd0}: begin isw1=1'b0; dbit1=1'b0; wpt1=1'b0; end
      default: ;
    endcase
    case (el1)
      3'd0: last1 = 2'd1;
      3'd1: last1 = 2'd2;
      3'd2: last1 = 2'd2;
      3'd3: last1 = 2'd2;
      3'd4: last1 = 2'd2;
      3'd5: last1 = 2'd0;
      default: last1 = 2'd0;
    endcase
  end
  wire step_end1 = (sp1 == last1);
  wire addr_end1 = dr1 ? (ad1 == 6'd0) : (ad1 == 6'd63);
  wire elem_end1 = step_end1 & addr_end1;
  wire mem_end1 = elem_end1 & (el1 == 3'd5);
  wire last_mem1 = (mi1 == 1'd0);
  wire [2:0] nel1 = el1 + 3'd1;
  wire ndr1 = (nel1 >= 3'd3);
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin run1<=0; fin1<=0; fin1_q<=0; fin1_qq<=0; mi1<=0; el1<=0; sp1<=0; ad1<=0; dr1<=0; end
    else begin
      fin1_q <= fin1; fin1_qq <= fin1_q;
      if (!run1 && !fin1) begin if (bist_start) begin run1<=1; mi1<=0; el1<=0; sp1<=0; ad1<=0; dr1<=0; end end
      else if (run1) begin
        if (!step_end1) sp1 <= sp1 + 1'b1;
        else begin
          sp1 <= 0;
          if (!addr_end1) ad1 <= dr1 ? ad1 - 1'b1 : ad1 + 1'b1;
          else if (!mem_end1) begin el1 <= nel1; dr1 <= ndr1; ad1 <= ndr1 ? 6'd63 : 6'd0; end
          else if (!last_mem1) begin mi1 <= mi1 + 1'b1; el1 <= 0; dr1 <= 0; ad1 <= 0; end
          else begin run1 <= 0; fin1 <= 1; end
        end
      end
    end
  end
  reg rq1, eq1; reg [0:0] mq1;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin rq1<=0; eq1<=0; mq1<=0; end
    else begin rq1 <= run1 & ~isw1; eq1 <= dbit1; mq1 <= mi1; end
  end
  // memory 1 (SRAM) collar
  wire b1_we0 = ((mi1 == 1'd0) & run1) & isw1 & (wpt1 == 1'b0);
  wire m1_we0 = run1 ? b1_we0 : f1_we0;
  wire [5:0] m1_wa0 = run1 ? ad1 : f1_wa0;
  wire [7:0] m1_wd0 = run1 ? {8{dbit1}} : f1_wd0;
  wire b1_we1 = ((mi1 == 1'd0) & run1) & isw1 & (wpt1 == 1'b1);
  wire m1_we1 = run1 ? b1_we1 : f1_we1;
  wire [5:0] m1_wa1 = run1 ? ad1 : f1_wa1;
  wire [7:0] m1_wd1 = run1 ? {8{dbit1}} : f1_wd1;
  wire m1_re0 = run1 ? (((mi1 == 1'd0) & run1) & ~isw1) : f1_re0;
  wire [5:0] m1_ra0 = run1 ? ad1 : f1_ra0;
  wire [7:0] r1_0;
  assign f1_rd0 = r1_0;
  wire m1_re1 = run1 ? (((mi1 == 1'd0) & run1) & ~isw1) : f1_re1;
  wire [5:0] m1_ra1 = run1 ? ad1 : f1_ra1;
  wire [7:0] r1_1;
  assign f1_rd1 = r1_1;
  MEM_S xm_k1(.clk(clk), .we0(m1_we0), .wa0(m1_wa0), .wd0(m1_wd0), .we1(m1_we1), .wa1(m1_wa1), .wd1(m1_wd1), .re0(m1_re0), .ra0(m1_ra0), .rd0(r1_0), .re1(m1_re1), .ra1(m1_ra1), .rd1(r1_1));
  reg fail1;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) fail1 <= 1'b0;
    else if (rq1 && mq1 == 1'd0 && ((r1_0 != {8{eq1}}) | (r1_1 != {8{eq1}}))) fail1 <= 1'b1;
  end
  assign bist_done = fin0_qq & fin1_qq;
  assign bist_fail = fail0 | fail2 | fail1;
endmodule
module MEM_S(clk, we0, wa0, wd0, we1, wa1, wd1, re0, ra0, rd0, re1, ra1, rd1);
  input clk;
  input we0; input [5:0] wa0; input [7:0] wd0;
  input we1; input [5:0] wa1; input [7:0] wd1;
  input re0; input [5:0] ra0; output reg [7:0] rd0;
  input re1; input [5:0] ra1; output reg [7:0] rd1;
  reg [7:0] mem [0:63];
  always @(posedge clk) begin
    if (we0) mem[wa0] <= wd0;
    if (we1) mem[wa1] <= wd1;
`ifdef FAULT
    if (re0) rd0 <= mem[ra0] ^ ((ra0==6'd3) ? 8'd1 : 8'd0);
`else
    if (re0) rd0 <= mem[ra0];
`endif
`ifdef FAULT
    if (re1) rd1 <= mem[ra1] ^ ((ra1==6'd3) ? 8'd1 : 8'd0);
`else
    if (re1) rd1 <= mem[ra1];
`endif
  end
endmodule
module MEM_R(clk, we0, wa0, wd0, wm0, we1, wa1, wd1, wm1, re0, ra0, rd0, re1, ra1, rd1);
  input clk;
  input we0; input [5:0] wa0; input [7:0] wd0;
  input [7:0] wm0;
  input we1; input [5:0] wa1; input [7:0] wd1;
  input [7:0] wm1;
  input re0; input [5:0] ra0; output reg [7:0] rd0;
  input re1; input [5:0] ra1; output reg [7:0] rd1;
  reg [7:0] mem [0:63];
  always @(posedge clk) begin
    if (we0) mem[wa0] <= (mem[wa0] & ~wm0) | (wd0 & wm0);
    if (we1) mem[wa1] <= (mem[wa1] & ~wm1) | (wd1 & wm1);
`ifdef FAULT
    if (re0) rd0 <= mem[ra0] ^ ((ra0==6'd3) ? 8'd1 : 8'd0);
`else
    if (re0) rd0 <= mem[ra0];
`endif
`ifdef FAULT
    if (re1) rd1 <= mem[ra1] ^ ((ra1==6'd3) ? 8'd1 : 8'd0);
`else
    if (re1) rd1 <= mem[ra1];
`endif
  end
endmodule
`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, bist_start=0; wire bist_done, bist_fail;
  wire f0_we0 = 1'd0;
  wire [5:0] f0_wa0 = 6'd0;
  wire [7:0] f0_wd0 = 8'd0;
  wire f0_we1 = 1'd0;
  wire [5:0] f0_wa1 = 6'd0;
  wire [7:0] f0_wd1 = 8'd0;
  wire f0_re0 = 1'd0;
  wire [5:0] f0_ra0 = 6'd0;
  wire [7:0] f0_rd0;
  wire f0_re1 = 1'd0;
  wire [5:0] f0_ra1 = 6'd0;
  wire [7:0] f0_rd1;
  wire f1_we0 = 1'd0;
  wire [5:0] f1_wa0 = 6'd0;
  wire [7:0] f1_wd0 = 8'd0;
  wire f1_we1 = 1'd0;
  wire [5:0] f1_wa1 = 6'd0;
  wire [7:0] f1_wd1 = 8'd0;
  wire f1_re0 = 1'd0;
  wire [5:0] f1_ra0 = 6'd0;
  wire [7:0] f1_rd0;
  wire f1_re1 = 1'd0;
  wire [5:0] f1_ra1 = 6'd0;
  wire [7:0] f1_rd1;
  wire f2_we0 = 1'd0;
  wire [5:0] f2_wa0 = 6'd0;
  wire [7:0] f2_wd0 = 8'd0;
  wire [7:0] f2_wm0 = 8'd0;
  wire f2_we1 = 1'd0;
  wire [5:0] f2_wa1 = 6'd0;
  wire [7:0] f2_wd1 = 8'd0;
  wire [7:0] f2_wm1 = 8'd0;
  wire f2_re0 = 1'd0;
  wire [5:0] f2_ra0 = 6'd0;
  wire [7:0] f2_rd0;
  wire f2_re1 = 1'd0;
  wire [5:0] f2_ra1 = 6'd0;
  wire [7:0] f2_rd1;
  wire x0_we0 = 1'd0;
  wire [5:0] x0_wa0 = 6'd0;
  wire [7:0] x0_wd0 = 8'd0;
  wire x0_we1 = 1'd0;
  wire [5:0] x0_wa1 = 6'd0;
  wire [7:0] x0_wd1 = 8'd0;
  wire x0_re0 = 1'd0;
  wire [5:0] x0_ra0 = 6'd0;
  wire [7:0] x0_rd0;
  wire x0_re1 = 1'd0;
  wire [5:0] x0_ra1 = 6'd0;
  wire [7:0] x0_rd1;
  mbist_top dut(.clk(clk), .rst_n(rst_n), .bist_start(bist_start), .bist_done(bist_done), .bist_fail(bist_fail), .f0_we0(f0_we0), .f0_wa0(f0_wa0), .f0_wd0(f0_wd0), .f0_we1(f0_we1), .f0_wa1(f0_wa1), .f0_wd1(f0_wd1), .f0_re0(f0_re0), .f0_ra0(f0_ra0), .f0_rd0(f0_rd0), .f0_re1(f0_re1), .f0_ra1(f0_ra1), .f0_rd1(f0_rd1), .f1_we0(f1_we0), .f1_wa0(f1_wa0), .f1_wd0(f1_wd0), .f1_we1(f1_we1), .f1_wa1(f1_wa1), .f1_wd1(f1_wd1), .f1_re0(f1_re0), .f1_ra0(f1_ra0), .f1_rd0(f1_rd0), .f1_re1(f1_re1), .f1_ra1(f1_ra1), .f1_rd1(f1_rd1), .f2_we0(f2_we0), .f2_wa0(f2_wa0), .f2_wd0(f2_wd0), .f2_wm0(f2_wm0), .f2_we1(f2_we1), .f2_wa1(f2_wa1), .f2_wd1(f2_wd1), .f2_wm1(f2_wm1), .f2_re0(f2_re0), .f2_ra0(f2_ra0), .f2_rd0(f2_rd0), .f2_re1(f2_re1), .f2_ra1(f2_ra1), .f2_rd1(f2_rd1), .x0_we0(x0_we0), .x0_wa0(x0_wa0), .x0_wd0(x0_wd0), .x0_we1(x0_we1), .x0_wa1(x0_wa1), .x0_wd1(x0_wd1), .x0_re0(x0_re0), .x0_ra0(x0_ra0), .x0_rd0(x0_rd0), .x0_re1(x0_re1), .x0_ra1(x0_ra1), .x0_rd1(x0_rd1));
  always #5 clk = ~clk;
  integer cyc;
  initial begin
    #22 rst_n = 1; @(posedge clk); #1 bist_start = 1; @(posedge clk); #1 bist_start = 0; cyc = 1;
    while (!bist_done && cyc < 50000000) begin @(posedge clk); cyc = cyc + 1; end
    $display("RESULT cycles=%0d fail=%0d", cyc, bist_fail); $finish;
  end
endmodule
