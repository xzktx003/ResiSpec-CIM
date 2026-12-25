// =============================================================================
// Module: gdn_rankk_commit_v5
// Purpose: Closed Setup-to-Stream Rank-k GDN State Commit & Multi-Pass SRAM RMW
//          Controller for ResiSpec-CIM v5.0 (addressing review M2).
//
// Fixes over v0.5 skeleton (rtl/gdn_rankk_commit.v):
//   1. Internal 16-slot register file u_tilde_buf[0:15] latches backward-setup
//      u_tilde weights internally during ST_SETUP, eliminating external testbench
//      injection of u_tilde_q7_flat during streaming.
//   2. Explicit Delta-Log reverse address generator (delta_log_rd_en,
//      delta_log_rd_addr[4:0]) and Key SRAM read address generator.
//   3. Closed multi-pass SRAM RMW controller (num_passes = ceil(k_acc / 8),
//      handling k=1..16 cleanly across 1 or 2 passes) with 1-cycle synchronous SRAM
//      read-to-write pipeline timing, bank selection (single-anchor 24 MiB vs
//      dual_bank_mode 32.8711 MiB), and automatic enable_gamma = (pass_idx == 0).
//
// Exact System-Level Physical Mapping (64 x MAC16 slices = 1,024 lanes = 512 GB/s @ 500 MHz):
//   - FP8 (1.0 B/elem):   30*32*128*128*1 B = 15,728,640 B = 15.0000 MiB -> 15,360 beats/pass (30.720 us)
//   - MXFP6 (0.75 B/elem): 11,796,480 B = 11.2500 MiB -> 11,520 beats/pass (23.040 us)
// Standard: Synthesizable Verilog-2005 (verified with yowasp-yosys 0.71)
// =============================================================================

module gdn_rankk_replay_mac16_v5 (
    input  wire [16*8-1:0]   s_old_q7_flat,
    input  wire [7:0]        gamma_q7,
    input  wire [8*8-1:0]    u_tilde_q7_flat,
    input  wire [8*16*8-1:0] k_vec_q7_flat,
    input  wire              enable_gamma,
    output wire [16*8-1:0]   s_new_q7_flat
);
    genvar c;
    generate
        for (c = 0; c < 16; c = c + 1) begin : gen_lanes
            wire signed [7:0]  s_old_c    = $signed(s_old_q7_flat[c*8 +: 8]);
            wire signed [15:0] gamma_prod = enable_gamma
                ? ($signed(s_old_c) * $signed({1'b0, gamma_q7}))
                : $signed({s_old_c, 7'b0});
            wire signed [15:0] base_term  = gamma_prod >>> 7;

            wire signed [7:0] u0 = $signed(u_tilde_q7_flat[0*8 +: 8]);
            wire signed [7:0] u1 = $signed(u_tilde_q7_flat[1*8 +: 8]);
            wire signed [7:0] u2 = $signed(u_tilde_q7_flat[2*8 +: 8]);
            wire signed [7:0] u3 = $signed(u_tilde_q7_flat[3*8 +: 8]);
            wire signed [7:0] u4 = $signed(u_tilde_q7_flat[4*8 +: 8]);
            wire signed [7:0] u5 = $signed(u_tilde_q7_flat[5*8 +: 8]);
            wire signed [7:0] u6 = $signed(u_tilde_q7_flat[6*8 +: 8]);
            wire signed [7:0] u7 = $signed(u_tilde_q7_flat[7*8 +: 8]);

            wire signed [7:0] k0 = $signed(k_vec_q7_flat[(0*16 + c)*8 +: 8]);
            wire signed [7:0] k1 = $signed(k_vec_q7_flat[(1*16 + c)*8 +: 8]);
            wire signed [7:0] k2 = $signed(k_vec_q7_flat[(2*16 + c)*8 +: 8]);
            wire signed [7:0] k3 = $signed(k_vec_q7_flat[(3*16 + c)*8 +: 8]);
            wire signed [7:0] k4 = $signed(k_vec_q7_flat[(4*16 + c)*8 +: 8]);
            wire signed [7:0] k5 = $signed(k_vec_q7_flat[(5*16 + c)*8 +: 8]);
            wire signed [7:0] k6 = $signed(k_vec_q7_flat[(6*16 + c)*8 +: 8]);
            wire signed [7:0] k7 = $signed(k_vec_q7_flat[(7*16 + c)*8 +: 8]);

            wire signed [15:0] p0 = (u0 * k0) >>> 7;
            wire signed [15:0] p1 = (u1 * k1) >>> 7;
            wire signed [15:0] p2 = (u2 * k2) >>> 7;
            wire signed [15:0] p3 = (u3 * k3) >>> 7;
            wire signed [15:0] p4 = (u4 * k4) >>> 7;
            wire signed [15:0] p5 = (u5 * k5) >>> 7;
            wire signed [15:0] p6 = (u6 * k6) >>> 7;
            wire signed [15:0] p7 = (u7 * k7) >>> 7;

            wire signed [16:0] s01 = p0 + p1;
            wire signed [16:0] s23 = p2 + p3;
            wire signed [16:0] s45 = p4 + p5;
            wire signed [16:0] s67 = p6 + p7;
            wire signed [17:0] s03 = s01 + s23;
            wire signed [17:0] s47 = s45 + s67;
            wire signed [18:0] sum_rank = s03 + s47;
            wire signed [19:0] acc_full = base_term + sum_rank;

            wire signed [7:0] sat_val = (acc_full > 20'sd127) ? 8'sh7F :
                                        (acc_full < -20'sd128) ? 8'sh80 :
                                        acc_full[7:0];
            assign s_new_q7_flat[c*8 +: 8] = sat_val;
        end
    endgenerate
endmodule

module gdn_rankk_commit_v5 (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              start_commit,
    input  wire              dual_bank_mode,   // 0: 24.0 MiB single-anchor RMW; 1: 32.8711 MiB dual-bank
    input  wire [4:0]        w_ver,
    input  wire [4:0]        k_acc,            // 0 .. 16
    input  wire [15:0]       sram_rmw_beats,   // 15360 (FP8) or 11520 (MXFP6)
    // Delta-Log synchronous SRAM interface (driven by ST_SETUP)
    output reg               delta_log_rd_en,
    output reg  [4:0]        delta_log_rd_addr,
    input  wire [7:0]        alpha_step_q7,    // Valid combinationally/same-cycle with delta_log_rd_addr during ST_SETUP
    input  wire [7:0]        u_log_q7,
    // State SRAM synchronous RMW & Key-chunk stream interface (driven by ST_STREAM)
    output reg               sram_rd_en,
    output reg               sram_rd_bank,
    output reg  [15:0]       sram_rd_addr,
    input  wire [16*8-1:0]   sram_rd_data_flat,
    input  wire [8*16*8-1:0] k_vec_q7_flat,
    output reg  [1:0]        key_pass_idx,
    output reg               sram_wr_en,
    output reg               sram_wr_bank,
    output reg  [15:0]       sram_wr_addr,
    output wire [16*8-1:0]   sram_wr_data_flat,
    // Status & commit telemetry
    output reg               anchor_bank_sel,
    output reg  [1:0]        commit_mode,      // 00: zero-hit, 01: full-hit 1-cyc swap, 10: Rank-k RMW replay
    output reg               ptr_swap_1cyc,
    output reg               replay_busy,
    output reg               commit_done,
    output reg  [1:0]        num_passes,
    output reg  [7:0]        gamma_total_q7,
    output reg  [15:0]       commit_cycles
);
    localparam ST_IDLE       = 3'd0;
    localparam ST_SETUP      = 3'd1;
    localparam ST_STREAM     = 3'd2;
    localparam ST_DRAIN      = 3'd3;
    localparam ST_DONE       = 3'd4;

    reg [2:0]  state;
    reg [4:0]  setup_idx;
    reg [15:0] stream_addr;
    reg [15:0] beats_cfg;
    reg [1:0]  pass_idx;
    reg [1:0]  passes_rem;
    reg        dual_mode_lat;
    reg        rd_pipe_valid;
    reg [15:0] rd_pipe_addr;

    // Internal 16-slot u_tilde register file connecting ST_SETUP -> ST_STREAM passes
    reg signed [7:0] u_tilde_buf [0:15];
    reg [7:0]        suffix_weight_q7;

    wire [7:0] cur_u0 = (pass_idx == 2'd0) ? u_tilde_buf[0]  : u_tilde_buf[8];
    wire [7:0] cur_u1 = (pass_idx == 2'd0) ? u_tilde_buf[1]  : u_tilde_buf[9];
    wire [7:0] cur_u2 = (pass_idx == 2'd0) ? u_tilde_buf[2]  : u_tilde_buf[10];
    wire [7:0] cur_u3 = (pass_idx == 2'd0) ? u_tilde_buf[3]  : u_tilde_buf[11];
    wire [7:0] cur_u4 = (pass_idx == 2'd0) ? u_tilde_buf[4]  : u_tilde_buf[12];
    wire [7:0] cur_u5 = (pass_idx == 2'd0) ? u_tilde_buf[5]  : u_tilde_buf[13];
    wire [7:0] cur_u6 = (pass_idx == 2'd0) ? u_tilde_buf[6]  : u_tilde_buf[14];
    wire [7:0] cur_u7 = (pass_idx == 2'd0) ? u_tilde_buf[7]  : u_tilde_buf[15];

    wire [8*8-1:0] active_u_tilde_flat = {
        cur_u7, cur_u6, cur_u5, cur_u4, cur_u3, cur_u2, cur_u1, cur_u0
    };
    wire enable_gamma_cur = (pass_idx == 2'd0);

    gdn_rankk_replay_mac16_v5 u_mac16 (
        .s_old_q7_flat(sram_rd_data_flat),
        .gamma_q7(gamma_total_q7),
        .u_tilde_q7_flat(active_u_tilde_flat),
        .k_vec_q7_flat(k_vec_q7_flat),
        .enable_gamma(enable_gamma_cur),
        .s_new_q7_flat(sram_wr_data_flat)
    );

    wire [15:0] next_gamma_prod = gamma_total_q7 * alpha_step_q7;
    wire [7:0]  next_gamma_q7   = next_gamma_prod[14:7];
    wire signed [15:0] u_scaled_full = $signed(u_log_q7) * $signed({1'b0, suffix_weight_q7});
    wire signed [7:0]  u_scaled_q7   = u_scaled_full >>> 7;

    wire [4:0] k_p7 = k_acc + 5'd7;
    wire [1:0] calc_passes = (k_acc == 5'd0) ? 2'd0 : k_p7[4:3];
    wire target_wr_bank = dual_mode_lat ? (~anchor_bank_sel) : anchor_bank_sel;

    integer idx_i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= ST_IDLE;
            setup_idx         <= 5'd0;
            stream_addr       <= 16'd0;
            beats_cfg         <= 16'd0;
            pass_idx          <= 2'd0;
            passes_rem        <= 2'd0;
            dual_mode_lat     <= 1'b0;
            rd_pipe_valid     <= 1'b0;
            rd_pipe_addr      <= 16'd0;
            delta_log_rd_en   <= 1'b0;
            delta_log_rd_addr <= 5'd0;
            sram_rd_en        <= 1'b0;
            sram_rd_bank      <= 1'b0;
            sram_rd_addr      <= 16'd0;
            key_pass_idx      <= 2'd0;
            sram_wr_en        <= 1'b0;
            sram_wr_bank      <= 1'b0;
            sram_wr_addr      <= 16'd0;
            anchor_bank_sel   <= 1'b0;
            commit_mode       <= 2'd0;
            ptr_swap_1cyc     <= 1'b0;
            replay_busy       <= 1'b0;
            commit_done       <= 1'b0;
            num_passes        <= 2'd0;
            gamma_total_q7    <= 8'd128;
            suffix_weight_q7  <= 8'd128;
            commit_cycles     <= 16'd0;
            for (idx_i = 0; idx_i < 16; idx_i = idx_i + 1)
                u_tilde_buf[idx_i] <= 8'd0;
        end else begin
            ptr_swap_1cyc   <= 1'b0;
            commit_done     <= 1'b0;
            delta_log_rd_en <= 1'b0;
            sram_rd_en      <= 1'b0;

            // 1-cycle synchronous read-to-write SRAM pipeline alignment
            sram_wr_en   <= rd_pipe_valid;
            sram_wr_bank <= target_wr_bank;
            sram_wr_addr <= rd_pipe_addr;

            case (state)
                ST_IDLE: begin
                    replay_busy   <= 1'b0;
                    rd_pipe_valid <= 1'b0;
                    if (start_commit) begin
                        if (k_acc == 5'd0) begin
                            commit_mode   <= 2'b00;
                            ptr_swap_1cyc <= 1'b1;
                            commit_done   <= 1'b1;
                            num_passes    <= 2'd0;
                            commit_cycles <= 16'd1;
                            state         <= ST_IDLE;
                        end else if (dual_bank_mode && (k_acc == w_ver) && (w_ver != 5'd0)) begin
                            anchor_bank_sel <= ~anchor_bank_sel;
                            commit_mode     <= 2'b01;
                            ptr_swap_1cyc   <= 1'b1;
                            commit_done     <= 1'b1;
                            num_passes      <= 2'd0;
                            commit_cycles   <= 16'd1;
                            state           <= ST_IDLE;
                        end else begin
                            commit_mode       <= 2'b10;
                            replay_busy       <= 1'b1;
                            dual_mode_lat     <= dual_bank_mode;
                            beats_cfg         <= sram_rmw_beats;
                            num_passes        <= calc_passes;
                            passes_rem        <= calc_passes;
                            pass_idx          <= 2'd0;
                            key_pass_idx      <= 2'd0;
                            setup_idx         <= k_acc - 5'd1;
                            delta_log_rd_en   <= 1'b1;
                            delta_log_rd_addr <= k_acc - 5'd1;
                            gamma_total_q7    <= 8'd128;
                            suffix_weight_q7  <= 8'd128;
                            commit_cycles     <= 16'd1;
                            for (idx_i = 0; idx_i < 16; idx_i = idx_i + 1)
                                u_tilde_buf[idx_i] <= 8'd0;
                            state <= ST_SETUP;
                        end
                    end
                end

                ST_SETUP: begin
                    u_tilde_buf[setup_idx[3:0]] <= u_scaled_q7;
                    gamma_total_q7              <= next_gamma_q7;
                    suffix_weight_q7            <= next_gamma_q7;
                    commit_cycles               <= commit_cycles + 16'd1;
                    if (setup_idx == 5'd0) begin
                        stream_addr   <= 16'd0;
                        rd_pipe_valid <= 1'b0;
                        state         <= ST_STREAM;
                    end else begin
                        setup_idx         <= setup_idx - 5'd1;
                        delta_log_rd_en   <= 1'b1;
                        delta_log_rd_addr <= setup_idx - 5'd1;
                    end
                end

                ST_STREAM: begin
                    sram_rd_en    <= 1'b1;
                    sram_rd_bank  <= (pass_idx == 2'd0) ? anchor_bank_sel : target_wr_bank;
                    sram_rd_addr  <= stream_addr;
                    key_pass_idx  <= pass_idx;
                    rd_pipe_valid <= 1'b1;
                    rd_pipe_addr  <= stream_addr;
                    commit_cycles <= commit_cycles + 16'd1;
                    if (stream_addr + 16'd1 >= beats_cfg) begin
                        state <= ST_DRAIN;
                    end else begin
                        stream_addr <= stream_addr + 16'd1;
                    end
                end

                ST_DRAIN: begin
                    rd_pipe_valid <= 1'b0;
                    commit_cycles <= commit_cycles + 16'd1;
                    if (passes_rem <= 2'd1) begin
                        state <= ST_DONE;
                    end else begin
                        passes_rem  <= passes_rem - 2'd1;
                        pass_idx    <= pass_idx + 2'd1;
                        stream_addr <= 16'd0;
                        state       <= ST_STREAM;
                    end
                end

                ST_DONE: begin
                    rd_pipe_valid <= 1'b0;
                    if (dual_mode_lat)
                        anchor_bank_sel <= ~anchor_bank_sel;
                    replay_busy <= 1'b0;
                    commit_done <= 1'b1;
                    state       <= ST_IDLE;
                end
            endcase
        end
    end
endmodule
