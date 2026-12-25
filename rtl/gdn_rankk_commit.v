// =============================================================================
// Module: gdn_rankk_commit
// Purpose: Synthesizable Single-Pass Fused Rank-k GDN State Commit & Partial-
//          Acceptance Replay Engine (v0.5 Pillar C, K_UNROLL=8 passes).
//
// Algebraic Identity (Zero Full Snapshots, Zero Off-Die DRAM Traffic):
//   Given verified step recurrence S_i = alpha_i * S_{i-1} + u_i * k_i^T,
//   recovering exact intermediate state S_{t+k} for 1 <= k < W reduces to:
//     S_{t+k} = Gamma_k * S_t + sum_{i=1}^{k} u_tilde_{i,k} * k_i^T
//   where Gamma_k = prod_{j=1}^k alpha_j and w_{i,k} = prod_{j=i+1}^k alpha_j,
//   with u_tilde_{i,k} = w_{i,k} * u_i.
//
// Hardware Modes (500 MHz, uQ1.7 alpha [128 = 1.0], block-scaled 8-bit states):
//   - commit_mode == 2'b01 (k_acc == w_ver): 1-cycle pointer swap (anchor <- working)
//   - commit_mode == 2'b00 (k_acc == 0):     1-cycle pointer discard (keep anchor)
//   - commit_mode == 2'b10 (1 <= k_acc < w_ver):
//       1) Setup Phase (k_acc cycles): backward suffix product computes Gamma_k
//          and weighted u_tilde vectors from on-die 2.8125 MiB Delta-Log FIFO.
//       2) Stream Phase: 16-lane gdn_rankk_replay_mac16 executes ceil(k_acc/8)
//          on-die SRAM RMW sweeps (1 single pass for all 1 <= k_acc <= 8).
// Standard: Synthesizable Verilog-2005 (verified with yowasp-yosys 0.71)
// =============================================================================

module gdn_rankk_replay_mac16 (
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

            // Balanced 3-level reduction + base accumulation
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

module gdn_rankk_commit (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              start_commit,
    input  wire [4:0]        w_ver,
    input  wire [4:0]        k_acc,
    input  wire [15:0]       sram_rmw_beats,
    // Rank-1 log setup streams (fed backwards i = k_acc-1 .. 0 during ST_SETUP)
    input  wire [7:0]        alpha_step_q7,
    input  wire [7:0]        u_log_q7,
    // 16-lane streaming replay tile interface (8-term parallel rank-1 update)
    input  wire [16*8-1:0]   s_old_q7_flat,
    input  wire [8*8-1:0]    u_tilde_q7_flat,
    input  wire [8*16*8-1:0] k_vec_q7_flat,
    input  wire              enable_gamma_pass,
    output wire [16*8-1:0]   s_new_q7_flat,
    // Control & status outputs
    output reg               anchor_bank_sel,
    output reg  [1:0]        commit_mode,
    output reg               ptr_swap_1cyc,
    output reg               replay_busy,
    output reg               commit_done,
    output reg  [7:0]        gamma_total_q7,
    output reg  [7:0]        suffix_weight_q7,
    output reg  [7:0]        u_tilde_setup_q7,
    output reg  [15:0]       commit_cycles
);
    localparam ST_IDLE   = 2'd0;
    localparam ST_SETUP  = 2'd1;
    localparam ST_STREAM = 2'd2;
    localparam ST_DONE   = 2'd3;

    reg [1:0]  state;
    reg [4:0]  setup_rem;
    reg [15:0] stream_rem;

    gdn_rankk_replay_mac16 u_mac16 (
        .s_old_q7_flat(s_old_q7_flat),
        .gamma_q7(gamma_total_q7),
        .u_tilde_q7_flat(u_tilde_q7_flat),
        .k_vec_q7_flat(k_vec_q7_flat),
        .enable_gamma(enable_gamma_pass),
        .s_new_q7_flat(s_new_q7_flat)
    );

    wire [15:0] next_gamma_prod = gamma_total_q7 * alpha_step_q7;
    wire [7:0]  next_gamma_q7   = next_gamma_prod[14:7];
    wire signed [15:0] u_scaled_full = $signed(u_log_q7) * $signed({1'b0, suffix_weight_q7});
    wire signed [7:0]  u_scaled_q7   = u_scaled_full >>> 7;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state            <= ST_IDLE;
            setup_rem        <= 5'd0;
            stream_rem       <= 16'd0;
            anchor_bank_sel  <= 1'b0;
            commit_mode      <= 2'd0;
            ptr_swap_1cyc    <= 1'b0;
            replay_busy      <= 1'b0;
            commit_done      <= 1'b0;
            gamma_total_q7   <= 8'd128;
            suffix_weight_q7 <= 8'd128;
            u_tilde_setup_q7 <= 8'd0;
            commit_cycles    <= 16'd0;
        end else begin
            ptr_swap_1cyc <= 1'b0;
            commit_done   <= 1'b0;

            case (state)
                ST_IDLE: begin
                    replay_busy <= 1'b0;
                    if (start_commit) begin
                        if (k_acc == w_ver && w_ver != 5'd0) begin
                            anchor_bank_sel <= ~anchor_bank_sel;
                            commit_mode     <= 2'b01;
                            ptr_swap_1cyc   <= 1'b1;
                            commit_done     <= 1'b1;
                            commit_cycles   <= 16'd1;
                            state           <= ST_IDLE;
                        end else if (k_acc == 5'd0) begin
                            commit_mode     <= 2'b00;
                            ptr_swap_1cyc   <= 1'b1;
                            commit_done     <= 1'b1;
                            commit_cycles   <= 16'd1;
                            state           <= ST_IDLE;
                        end else begin
                            commit_mode      <= 2'b10;
                            replay_busy      <= 1'b1;
                            setup_rem        <= k_acc;
                            stream_rem       <= sram_rmw_beats;
                            gamma_total_q7   <= 8'd128;
                            suffix_weight_q7 <= 8'd128;
                            commit_cycles    <= 16'd1;
                            state            <= ST_SETUP;
                        end
                    end
                end

                ST_SETUP: begin
                    u_tilde_setup_q7 <= u_scaled_q7;
                    gamma_total_q7   <= next_gamma_q7;
                    suffix_weight_q7 <= next_gamma_q7;
                    commit_cycles    <= commit_cycles + 16'd1;
                    if (setup_rem <= 5'd1) begin
                        state <= ST_STREAM;
                    end else begin
                        setup_rem <= setup_rem - 5'd1;
                    end
                end

                ST_STREAM: begin
                    commit_cycles <= commit_cycles + 16'd1;
                    if (stream_rem <= 16'd1) begin
                        state <= ST_DONE;
                    end else begin
                        stream_rem <= stream_rem - 16'd1;
                    end
                end

                ST_DONE: begin
                    replay_busy <= 1'b0;
                    commit_done <= 1'b1;
                    state       <= ST_IDLE;
                end
            endcase
        end
    end
endmodule
