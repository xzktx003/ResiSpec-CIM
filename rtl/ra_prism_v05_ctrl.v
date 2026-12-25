// =============================================================================
// Module: ra_prism_v05_ctrl
// Purpose: Synthesizable 2-Stage Pipelined Conflict-Balanced Tree Selector &
//          Congestion-Aware Tail Tie-Break Controller (ResiSpec-CIM v0.5, Pillars A+B).
// Standard: Synthesizable Verilog-2005 (verified with yowasp-yosys 0.71)
//
// Upgrades over ra_prism_ctrl.v:
//   1. Evaluates 4 heterogeneous verification topologies T0..T3 (e.g., W4, W8,
//      BankBalanced-Tree12, W16) via zero-LUT [16*b+:cap] 16-bank reduction trees.
//   2. Outputs per-topology 16-bit congested_bank_mask_16 flagging 3D-NMP banks
//      whose queue depth meets (depth >= 3) && (depth + 1 >= max_bank_depth).
//   3. Synthesizes congestion_tiebreak_unit executing single-cycle near-tie
//      tail-expert (rank 7/8 -> 9..12) congestion diversion checks.
// =============================================================================

module popcount16_v05 (
    input  wire [15:0] in_bits,
    output wire [4:0]  cnt
);
    wire [1:0] s1_0 = {1'b0, in_bits[0]}  + {1'b0, in_bits[1]};
    wire [1:0] s1_1 = {1'b0, in_bits[2]}  + {1'b0, in_bits[3]};
    wire [1:0] s1_2 = {1'b0, in_bits[4]}  + {1'b0, in_bits[5]};
    wire [1:0] s1_3 = {1'b0, in_bits[6]}  + {1'b0, in_bits[7]};
    wire [1:0] s1_4 = {1'b0, in_bits[8]}  + {1'b0, in_bits[9]};
    wire [1:0] s1_5 = {1'b0, in_bits[10]} + {1'b0, in_bits[11]};
    wire [1:0] s1_6 = {1'b0, in_bits[12]} + {1'b0, in_bits[13]};
    wire [1:0] s1_7 = {1'b0, in_bits[14]} + {1'b0, in_bits[15]};

    wire [2:0] s2_0 = {1'b0, s1_0} + {1'b0, s1_1};
    wire [2:0] s2_1 = {1'b0, s1_2} + {1'b0, s1_3};
    wire [2:0] s2_2 = {1'b0, s1_4} + {1'b0, s1_5};
    wire [2:0] s2_3 = {1'b0, s1_6} + {1'b0, s1_7};

    wire [3:0] s3_0 = {1'b0, s2_0} + {1'b0, s2_1};
    wire [3:0] s3_1 = {1'b0, s2_2} + {1'b0, s2_3};

    assign cnt = {1'b0, s3_0} + {1'b0, s3_1};
endmodule

module bank_conflict_256_v05 (
    input  wire [255:0]      cold_mask,
    output wire [8:0]        total_cold,
    output wire [4:0]        max_bank_depth,
    output wire [16*5-1:0]   bank_depths_flat,
    output wire [15:0]       congested_bank_mask_16
);
    wire [4:0] bcnt [0:15];
    genvar g;
    generate
        for (g = 0; g < 16; g = g + 1) begin : gen_banks
            popcount16_v05 u_pc16 (
                .in_bits(cold_mask[g*16 +: 16]),
                .cnt(bcnt[g])
            );
            assign bank_depths_flat[g*5 +: 5] = bcnt[g];
        end
    endgenerate

    wire [5:0] t1_0 = {1'b0, bcnt[0]}  + {1'b0, bcnt[1]};
    wire [5:0] t1_1 = {1'b0, bcnt[2]}  + {1'b0, bcnt[3]};
    wire [5:0] t1_2 = {1'b0, bcnt[4]}  + {1'b0, bcnt[5]};
    wire [5:0] t1_3 = {1'b0, bcnt[6]}  + {1'b0, bcnt[7]};
    wire [5:0] t1_4 = {1'b0, bcnt[8]}  + {1'b0, bcnt[9]};
    wire [5:0] t1_5 = {1'b0, bcnt[10]} + {1'b0, bcnt[11]};
    wire [5:0] t1_6 = {1'b0, bcnt[12]} + {1'b0, bcnt[13]};
    wire [5:0] t1_7 = {1'b0, bcnt[14]} + {1'b0, bcnt[15]};

    wire [6:0] t2_0 = {1'b0, t1_0} + {1'b0, t1_1};
    wire [6:0] t2_1 = {1'b0, t1_2} + {1'b0, t1_3};
    wire [6:0] t2_2 = {1'b0, t1_4} + {1'b0, t1_5};
    wire [6:0] t2_3 = {1'b0, t1_6} + {1'b0, t1_7};

    wire [7:0] t3_0 = {1'b0, t2_0} + {1'b0, t2_1};
    wire [7:0] t3_1 = {1'b0, t2_2} + {1'b0, t2_3};

    assign total_cold = {1'b0, t3_0} + {1'b0, t3_1};

    wire [4:0] m1_0 = (bcnt[0]  >= bcnt[1])  ? bcnt[0]  : bcnt[1];
    wire [4:0] m1_1 = (bcnt[2]  >= bcnt[3])  ? bcnt[2]  : bcnt[3];
    wire [4:0] m1_2 = (bcnt[4]  >= bcnt[5])  ? bcnt[4]  : bcnt[5];
    wire [4:0] m1_3 = (bcnt[6]  >= bcnt[7])  ? bcnt[6]  : bcnt[7];
    wire [4:0] m1_4 = (bcnt[8]  >= bcnt[9])  ? bcnt[8]  : bcnt[9];
    wire [4:0] m1_5 = (bcnt[10] >= bcnt[11]) ? bcnt[10] : bcnt[11];
    wire [4:0] m1_6 = (bcnt[12] >= bcnt[13]) ? bcnt[12] : bcnt[13];
    wire [4:0] m1_7 = (bcnt[14] >= bcnt[15]) ? bcnt[14] : bcnt[15];

    wire [4:0] m2_0 = (m1_0 >= m1_1) ? m1_0 : m1_1;
    wire [4:0] m2_1 = (m1_2 >= m1_3) ? m1_2 : m1_3;
    wire [4:0] m2_2 = (m1_4 >= m1_5) ? m1_4 : m1_5;
    wire [4:0] m2_3 = (m1_6 >= m1_7) ? m1_6 : m1_7;

    wire [4:0] m3_0 = (m2_0 >= m2_1) ? m2_0 : m2_1;
    wire [4:0] m3_1 = (m2_2 >= m2_3) ? m2_2 : m2_3;

    assign max_bank_depth = (m3_0 >= m3_1) ? m3_0 : m3_1;

    // Flag any bank within 1 serial slot of peak depth and >= 3 queued experts
    wire [4:0] thresh_depth = (max_bank_depth > 5'd3) ? (max_bank_depth - 5'd1) : 5'd3;
    generate
        for (g = 0; g < 16; g = g + 1) begin : gen_cong
            assign congested_bank_mask_16[g] = (bcnt[g] >= thresh_depth) && (bcnt[g] >= 5'd3);
        end
    endgenerate
endmodule

module tier_cost_stage1_v05 (
    input  wire [255:0]    req_mask,
    input  wire [255:0]    pinned_mask,
    input  wire [15:0]     base_cost_units,
    input  wire [7:0]      extra_cold,
    input  wire [7:0]      extra_conf,
    input  wire [7:0]      cost_per_hot,
    input  wire [7:0]      cost_per_cold,
    input  wire [7:0]      cost_per_conflict,
    output wire [15:0]     hw_cost_units,
    output wire [15:0]     congested_bank_mask_16,
    output wire [16*5-1:0] bank_depths_flat
);
    wire [255:0] hot_mask  = req_mask & pinned_mask;
    wire [255:0] cold_mask = req_mask & (~pinned_mask);

    wire [8:0]      hot_cnt;
    wire [4:0]      dummy_hot_max;
    wire [16*5-1:0] dummy_hot_depths;
    wire [15:0]     dummy_hot_cong;
    bank_conflict_256_v05 u_hot (
        .cold_mask(hot_mask),
        .total_cold(hot_cnt),
        .max_bank_depth(dummy_hot_max),
        .bank_depths_flat(dummy_hot_depths),
        .congested_bank_mask_16(dummy_hot_cong)
    );

    wire [8:0] cold_cnt;
    wire [4:0] max_bank_cold;
    bank_conflict_256_v05 u_cold (
        .cold_mask(cold_mask),
        .total_cold(cold_cnt),
        .max_bank_depth(max_bank_cold),
        .bank_depths_flat(bank_depths_flat),
        .congested_bank_mask_16(congested_bank_mask_16)
    );

    wire [9:0] cold_total = {1'b0, cold_cnt} + {2'b0, extra_cold};
    wire [8:0] conf_total = {4'b0, max_bank_cold} + {1'b0, extra_conf};

    wire [16:0] hot_term      = hot_cnt * cost_per_hot;
    wire [17:0] cold_term     = cold_total * cost_per_cold;
    wire [16:0] conflict_term = conf_total * cost_per_conflict;
    wire [19:0] sum_a         = {4'b0, base_cost_units} + {3'b0, hot_term};
    wire [19:0] sum_b         = {2'b0, cold_term} + {3'b0, conflict_term};
    wire [19:0] total_cost    = sum_a + sum_b;

    assign hw_cost_units = (total_cost > 20'h0FFFF) ? 16'hFFFF : total_cost[15:0];
endmodule

module tier_surplus_stage2_v05 (
    input  wire [15:0]         exp_accept_q8,
    input  wire [15:0]         hw_cost_units,
    input  wire [15:0]         lambda_q8,
    output wire signed [31:0]  net_surplus_q16
);
    wire signed [31:0] reward_q16  = {8'b0, exp_accept_q8, 8'b0};
    wire signed [31:0] penalty_q16 = ($signed({1'b0, lambda_q8}) * $signed({1'b0, hw_cost_units})) <<< 8;
    assign net_surplus_q16 = reward_q16 - penalty_q16;
endmodule

module congestion_tiebreak_unit (
    input  wire [15:0]     congested_bank_mask_16,
    input  wire [16*5-1:0] bank_depths_flat,
    input  wire [3:0]      tail_bank,
    input  wire            tail_is_pinned,
    input  wire [7:0]      tail_weight_q8,
    input  wire [3:0]      alt_bank,
    input  wire            alt_is_pinned,
    input  wire [7:0]      alt_weight_q8,
    input  wire [7:0]      eps_q8,
    output wire            swap_valid
);
    wire [4:0] tail_depth = bank_depths_flat[tail_bank*5 +: 5];
    wire [4:0] alt_depth  = bank_depths_flat[alt_bank*5 +: 5];
    wire       tail_cong  = congested_bank_mask_16[tail_bank] && (!tail_is_pinned);
    wire       near_tie   = (tail_weight_q8 <= alt_weight_q8) || ((tail_weight_q8 - alt_weight_q8) <= eps_q8);
    wire       better_dst = alt_is_pinned || ({1'b0, alt_depth} + 6'd2 <= {1'b0, tail_depth});
    assign swap_valid = tail_cong && near_tie && better_dst;
endmodule

module ra_prism_v05_ctrl (
    input  wire            clk,
    input  wire            rst_n,
    input  wire            eval_valid,
    input  wire [255:0]    pinned_mask,
    // Four candidate topologies: T0=Linear-4, T1=Linear-8, T2=Balanced-Tree12, T3=Wide-16
    input  wire [255:0]    req_mask_0,
    input  wire [255:0]    req_mask_1,
    input  wire [255:0]    req_mask_2,
    input  wire [255:0]    req_mask_3,
    input  wire [15:0]     exp_accept_q8_0,
    input  wire [15:0]     exp_accept_q8_1,
    input  wire [15:0]     exp_accept_q8_2,
    input  wire [15:0]     exp_accept_q8_3,
    input  wire [15:0]     base_cost_0,
    input  wire [15:0]     base_cost_1,
    input  wire [15:0]     base_cost_2,
    input  wire [15:0]     base_cost_3,
    input  wire [7:0]      extra_cold_0,
    input  wire [7:0]      extra_cold_1,
    input  wire [7:0]      extra_cold_2,
    input  wire [7:0]      extra_cold_3,
    input  wire [7:0]      extra_conf_0,
    input  wire [7:0]      extra_conf_1,
    input  wire [7:0]      extra_conf_2,
    input  wire [7:0]      extra_conf_3,
    input  wire [7:0]      cost_per_hot,
    input  wire [7:0]      cost_per_cold,
    input  wire [7:0]      cost_per_conflict,
    // Pillar B real-time tie-break check inputs (evaluated on Stage 2 winner)
    input  wire [3:0]      tb_tail_bank,
    input  wire            tb_tail_is_pinned,
    input  wire [7:0]      tb_tail_weight_q8,
    input  wire [3:0]      tb_alt_bank,
    input  wire            tb_alt_is_pinned,
    input  wire [7:0]      tb_alt_weight_q8,
    input  wire [7:0]      tb_eps_q8,
    // Shadow-price update
    input  wire            commit_valid,
    input  wire [7:0]      actual_accepted,
    input  wire [15:0]     actual_cost_units,
    input  wire [3:0]      lr_shift,
    input  wire [15:0]     lambda_init_q8,
    input  wire            load_lambda,
    // Registered outputs (2-cycle latency @ 500 MHz = 4.0 ns)
    output reg             out_valid,
    output reg  [1:0]      best_tier,
    output reg  [15:0]     best_hw_cost,
    output reg  [15:0]     congested_bank_mask_16,
    output reg             tiebreak_swap_valid,
    output reg  [15:0]     lambda_q8
);
    wire [15:0]     s1_comb_cost_0, s1_comb_cost_1, s1_comb_cost_2, s1_comb_cost_3;
    wire [15:0]     s1_comb_cong_0, s1_comb_cong_1, s1_comb_cong_2, s1_comb_cong_3;
    wire [16*5-1:0] s1_comb_dep_0,  s1_comb_dep_1,  s1_comb_dep_2,  s1_comb_dep_3;

    tier_cost_stage1_v05 u_st1_0 (
        .req_mask(req_mask_0), .pinned_mask(pinned_mask), .base_cost_units(base_cost_0),
        .extra_cold(extra_cold_0), .extra_conf(extra_conf_0),
        .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict),
        .hw_cost_units(s1_comb_cost_0), .congested_bank_mask_16(s1_comb_cong_0), .bank_depths_flat(s1_comb_dep_0)
    );
    tier_cost_stage1_v05 u_st1_1 (
        .req_mask(req_mask_1), .pinned_mask(pinned_mask), .base_cost_units(base_cost_1),
        .extra_cold(extra_cold_1), .extra_conf(extra_conf_1),
        .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict),
        .hw_cost_units(s1_comb_cost_1), .congested_bank_mask_16(s1_comb_cong_1), .bank_depths_flat(s1_comb_dep_1)
    );
    tier_cost_stage1_v05 u_st1_2 (
        .req_mask(req_mask_2), .pinned_mask(pinned_mask), .base_cost_units(base_cost_2),
        .extra_cold(extra_cold_2), .extra_conf(extra_conf_2),
        .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict),
        .hw_cost_units(s1_comb_cost_2), .congested_bank_mask_16(s1_comb_cong_2), .bank_depths_flat(s1_comb_dep_2)
    );
    tier_cost_stage1_v05 u_st1_3 (
        .req_mask(req_mask_3), .pinned_mask(pinned_mask), .base_cost_units(base_cost_3),
        .extra_cold(extra_cold_3), .extra_conf(extra_conf_3),
        .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict),
        .hw_cost_units(s1_comb_cost_3), .congested_bank_mask_16(s1_comb_cong_3), .bank_depths_flat(s1_comb_dep_3)
    );

    reg             s1_valid;
    reg [15:0]      s1_hw_cost_0, s1_hw_cost_1, s1_hw_cost_2, s1_hw_cost_3;
    reg [15:0]      s1_exp_q8_0,  s1_exp_q8_1,  s1_exp_q8_2,  s1_exp_q8_3;
    reg [15:0]      s1_cong_0,    s1_cong_1,    s1_cong_2,    s1_cong_3;
    reg [16*5-1:0]  s1_dep_0,     s1_dep_1,     s1_dep_2,     s1_dep_3;

    wire signed [31:0] s0, s1, s2, s3;
    tier_surplus_stage2_v05 u_st2_0 (.exp_accept_q8(s1_exp_q8_0), .hw_cost_units(s1_hw_cost_0), .lambda_q8(lambda_q8), .net_surplus_q16(s0));
    tier_surplus_stage2_v05 u_st2_1 (.exp_accept_q8(s1_exp_q8_1), .hw_cost_units(s1_hw_cost_1), .lambda_q8(lambda_q8), .net_surplus_q16(s1));
    tier_surplus_stage2_v05 u_st2_2 (.exp_accept_q8(s1_exp_q8_2), .hw_cost_units(s1_hw_cost_2), .lambda_q8(lambda_q8), .net_surplus_q16(s2));
    tier_surplus_stage2_v05 u_st2_3 (.exp_accept_q8(s1_exp_q8_3), .hw_cost_units(s1_hw_cost_3), .lambda_q8(lambda_q8), .net_surplus_q16(s3));

    wire signed [31:0] max01_s   = (s0 >= s1) ? s0 : s1;
    wire        [1:0]  max01_i   = (s0 >= s1) ? 2'd0 : 2'd1;
    wire        [15:0] max01_c   = (s0 >= s1) ? s1_hw_cost_0 : s1_hw_cost_1;
    wire        [15:0] max01_g   = (s0 >= s1) ? s1_cong_0    : s1_cong_1;
    wire        [79:0] max01_d   = (s0 >= s1) ? s1_dep_0     : s1_dep_1;

    wire signed [31:0] max23_s   = (s2 >= s3) ? s2 : s3;
    wire        [1:0]  max23_i   = (s2 >= s3) ? 2'd2 : 2'd3;
    wire        [15:0] max23_c   = (s2 >= s3) ? s1_hw_cost_2 : s1_hw_cost_3;
    wire        [15:0] max23_g   = (s2 >= s3) ? s1_cong_2    : s1_cong_3;
    wire        [79:0] max23_d   = (s2 >= s3) ? s1_dep_2     : s1_dep_3;

    wire        [1:0]  win_i     = (max01_s >= max23_s) ? max01_i : max23_i;
    wire        [15:0] win_c     = (max01_s >= max23_s) ? max01_c : max23_c;
    wire        [15:0] win_cong  = (max01_s >= max23_s) ? max01_g : max23_g;
    wire        [79:0] win_dep   = (max01_s >= max23_s) ? max01_d : max23_d;

    wire tb_swap_comb;
    congestion_tiebreak_unit u_tb (
        .congested_bank_mask_16(win_cong),
        .bank_depths_flat(win_dep),
        .tail_bank(tb_tail_bank),
        .tail_is_pinned(tb_tail_is_pinned),
        .tail_weight_q8(tb_tail_weight_q8),
        .alt_bank(tb_alt_bank),
        .alt_is_pinned(tb_alt_is_pinned),
        .alt_weight_q8(tb_alt_weight_q8),
        .eps_q8(tb_eps_q8),
        .swap_valid(tb_swap_comb)
    );

    reg [23:0] lambda_acc_q16;
    wire signed [31:0] commit_rew_q16  = {8'b0, actual_accepted, 16'b0};
    wire signed [31:0] commit_pen_q16  = ($signed({1'b0, lambda_q8}) * $signed({1'b0, actual_cost_units})) <<< 8;
    wire signed [31:0] rm_err_q16      = commit_rew_q16 - commit_pen_q16;
    wire signed [31:0] rm_step_q16     = rm_err_q16 >>> lr_shift;
    wire signed [31:0] lambda_acc_cand = $signed({8'b0, lambda_acc_q16}) + rm_step_q16;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid               <= 1'b0;
            s1_hw_cost_0           <= 16'd0;
            s1_hw_cost_1           <= 16'd0;
            s1_hw_cost_2           <= 16'd0;
            s1_hw_cost_3           <= 16'd0;
            s1_exp_q8_0            <= 16'd0;
            s1_exp_q8_1            <= 16'd0;
            s1_exp_q8_2            <= 16'd0;
            s1_exp_q8_3            <= 16'd0;
            s1_cong_0              <= 16'd0;
            s1_cong_1              <= 16'd0;
            s1_cong_2              <= 16'd0;
            s1_cong_3              <= 16'd0;
            s1_dep_0               <= 80'd0;
            s1_dep_1               <= 80'd0;
            s1_dep_2               <= 80'd0;
            s1_dep_3               <= 80'd0;
            out_valid              <= 1'b0;
            best_tier              <= 2'd0;
            best_hw_cost           <= 16'd0;
            congested_bank_mask_16 <= 16'd0;
            tiebreak_swap_valid    <= 1'b0;
            lambda_acc_q16         <= {16'd64, 8'd0};
            lambda_q8              <= 16'd64;
        end else begin
            s1_valid <= eval_valid;
            if (eval_valid) begin
                s1_hw_cost_0 <= s1_comb_cost_0;
                s1_hw_cost_1 <= s1_comb_cost_1;
                s1_hw_cost_2 <= s1_comb_cost_2;
                s1_hw_cost_3 <= s1_comb_cost_3;
                s1_exp_q8_0  <= exp_accept_q8_0;
                s1_exp_q8_1  <= exp_accept_q8_1;
                s1_exp_q8_2  <= exp_accept_q8_2;
                s1_exp_q8_3  <= exp_accept_q8_3;
                s1_cong_0    <= s1_comb_cong_0;
                s1_cong_1    <= s1_comb_cong_1;
                s1_cong_2    <= s1_comb_cong_2;
                s1_cong_3    <= s1_comb_cong_3;
                s1_dep_0     <= s1_comb_dep_0;
                s1_dep_1     <= s1_comb_dep_1;
                s1_dep_2     <= s1_comb_dep_2;
                s1_dep_3     <= s1_comb_dep_3;
            end

            out_valid <= s1_valid;
            if (s1_valid) begin
                best_tier              <= win_i;
                best_hw_cost           <= win_c;
                congested_bank_mask_16 <= win_cong;
                tiebreak_swap_valid    <= tb_swap_comb;
            end

            if (load_lambda) begin
                lambda_acc_q16 <= {lambda_init_q8, 8'd0};
                lambda_q8      <= lambda_init_q8;
            end else if (commit_valid) begin
                if (lambda_acc_cand < 32'sd256) begin
                    lambda_acc_q16 <= 24'd256;
                    lambda_q8      <= 16'd1;
                end else if (lambda_acc_cand > 32'sd16777215) begin
                    lambda_acc_q16 <= 24'hFFFFFF;
                    lambda_q8      <= 16'hFFFF;
                end else begin
                    lambda_acc_q16 <= lambda_acc_cand[23:0];
                    lambda_q8      <= lambda_acc_cand[23:8];
                end
            end
        end
    end
endmodule
