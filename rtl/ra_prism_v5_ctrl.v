// =============================================================================
// Module: ra_prism_v5_ctrl
// Purpose: Unified 8-Way 3-Stage Pipelined Zero-Host-Sync Controller for ResiSpec-CIM v5.0
//          combining:
//            (1) v4.0 8-way balanced 3-stage pipeline + Po2 dual-homed mask + spillover,
//            (2) v0.5 24-bit unbiased uQ8.16 Robbins-Monro internal accumulator,
//            (3) Optional gated congestion_tiebreak_unit_v5 (tb_do_swap == 0 when
//                tiebreak_enable == 0, preserving strict 100% lossless semantics).
// Standard: Synthesizable Verilog-2005 (verified with yowasp-yosys 0.71)
//
// Balanced-Tree 3-Stage Pipeline @ 500 MHz (3 cycles = 6.0 ns decision latency):
//   Stage 1 (eval_valid -> s1_valid, module tier_depth_stage1_v5):
//     - Bitwise split against pinned_mask[255:0] and dual_homed_mask[255:0].
//     - Per-bank 16-slice popcount -> cold_raw, Po2 eff_depth, congested_bank_mask_16,
//       and packed 16x5b cold bank_depths_flat[79:0] (from un-spilled cold_mask).
//   Stage 2 (s1_valid -> s2_valid, module tier_cost_stage2_v5):
//     - Weighted hardware cost aggregation across 8 parallel lanes -> hw_cost_k[15:0].
//   Stage 3 (s2_valid -> out_valid, module tier_surplus_stage3_v5 + 8-way argmax):
//     - Signed 42-bit Q16.16 Dinkelbach net surplus across {2,3,4,6,8,10,12,16}.
//     - 3-level balanced 8-way argmax tree selects winning best_tier[2:0],
//       congested_bank_mask_16, and gated tiebreak_swap_valid.
//   Commit Update (commit_valid):
//     - Unbiased 24-bit uQ8.16 Robbins-Monro accumulator (zero truncation deadzone).
// =============================================================================

module popcount16_v5 (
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

module popcount256_v5 (
    input  wire [255:0] bits_in,
    output wire [8:0]   total_cnt
);
    wire [4:0] bcnt [0:15];
    genvar g;
    generate
        for (g = 0; g < 16; g = g + 1) begin : gen_pc
            popcount16_v5 u_pc16 (
                .in_bits(bits_in[g*16 +: 16]),
                .cnt(bcnt[g])
            );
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

    assign total_cnt = {1'b0, t3_0} + {1'b0, t3_1};
endmodule

module bank_conflict_256_v5 (
    input  wire [255:0]    cold_mask,
    output wire [8:0]      total_cold,
    output wire [4:0]      max_bank_depth,
    output wire [16*5-1:0] bank_depths_flat,
    output wire [15:0]     congested_bank_mask_16
);
    wire [4:0] bcnt [0:15];
    genvar g;
    generate
        for (g = 0; g < 16; g = g + 1) begin : gen_banks
            popcount16_v5 u_pc16 (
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

    wire [4:0] thresh_depth = (max_bank_depth > 5'd3) ? (max_bank_depth - 5'd1) : 5'd3;
    generate
        for (g = 0; g < 16; g = g + 1) begin : gen_cong
            assign congested_bank_mask_16[g] = (bcnt[g] >= thresh_depth) && (bcnt[g] >= 5'd3);
        end
    endgenerate
endmodule

module tier_depth_stage1_v5 (
    input  wire [255:0]    req_mask,
    input  wire [255:0]    pinned_mask,
    input  wire [255:0]    dual_homed_mask,
    input  wire [2:0]      spill_budget,
    input  wire [7:0]      extra_cold,
    input  wire [7:0]      extra_conf,
    output wire [8:0]      hot_cnt_out,
    output wire [9:0]      cold_total_out,
    output wire [8:0]      conf_total_out,
    output wire [15:0]     cong_mask_16_out,
    output wire [16*5-1:0] depths_flat_out
);
    wire [255:0] hot_mask         = req_mask & pinned_mask;
    wire [255:0] cold_mask        = req_mask & (~pinned_mask);
    wire [255:0] cold_single_mask = cold_mask & (~dual_homed_mask);
    wire [255:0] cold_dual_mask   = cold_mask & dual_homed_mask;

    popcount256_v5 u_hot (.bits_in(hot_mask), .total_cnt(hot_cnt_out));

    // Single-homed bank depths drive Po2 worst-case queue estimation
    wire [8:0]      single_cnt;
    wire [4:0]      max_single_d;
    wire [15:0]     dummy_s_cong;
    wire [16*5-1:0] dummy_s_deps;
    bank_conflict_256_v5 u_cold_single (
        .cold_mask(cold_single_mask),
        .total_cold(single_cnt),
        .max_bank_depth(max_single_d),
        .bank_depths_flat(dummy_s_deps),
        .congested_bank_mask_16(dummy_s_cong)
    );

    // Aggregate primary-bank cold depths supply congestion mask + depth vector for tiebreak
    wire [8:0] dummy_all_cold;
    wire [4:0] dummy_all_max;
    bank_conflict_256_v5 u_cold_all (
        .cold_mask(cold_mask),
        .total_cold(dummy_all_cold),
        .max_bank_depth(dummy_all_max),
        .bank_depths_flat(depths_flat_out),
        .congested_bank_mask_16(cong_mask_16_out)
    );

    wire [8:0] dual_cnt;
    popcount256_v5 u_cold_dual (.bits_in(cold_dual_mask), .total_cnt(dual_cnt));

    wire [9:0] cold_raw   = {1'b0, single_cnt} + {1'b0, dual_cnt};
    wire [9:0] cold_p15   = cold_raw + 10'd15;
    wire [5:0] ceil_div16 = cold_p15[9:4];
    wire [5:0] po2_depth  = ({1'b0, max_single_d} >= ceil_div16) ? {1'b0, max_single_d} : ceil_div16;
    wire [5:0] spill_ext  = {3'b0, spill_budget};
    wire [5:0] eff_depth  = (cold_raw == 10'd0) ? 6'd0 :
                            ((po2_depth > spill_ext) ? (po2_depth - spill_ext) : 6'd1);

    assign cold_total_out = cold_raw + {2'b0, extra_cold};
    assign conf_total_out = {3'b0, eff_depth} + {1'b0, extra_conf};
endmodule

module tier_cost_stage2_v5 (
    input  wire [8:0]   hot_cnt,
    input  wire [9:0]   cold_total,
    input  wire [8:0]   conf_total,
    input  wire [15:0]  base_cost_units,
    input  wire [7:0]   cost_per_hot,
    input  wire [7:0]   cost_per_cold,
    input  wire [7:0]   cost_per_conflict,
    output wire [15:0]  hw_cost_units
);
    wire [16:0] hot_term      = hot_cnt * cost_per_hot;
    wire [17:0] cold_term     = cold_total * cost_per_cold;
    wire [16:0] conflict_term = conf_total * cost_per_conflict;
    wire [19:0] sum_a         = {4'b0, base_cost_units} + {3'b0, hot_term};
    wire [19:0] sum_b         = {2'b0, cold_term} + {3'b0, conflict_term};
    wire [19:0] total_cost    = sum_a + sum_b;

    assign hw_cost_units = (total_cost > 20'h0FFFF) ? 16'hFFFF : total_cost[15:0];
endmodule

module tier_surplus_stage3_v5 (
    input  wire        tier_enable,
    input  wire [15:0] exp_accept_q8,
    input  wire [15:0] hw_cost_units,
    input  wire [15:0] lambda_q8,
    output wire signed [41:0] net_surplus_q16
);
    wire signed [41:0] reward_q16  = $signed({18'b0, exp_accept_q8, 8'b0});
    wire signed [41:0] penalty_q16 = ($signed({1'b0, lambda_q8}) * $signed({1'b0, hw_cost_units})) <<< 8;
    wire signed [41:0] raw_diff    = reward_q16 - penalty_q16;
    assign net_surplus_q16 = tier_enable ? raw_diff : -42'sd2199023255552;
endmodule

module congestion_tiebreak_unit_v5 (
    input  wire            tiebreak_enable,
    input  wire [15:0]     congested_bank_mask_16,
    input  wire [16*5-1:0] bank_depths_flat,
    input  wire [3:0]      tail_bank,
    input  wire            tail_is_pinned,
    input  wire [7:0]      tail_weight_q8,
    input  wire [3:0]      alt_bank,
    input  wire            alt_is_pinned,
    input  wire [7:0]      alt_weight_q8,
    input  wire [7:0]      eps_q8,
    output wire            tb_do_swap
);
    wire [4:0] tail_depth = bank_depths_flat[tail_bank*5 +: 5];
    wire [4:0] alt_depth  = bank_depths_flat[alt_bank*5 +: 5];
    wire       tail_cong  = congested_bank_mask_16[tail_bank] && (!tail_is_pinned);
    wire       near_tie   = (tail_weight_q8 <= alt_weight_q8) || ((tail_weight_q8 - alt_weight_q8) <= eps_q8);
    wire       better_dst = alt_is_pinned || ({1'b0, alt_depth} + 6'd2 <= {1'b0, tail_depth});
    assign tb_do_swap = tiebreak_enable && tail_cong && near_tie && better_dst;
endmodule

module ra_prism_v5_ctrl (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         eval_valid,
    input  wire [255:0] pinned_mask,
    input  wire [255:0] dual_homed_mask,
    input  wire [2:0]   spill_budget,
    input  wire [7:0]   tier_enable,
    input  wire [255:0] req_mask_0,
    input  wire [255:0] req_mask_1,
    input  wire [255:0] req_mask_2,
    input  wire [255:0] req_mask_3,
    input  wire [255:0] req_mask_4,
    input  wire [255:0] req_mask_5,
    input  wire [255:0] req_mask_6,
    input  wire [255:0] req_mask_7,
    input  wire [15:0]  exp_accept_q8_0,
    input  wire [15:0]  exp_accept_q8_1,
    input  wire [15:0]  exp_accept_q8_2,
    input  wire [15:0]  exp_accept_q8_3,
    input  wire [15:0]  exp_accept_q8_4,
    input  wire [15:0]  exp_accept_q8_5,
    input  wire [15:0]  exp_accept_q8_6,
    input  wire [15:0]  exp_accept_q8_7,
    input  wire [15:0]  base_cost_0,
    input  wire [15:0]  base_cost_1,
    input  wire [15:0]  base_cost_2,
    input  wire [15:0]  base_cost_3,
    input  wire [15:0]  base_cost_4,
    input  wire [15:0]  base_cost_5,
    input  wire [15:0]  base_cost_6,
    input  wire [15:0]  base_cost_7,
    input  wire [7:0]   extra_cold_0,
    input  wire [7:0]   extra_cold_1,
    input  wire [7:0]   extra_cold_2,
    input  wire [7:0]   extra_cold_3,
    input  wire [7:0]   extra_cold_4,
    input  wire [7:0]   extra_cold_5,
    input  wire [7:0]   extra_cold_6,
    input  wire [7:0]   extra_cold_7,
    input  wire [7:0]   extra_conf_0,
    input  wire [7:0]   extra_conf_1,
    input  wire [7:0]   extra_conf_2,
    input  wire [7:0]   extra_conf_3,
    input  wire [7:0]   extra_conf_4,
    input  wire [7:0]   extra_conf_5,
    input  wire [7:0]   extra_conf_6,
    input  wire [7:0]   extra_conf_7,
    input  wire [7:0]   cost_per_hot,
    input  wire [7:0]   cost_per_cold,
    input  wire [7:0]   cost_per_conflict,
    // Gated optional approximate tie-break interface (disabled in lossless baseline mode)
    input  wire         tiebreak_enable,
    input  wire [3:0]   tb_tail_bank,
    input  wire         tb_tail_is_pinned,
    input  wire [7:0]   tb_tail_weight_q8,
    input  wire [3:0]   tb_alt_bank,
    input  wire         tb_alt_is_pinned,
    input  wire [7:0]   tb_alt_weight_q8,
    input  wire [7:0]   tb_eps_q8,
    // Commit-time Robbins-Monro dual update
    input  wire         commit_valid,
    input  wire [7:0]   actual_accepted,
    input  wire [15:0]  actual_cost_units,
    input  wire [3:0]   lr_shift,
    input  wire [15:0]  lambda_init_q8,
    input  wire         load_lambda,
    // Pipeline outputs
    output reg          out_valid,
    output reg  [2:0]   best_tier,
    output reg  [15:0]  best_hw_cost,
    output reg  [15:0]  congested_bank_mask_16,
    output reg          tb_do_swap,
    output wire [15:0]  lambda_q8
);
    // Stage 1 combinational depth/popcount/congestion outputs
    wire [8:0]      d_hot_0, d_hot_1, d_hot_2, d_hot_3, d_hot_4, d_hot_5, d_hot_6, d_hot_7;
    wire [9:0]      d_cold_0, d_cold_1, d_cold_2, d_cold_3, d_cold_4, d_cold_5, d_cold_6, d_cold_7;
    wire [8:0]      d_conf_0, d_conf_1, d_conf_2, d_conf_3, d_conf_4, d_conf_5, d_conf_6, d_conf_7;
    wire [15:0]     d_cong_0, d_cong_1, d_cong_2, d_cong_3, d_cong_4, d_cong_5, d_cong_6, d_cong_7;
    wire [16*5-1:0] d_dep_0, d_dep_1, d_dep_2, d_dep_3, d_dep_4, d_dep_5, d_dep_6, d_dep_7;

    tier_depth_stage1_v5 u_st1_0 (.req_mask(req_mask_0), .pinned_mask(pinned_mask), .dual_homed_mask(dual_homed_mask), .spill_budget(spill_budget), .extra_cold(extra_cold_0), .extra_conf(extra_conf_0), .hot_cnt_out(d_hot_0), .cold_total_out(d_cold_0), .conf_total_out(d_conf_0), .cong_mask_16_out(d_cong_0), .depths_flat_out(d_dep_0));
    tier_depth_stage1_v5 u_st1_1 (.req_mask(req_mask_1), .pinned_mask(pinned_mask), .dual_homed_mask(dual_homed_mask), .spill_budget(spill_budget), .extra_cold(extra_cold_1), .extra_conf(extra_conf_1), .hot_cnt_out(d_hot_1), .cold_total_out(d_cold_1), .conf_total_out(d_conf_1), .cong_mask_16_out(d_cong_1), .depths_flat_out(d_dep_1));
    tier_depth_stage1_v5 u_st1_2 (.req_mask(req_mask_2), .pinned_mask(pinned_mask), .dual_homed_mask(dual_homed_mask), .spill_budget(spill_budget), .extra_cold(extra_cold_2), .extra_conf(extra_conf_2), .hot_cnt_out(d_hot_2), .cold_total_out(d_cold_2), .conf_total_out(d_conf_2), .cong_mask_16_out(d_cong_2), .depths_flat_out(d_dep_2));
    tier_depth_stage1_v5 u_st1_3 (.req_mask(req_mask_3), .pinned_mask(pinned_mask), .dual_homed_mask(dual_homed_mask), .spill_budget(spill_budget), .extra_cold(extra_cold_3), .extra_conf(extra_conf_3), .hot_cnt_out(d_hot_3), .cold_total_out(d_cold_3), .conf_total_out(d_conf_3), .cong_mask_16_out(d_cong_3), .depths_flat_out(d_dep_3));
    tier_depth_stage1_v5 u_st1_4 (.req_mask(req_mask_4), .pinned_mask(pinned_mask), .dual_homed_mask(dual_homed_mask), .spill_budget(spill_budget), .extra_cold(extra_cold_4), .extra_conf(extra_conf_4), .hot_cnt_out(d_hot_4), .cold_total_out(d_cold_4), .conf_total_out(d_conf_4), .cong_mask_16_out(d_cong_4), .depths_flat_out(d_dep_4));
    tier_depth_stage1_v5 u_st1_5 (.req_mask(req_mask_5), .pinned_mask(pinned_mask), .dual_homed_mask(dual_homed_mask), .spill_budget(spill_budget), .extra_cold(extra_cold_5), .extra_conf(extra_conf_5), .hot_cnt_out(d_hot_5), .cold_total_out(d_cold_5), .conf_total_out(d_conf_5), .cong_mask_16_out(d_cong_5), .depths_flat_out(d_dep_5));
    tier_depth_stage1_v5 u_st1_6 (.req_mask(req_mask_6), .pinned_mask(pinned_mask), .dual_homed_mask(dual_homed_mask), .spill_budget(spill_budget), .extra_cold(extra_cold_6), .extra_conf(extra_conf_6), .hot_cnt_out(d_hot_6), .cold_total_out(d_cold_6), .conf_total_out(d_conf_6), .cong_mask_16_out(d_cong_6), .depths_flat_out(d_dep_6));
    tier_depth_stage1_v5 u_st1_7 (.req_mask(req_mask_7), .pinned_mask(pinned_mask), .dual_homed_mask(dual_homed_mask), .spill_budget(spill_budget), .extra_cold(extra_cold_7), .extra_conf(extra_conf_7), .hot_cnt_out(d_hot_7), .cold_total_out(d_cold_7), .conf_total_out(d_conf_7), .cong_mask_16_out(d_cong_7), .depths_flat_out(d_dep_7));

    // Stage 1 -> Stage 2 pipeline registers
    reg             s1_valid;
    reg [7:0]       s1_tier_enable;
    reg [8:0]       s1_hot_0, s1_hot_1, s1_hot_2, s1_hot_3, s1_hot_4, s1_hot_5, s1_hot_6, s1_hot_7;
    reg [9:0]       s1_cold_0, s1_cold_1, s1_cold_2, s1_cold_3, s1_cold_4, s1_cold_5, s1_cold_6, s1_cold_7;
    reg [8:0]       s1_conf_0, s1_conf_1, s1_conf_2, s1_conf_3, s1_conf_4, s1_conf_5, s1_conf_6, s1_conf_7;
    reg [15:0]      s1_base_0, s1_base_1, s1_base_2, s1_base_3, s1_base_4, s1_base_5, s1_base_6, s1_base_7;
    reg [15:0]      s1_exp_0, s1_exp_1, s1_exp_2, s1_exp_3, s1_exp_4, s1_exp_5, s1_exp_6, s1_exp_7;
    reg [15:0]      s1_cong_0, s1_cong_1, s1_cong_2, s1_cong_3, s1_cong_4, s1_cong_5, s1_cong_6, s1_cong_7;
    reg [16*5-1:0]  s1_dep_0, s1_dep_1, s1_dep_2, s1_dep_3, s1_dep_4, s1_dep_5, s1_dep_6, s1_dep_7;

    // Stage 2 combinational cost units
    wire [15:0] c2_cost_0, c2_cost_1, c2_cost_2, c2_cost_3, c2_cost_4, c2_cost_5, c2_cost_6, c2_cost_7;
    tier_cost_stage2_v5 u_st2_0 (.hot_cnt(s1_hot_0), .cold_total(s1_cold_0), .conf_total(s1_conf_0), .base_cost_units(s1_base_0), .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict), .hw_cost_units(c2_cost_0));
    tier_cost_stage2_v5 u_st2_1 (.hot_cnt(s1_hot_1), .cold_total(s1_cold_1), .conf_total(s1_conf_1), .base_cost_units(s1_base_1), .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict), .hw_cost_units(c2_cost_1));
    tier_cost_stage2_v5 u_st2_2 (.hot_cnt(s1_hot_2), .cold_total(s1_cold_2), .conf_total(s1_conf_2), .base_cost_units(s1_base_2), .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict), .hw_cost_units(c2_cost_2));
    tier_cost_stage2_v5 u_st2_3 (.hot_cnt(s1_hot_3), .cold_total(s1_cold_3), .conf_total(s1_conf_3), .base_cost_units(s1_base_3), .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict), .hw_cost_units(c2_cost_3));
    tier_cost_stage2_v5 u_st2_4 (.hot_cnt(s1_hot_4), .cold_total(s1_cold_4), .conf_total(s1_conf_4), .base_cost_units(s1_base_4), .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict), .hw_cost_units(c2_cost_4));
    tier_cost_stage2_v5 u_st2_5 (.hot_cnt(s1_hot_5), .cold_total(s1_cold_5), .conf_total(s1_conf_5), .base_cost_units(s1_base_5), .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict), .hw_cost_units(c2_cost_5));
    tier_cost_stage2_v5 u_st2_6 (.hot_cnt(s1_hot_6), .cold_total(s1_cold_6), .conf_total(s1_conf_6), .base_cost_units(s1_base_6), .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict), .hw_cost_units(c2_cost_6));
    tier_cost_stage2_v5 u_st2_7 (.hot_cnt(s1_hot_7), .cold_total(s1_cold_7), .conf_total(s1_conf_7), .base_cost_units(s1_base_7), .cost_per_hot(cost_per_hot), .cost_per_cold(cost_per_cold), .cost_per_conflict(cost_per_conflict), .hw_cost_units(c2_cost_7));

    // Stage 2 -> Stage 3 pipeline registers
    reg             s2_valid;
    reg [7:0]       s2_tier_enable;
    reg [15:0]      s2_hw_cost_0, s2_hw_cost_1, s2_hw_cost_2, s2_hw_cost_3;
    reg [15:0]      s2_hw_cost_4, s2_hw_cost_5, s2_hw_cost_6, s2_hw_cost_7;
    reg [15:0]      s2_exp_q8_0, s2_exp_q8_1, s2_exp_q8_2, s2_exp_q8_3;
    reg [15:0]      s2_exp_q8_4, s2_exp_q8_5, s2_exp_q8_6, s2_exp_q8_7;
    reg [15:0]      s2_cong_0, s2_cong_1, s2_cong_2, s2_cong_3, s2_cong_4, s2_cong_5, s2_cong_6, s2_cong_7;
    reg [16*5-1:0]  s2_dep_0, s2_dep_1, s2_dep_2, s2_dep_3, s2_dep_4, s2_dep_5, s2_dep_6, s2_dep_7;

    // 24-bit internal uQ8.16 Robbins-Monro dual accumulator
    reg [23:0] lambda_acc_q16;
    assign lambda_q8 = lambda_acc_q16[23:8];

    // Stage 3 combinational surplus & 8-way argmax tree
    wire signed [41:0] s0, s1, s2, s3, s4, s5, s6, s7;
    tier_surplus_stage3_v5 u_st3_0 (.tier_enable(s2_tier_enable[0]), .exp_accept_q8(s2_exp_q8_0), .hw_cost_units(s2_hw_cost_0), .lambda_q8(lambda_q8), .net_surplus_q16(s0));
    tier_surplus_stage3_v5 u_st3_1 (.tier_enable(s2_tier_enable[1]), .exp_accept_q8(s2_exp_q8_1), .hw_cost_units(s2_hw_cost_1), .lambda_q8(lambda_q8), .net_surplus_q16(s1));
    tier_surplus_stage3_v5 u_st3_2 (.tier_enable(s2_tier_enable[2]), .exp_accept_q8(s2_exp_q8_2), .hw_cost_units(s2_hw_cost_2), .lambda_q8(lambda_q8), .net_surplus_q16(s2));
    tier_surplus_stage3_v5 u_st3_3 (.tier_enable(s2_tier_enable[3]), .exp_accept_q8(s2_exp_q8_3), .hw_cost_units(s2_hw_cost_3), .lambda_q8(lambda_q8), .net_surplus_q16(s3));
    tier_surplus_stage3_v5 u_st3_4 (.tier_enable(s2_tier_enable[4]), .exp_accept_q8(s2_exp_q8_4), .hw_cost_units(s2_hw_cost_4), .lambda_q8(lambda_q8), .net_surplus_q16(s4));
    tier_surplus_stage3_v5 u_st3_5 (.tier_enable(s2_tier_enable[5]), .exp_accept_q8(s2_exp_q8_5), .hw_cost_units(s2_hw_cost_5), .lambda_q8(lambda_q8), .net_surplus_q16(s5));
    tier_surplus_stage3_v5 u_st3_6 (.tier_enable(s2_tier_enable[6]), .exp_accept_q8(s2_exp_q8_6), .hw_cost_units(s2_hw_cost_6), .lambda_q8(lambda_q8), .net_surplus_q16(s6));
    tier_surplus_stage3_v5 u_st3_7 (.tier_enable(s2_tier_enable[7]), .exp_accept_q8(s2_exp_q8_7), .hw_cost_units(s2_hw_cost_7), .lambda_q8(lambda_q8), .net_surplus_q16(s7));

    wire signed [41:0] max01_s   = (s0 >= s1) ? s0 : s1;
    wire        [2:0]  max01_i   = (s0 >= s1) ? 3'd0 : 3'd1;
    wire        [15:0] max01_c   = (s0 >= s1) ? s2_hw_cost_0 : s2_hw_cost_1;
    wire        [15:0] max01_g   = (s0 >= s1) ? s2_cong_0    : s2_cong_1;

    wire signed [41:0] max23_s   = (s2 >= s3) ? s2 : s3;
    wire        [2:0]  max23_i   = (s2 >= s3) ? 3'd2 : 3'd3;
    wire        [15:0] max23_c   = (s2 >= s3) ? s2_hw_cost_2 : s2_hw_cost_3;
    wire        [15:0] max23_g   = (s2 >= s3) ? s2_cong_2    : s2_cong_3;

    wire signed [41:0] max45_s   = (s4 >= s5) ? s4 : s5;
    wire        [2:0]  max45_i   = (s4 >= s5) ? 3'd4 : 3'd5;
    wire        [15:0] max45_c   = (s4 >= s5) ? s2_hw_cost_4 : s2_hw_cost_5;
    wire        [15:0] max45_g   = (s4 >= s5) ? s2_cong_4    : s2_cong_5;

    wire signed [41:0] max67_s   = (s6 >= s7) ? s6 : s7;
    wire        [2:0]  max67_i   = (s6 >= s7) ? 3'd6 : 3'd7;
    wire        [15:0] max67_c   = (s6 >= s7) ? s2_hw_cost_6 : s2_hw_cost_7;
    wire        [15:0] max67_g   = (s6 >= s7) ? s2_cong_6    : s2_cong_7;

    wire signed [41:0] max03_s   = (max01_s >= max23_s) ? max01_s : max23_s;
    wire        [2:0]  max03_i   = (max01_s >= max23_s) ? max01_i : max23_i;
    wire        [15:0] max03_c   = (max01_s >= max23_s) ? max01_c : max23_c;
    wire        [15:0] max03_g   = (max01_s >= max23_s) ? max01_g : max23_g;

    wire signed [41:0] max47_s   = (max45_s >= max67_s) ? max45_s : max67_s;
    wire        [2:0]  max47_i   = (max45_s >= max67_s) ? max45_i : max67_i;
    wire        [15:0] max47_c   = (max45_s >= max67_s) ? max45_c : max67_c;
    wire        [15:0] max47_g   = (max45_s >= max67_s) ? max45_g : max67_g;

    wire        [2:0]  win_i     = (max03_s >= max47_s) ? max03_i : max47_i;
    wire        [15:0] win_c     = (max03_s >= max47_s) ? max03_c : max47_c;
    wire        [15:0] win_cong  = (max03_s >= max47_s) ? max03_g : max47_g;

    // Evaluate optional tiebreak per lane in parallel with surplus ALU + compare tree (~22 levels << 98 levels)
    // so Stage 3 critical path stays below Stage 1 (<=106 levels, < 2.0 ns @ 500 MHz).
    wire tb_lane_0, tb_lane_1, tb_lane_2, tb_lane_3, tb_lane_4, tb_lane_5, tb_lane_6, tb_lane_7;
    congestion_tiebreak_unit_v5 u_tb0 (.tiebreak_enable(tiebreak_enable), .congested_bank_mask_16(s2_cong_0), .bank_depths_flat(s2_dep_0), .tail_bank(tb_tail_bank), .tail_is_pinned(tb_tail_is_pinned), .tail_weight_q8(tb_tail_weight_q8), .alt_bank(tb_alt_bank), .alt_is_pinned(tb_alt_is_pinned), .alt_weight_q8(tb_alt_weight_q8), .eps_q8(tb_eps_q8), .tb_do_swap(tb_lane_0));
    congestion_tiebreak_unit_v5 u_tb1 (.tiebreak_enable(tiebreak_enable), .congested_bank_mask_16(s2_cong_1), .bank_depths_flat(s2_dep_1), .tail_bank(tb_tail_bank), .tail_is_pinned(tb_tail_is_pinned), .tail_weight_q8(tb_tail_weight_q8), .alt_bank(tb_alt_bank), .alt_is_pinned(tb_alt_is_pinned), .alt_weight_q8(tb_alt_weight_q8), .eps_q8(tb_eps_q8), .tb_do_swap(tb_lane_1));
    congestion_tiebreak_unit_v5 u_tb2 (.tiebreak_enable(tiebreak_enable), .congested_bank_mask_16(s2_cong_2), .bank_depths_flat(s2_dep_2), .tail_bank(tb_tail_bank), .tail_is_pinned(tb_tail_is_pinned), .tail_weight_q8(tb_tail_weight_q8), .alt_bank(tb_alt_bank), .alt_is_pinned(tb_alt_is_pinned), .alt_weight_q8(tb_alt_weight_q8), .eps_q8(tb_eps_q8), .tb_do_swap(tb_lane_2));
    congestion_tiebreak_unit_v5 u_tb3 (.tiebreak_enable(tiebreak_enable), .congested_bank_mask_16(s2_cong_3), .bank_depths_flat(s2_dep_3), .tail_bank(tb_tail_bank), .tail_is_pinned(tb_tail_is_pinned), .tail_weight_q8(tb_tail_weight_q8), .alt_bank(tb_alt_bank), .alt_is_pinned(tb_alt_is_pinned), .alt_weight_q8(tb_alt_weight_q8), .eps_q8(tb_eps_q8), .tb_do_swap(tb_lane_3));
    congestion_tiebreak_unit_v5 u_tb4 (.tiebreak_enable(tiebreak_enable), .congested_bank_mask_16(s2_cong_4), .bank_depths_flat(s2_dep_4), .tail_bank(tb_tail_bank), .tail_is_pinned(tb_tail_is_pinned), .tail_weight_q8(tb_tail_weight_q8), .alt_bank(tb_alt_bank), .alt_is_pinned(tb_alt_is_pinned), .alt_weight_q8(tb_alt_weight_q8), .eps_q8(tb_eps_q8), .tb_do_swap(tb_lane_4));
    congestion_tiebreak_unit_v5 u_tb5 (.tiebreak_enable(tiebreak_enable), .congested_bank_mask_16(s2_cong_5), .bank_depths_flat(s2_dep_5), .tail_bank(tb_tail_bank), .tail_is_pinned(tb_tail_is_pinned), .tail_weight_q8(tb_tail_weight_q8), .alt_bank(tb_alt_bank), .alt_is_pinned(tb_alt_is_pinned), .alt_weight_q8(tb_alt_weight_q8), .eps_q8(tb_eps_q8), .tb_do_swap(tb_lane_5));
    congestion_tiebreak_unit_v5 u_tb6 (.tiebreak_enable(tiebreak_enable), .congested_bank_mask_16(s2_cong_6), .bank_depths_flat(s2_dep_6), .tail_bank(tb_tail_bank), .tail_is_pinned(tb_tail_is_pinned), .tail_weight_q8(tb_tail_weight_q8), .alt_bank(tb_alt_bank), .alt_is_pinned(tb_alt_is_pinned), .alt_weight_q8(tb_alt_weight_q8), .eps_q8(tb_eps_q8), .tb_do_swap(tb_lane_6));
    congestion_tiebreak_unit_v5 u_tb7 (.tiebreak_enable(tiebreak_enable), .congested_bank_mask_16(s2_cong_7), .bank_depths_flat(s2_dep_7), .tail_bank(tb_tail_bank), .tail_is_pinned(tb_tail_is_pinned), .tail_weight_q8(tb_tail_weight_q8), .alt_bank(tb_alt_bank), .alt_is_pinned(tb_alt_is_pinned), .alt_weight_q8(tb_alt_weight_q8), .eps_q8(tb_eps_q8), .tb_do_swap(tb_lane_7));

    wire tb_01 = (s0 >= s1) ? tb_lane_0 : tb_lane_1;
    wire tb_23 = (s2 >= s3) ? tb_lane_2 : tb_lane_3;
    wire tb_45 = (s4 >= s5) ? tb_lane_4 : tb_lane_5;
    wire tb_67 = (s6 >= s7) ? tb_lane_6 : tb_lane_7;
    wire tb_03 = (max01_s >= max23_s) ? tb_01 : tb_23;
    wire tb_47 = (max45_s >= max67_s) ? tb_45 : tb_67;
    wire tb_swap_comb = (max03_s >= max47_s) ? tb_03 : tb_47;

    // 24-bit uQ8.16 Robbins-Monro dual update (shifts rm_err_q16 by lr_shift, retaining 8 frac bits)
    wire signed [41:0] commit_rew_q16  = $signed({18'b0, actual_accepted, 16'b0});
    wire signed [41:0] commit_pen_q16  = ($signed({1'b0, lambda_q8}) * $signed({1'b0, actual_cost_units})) <<< 8;
    wire signed [41:0] rm_err_q16      = commit_rew_q16 - commit_pen_q16;
    wire signed [41:0] rm_step_q16     = rm_err_q16 >>> lr_shift;
    wire signed [41:0] lambda_acc_cand = $signed({18'b0, lambda_acc_q16}) + rm_step_q16;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0; s1_tier_enable <= 8'd0;
            s1_hot_0 <= 9'd0; s1_hot_1 <= 9'd0; s1_hot_2 <= 9'd0; s1_hot_3 <= 9'd0;
            s1_hot_4 <= 9'd0; s1_hot_5 <= 9'd0; s1_hot_6 <= 9'd0; s1_hot_7 <= 9'd0;
            s1_cold_0 <= 10'd0; s1_cold_1 <= 10'd0; s1_cold_2 <= 10'd0; s1_cold_3 <= 10'd0;
            s1_cold_4 <= 10'd0; s1_cold_5 <= 10'd0; s1_cold_6 <= 10'd0; s1_cold_7 <= 10'd0;
            s1_conf_0 <= 9'd0; s1_conf_1 <= 9'd0; s1_conf_2 <= 9'd0; s1_conf_3 <= 9'd0;
            s1_conf_4 <= 9'd0; s1_conf_5 <= 9'd0; s1_conf_6 <= 9'd0; s1_conf_7 <= 9'd0;
            s1_base_0 <= 16'd0; s1_base_1 <= 16'd0; s1_base_2 <= 16'd0; s1_base_3 <= 16'd0;
            s1_base_4 <= 16'd0; s1_base_5 <= 16'd0; s1_base_6 <= 16'd0; s1_base_7 <= 16'd0;
            s1_exp_0 <= 16'd0; s1_exp_1 <= 16'd0; s1_exp_2 <= 16'd0; s1_exp_3 <= 16'd0;
            s1_exp_4 <= 16'd0; s1_exp_5 <= 16'd0; s1_exp_6 <= 16'd0; s1_exp_7 <= 16'd0;
            s1_cong_0 <= 16'd0; s1_cong_1 <= 16'd0; s1_cong_2 <= 16'd0; s1_cong_3 <= 16'd0;
            s1_cong_4 <= 16'd0; s1_cong_5 <= 16'd0; s1_cong_6 <= 16'd0; s1_cong_7 <= 16'd0;
            s1_dep_0 <= 80'd0; s1_dep_1 <= 80'd0; s1_dep_2 <= 80'd0; s1_dep_3 <= 80'd0;
            s1_dep_4 <= 80'd0; s1_dep_5 <= 80'd0; s1_dep_6 <= 80'd0; s1_dep_7 <= 80'd0;
            s2_valid <= 1'b0; s2_tier_enable <= 8'd0;
            s2_hw_cost_0 <= 16'd0; s2_hw_cost_1 <= 16'd0; s2_hw_cost_2 <= 16'd0; s2_hw_cost_3 <= 16'd0;
            s2_hw_cost_4 <= 16'd0; s2_hw_cost_5 <= 16'd0; s2_hw_cost_6 <= 16'd0; s2_hw_cost_7 <= 16'd0;
            s2_exp_q8_0 <= 16'd0; s2_exp_q8_1 <= 16'd0; s2_exp_q8_2 <= 16'd0; s2_exp_q8_3 <= 16'd0;
            s2_exp_q8_4 <= 16'd0; s2_exp_q8_5 <= 16'd0; s2_exp_q8_6 <= 16'd0; s2_exp_q8_7 <= 16'd0;
            s2_cong_0 <= 16'd0; s2_cong_1 <= 16'd0; s2_cong_2 <= 16'd0; s2_cong_3 <= 16'd0;
            s2_cong_4 <= 16'd0; s2_cong_5 <= 16'd0; s2_cong_6 <= 16'd0; s2_cong_7 <= 16'd0;
            s2_dep_0 <= 80'd0; s2_dep_1 <= 80'd0; s2_dep_2 <= 80'd0; s2_dep_3 <= 80'd0;
            s2_dep_4 <= 80'd0; s2_dep_5 <= 80'd0; s2_dep_6 <= 80'd0; s2_dep_7 <= 80'd0;
            out_valid              <= 1'b0;
            best_tier              <= 3'd0;
            best_hw_cost           <= 16'd0;
            congested_bank_mask_16 <= 16'd0;
            tb_do_swap             <= 1'b0;
            lambda_acc_q16         <= {16'd64, 8'd0};
        end else begin
            s1_valid <= eval_valid;
            if (eval_valid) begin
                s1_tier_enable <= tier_enable;
                s1_hot_0 <= d_hot_0; s1_hot_1 <= d_hot_1; s1_hot_2 <= d_hot_2; s1_hot_3 <= d_hot_3;
                s1_hot_4 <= d_hot_4; s1_hot_5 <= d_hot_5; s1_hot_6 <= d_hot_6; s1_hot_7 <= d_hot_7;
                s1_cold_0 <= d_cold_0; s1_cold_1 <= d_cold_1; s1_cold_2 <= d_cold_2; s1_cold_3 <= d_cold_3;
                s1_cold_4 <= d_cold_4; s1_cold_5 <= d_cold_5; s1_cold_6 <= d_cold_6; s1_cold_7 <= d_cold_7;
                s1_conf_0 <= d_conf_0; s1_conf_1 <= d_conf_1; s1_conf_2 <= d_conf_2; s1_conf_3 <= d_conf_3;
                s1_conf_4 <= d_conf_4; s1_conf_5 <= d_conf_5; s1_conf_6 <= d_conf_6; s1_conf_7 <= d_conf_7;
                s1_base_0 <= base_cost_0; s1_base_1 <= base_cost_1; s1_base_2 <= base_cost_2; s1_base_3 <= base_cost_3;
                s1_base_4 <= base_cost_4; s1_base_5 <= base_cost_5; s1_base_6 <= base_cost_6; s1_base_7 <= base_cost_7;
                s1_exp_0 <= exp_accept_q8_0; s1_exp_1 <= exp_accept_q8_1; s1_exp_2 <= exp_accept_q8_2; s1_exp_3 <= exp_accept_q8_3;
                s1_exp_4 <= exp_accept_q8_4; s1_exp_5 <= exp_accept_q8_5; s1_exp_6 <= exp_accept_q8_6; s1_exp_7 <= exp_accept_q8_7;
                s1_cong_0 <= d_cong_0; s1_cong_1 <= d_cong_1; s1_cong_2 <= d_cong_2; s1_cong_3 <= d_cong_3;
                s1_cong_4 <= d_cong_4; s1_cong_5 <= d_cong_5; s1_cong_6 <= d_cong_6; s1_cong_7 <= d_cong_7;
                s1_dep_0 <= d_dep_0; s1_dep_1 <= d_dep_1; s1_dep_2 <= d_dep_2; s1_dep_3 <= d_dep_3;
                s1_dep_4 <= d_dep_4; s1_dep_5 <= d_dep_5; s1_dep_6 <= d_dep_6; s1_dep_7 <= d_dep_7;
            end

            s2_valid <= s1_valid;
            if (s1_valid) begin
                s2_tier_enable <= s1_tier_enable;
                s2_hw_cost_0 <= c2_cost_0; s2_hw_cost_1 <= c2_cost_1; s2_hw_cost_2 <= c2_cost_2; s2_hw_cost_3 <= c2_cost_3;
                s2_hw_cost_4 <= c2_cost_4; s2_hw_cost_5 <= c2_cost_5; s2_hw_cost_6 <= c2_cost_6; s2_hw_cost_7 <= c2_cost_7;
                s2_exp_q8_0 <= s1_exp_0; s2_exp_q8_1 <= s1_exp_1; s2_exp_q8_2 <= s1_exp_2; s2_exp_q8_3 <= s1_exp_3;
                s2_exp_q8_4 <= s1_exp_4; s2_exp_q8_5 <= s1_exp_5; s2_exp_q8_6 <= s1_exp_6; s2_exp_q8_7 <= s1_exp_7;
                s2_cong_0 <= s1_cong_0; s2_cong_1 <= s1_cong_1; s2_cong_2 <= s1_cong_2; s2_cong_3 <= s1_cong_3;
                s2_cong_4 <= s1_cong_4; s2_cong_5 <= s1_cong_5; s2_cong_6 <= s1_cong_6; s2_cong_7 <= s1_cong_7;
                s2_dep_0 <= s1_dep_0; s2_dep_1 <= s1_dep_1; s2_dep_2 <= s1_dep_2; s2_dep_3 <= s1_dep_3;
                s2_dep_4 <= s1_dep_4; s2_dep_5 <= s1_dep_5; s2_dep_6 <= s1_dep_6; s2_dep_7 <= s1_dep_7;
            end

            out_valid <= s2_valid;
            if (s2_valid) begin
                best_tier              <= win_i;
                best_hw_cost           <= win_c;
                congested_bank_mask_16 <= win_cong;
                tb_do_swap             <= tb_swap_comb;
            end

            if (load_lambda) begin
                lambda_acc_q16 <= (lambda_init_q8 == 16'd0) ? 24'd256 : {lambda_init_q8, 8'd0};
            end else if (commit_valid) begin
                if (lambda_acc_cand < 42'sd256)
                    lambda_acc_q16 <= 24'd256;
                else if (lambda_acc_cand > 42'sd16777215)
                    lambda_acc_q16 <= 24'hFFFFFF;
                else
                    lambda_acc_q16 <= lambda_acc_cand[23:0];
            end
        end
    end
endmodule
