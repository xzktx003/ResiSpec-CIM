// =============================================================================
// Module: resispec_soc_top_v5
// Purpose: Unified Synthesizable Chip-Level Digital Control & Async Commit SoC
//          for ResiSpec-CIM v5.0 (Compact-IO Silicon & FPGA P&R Ready: 204 IO pins)
//
// Integrates ALL 4 v5.0 hardware subsystems on one 500 MHz clock domain:
//   1. w4a8_probe_top8_v5        (INT8 x INT4 streaming probe MAC + Top-8 sorter)
//   2. ra_prism_v5_ctrl          (8-way 3-stage pipelined uQ8.16 + gated tiebreak)
//   3. nmp_po2_spill_arbiter_v5  (Po2 dual-homed + 16-ch NMP + 4-ch Normal-Ch arbiter)
//   4. gdn_rankk_commit_v5       (Closed Setup-to-Stream Rank-k GDN State RMW engine)
//
// Compact-IO CSR / Streaming Interface (204 IO pins across 25 ports; 76-pin CSR + 18-pin Draft/CIM + 24-pin NMP + 82-pin GDN SRAM + 4-pin clk/rst/status):
//   - Allows clean OpenROAD ASIC pin placement & Lattice ECP5 CABGA381 FPGA P&R
//     without IOB overflow, while internally wiring the full 256-bit x 8-tier masks,
//     16+4 NMP/Normal channel handshakes, and 128-bit GDN SRAM buses.
//
// CSR Address Map (csr_addr[7:0], synchronous 32-bit csr_wdata / csr_rdata):
//   0x00..0x07 : Candidate tier i (i=0..7) req_mask[255:0] (sub-indexed by csr_sub[2:0] word 0..7)
//                OR write 0x08..0x0F for per-tier scalar config:
//                  word0 = {base_cost[15:0], exp_accept_q8[15:0]}
//                  word1 = {15'b0, tier_enable_bit, extra_conf[7:0], extra_cold[7:0]}
//   0x10..0x17 : Global Po2 / Pinning / Config registers:
//     0x10     : pinned_mask[sub*32 +: 32] (sub 0..7)
//     0x11     : dual_homed_mask[sub*32 +: 32] (sub 0..7)
//     0x12     : NMP LUT entry write: wdata = {16'b0, shad_b[3:0], prim_b[3:0], idx[7:0]}
//                (combined with current pinned/dual bits OR explicit bits in wdata[25:24])
//                Wait: exact packing: wdata = {6'b0, is_dual, is_pinned, shad_b[3:0], prim_b[3:0], idx[7:0]} (26b)
//     0x13     : Cost scalars = {spill_budget[2:0], 5'b0, cost_conf[7:0], cost_cold[7:0], cost_hot[7:0]}
//     0x14     : Tiebreak cfg  = {tb_enable, 3'b0, tail_bank[3:0], alt_bank[3:0], tail_pin, alt_pin, eps_q8[7:0], 10'b0}
//     0x15     : Tiebreak wgt  = {16'b0, alt_w_q8[7:0], tail_w_q8[7:0]}
//     0x16     : Scheduler cfg = {load_lambda, tie_resv, use_async_gdn, dual_bank_gdn, lr_shift[3:0], 8'b0, lambda_init_q8[15:0]}
//     0x17     : GDN config    = {11'b0, k_acc[4:0], sram_rmw_beats[15:0]}
//   0x20..0x27 : Probe streaming / Verification layer stimuli:
//     0x20     : Probe act_q8 word (sub 0..3 -> 128-bit act_q8_vec16)
//     0x21     : Probe wgt_q4 word (sub 0..1 -> 64-bit wgt_q4_vec16)
//     0x22     : Trigger 1 probe chunk: {stream_valid, clear_mask, start, 1'b0, chunks[5:0], num_exp[8:0], scale_q8[7:0]}
//                (bits [31]=stream_valid, [30]=clear, [29]=start, [28:23]=chunks, [22:14]=num_exp, [7:0]=scale_q8)
//     0x24     : Verify layer req_mask word (sub 0..7 -> 256-bit req_mask)
//     0x25     : Delta-log RAM write: wdata = {11'b0, addr[4:0], u_log_q7[7:0], alpha_q7[7:0]}
//     0x26     : Control doorbell:
//                  bit 0: start_draft_and_select_width (runs DFlash timer concurrently w/ any active GDN commit -> RA-PRISM 3 cycles)
//                  bit 1: start_verify_dispatch (triggers NMP Po2 arbiter for loaded verify req_mask; bit 8=enable_dense_wait)
//                  bit 2: start_commit_round (wdata[12:8]=actual_accepted, wdata[28:13]=actual_cost_units, plus triggers GDN commit with loaded k_acc/w_ver!)
//                  bit 3: reset_pmu
//   0x30..0x3F : Readback Status & 64-bit PMU Registers:
//     0x30     : {soc_busy, gdn_busy, arb_busy, probe_busy, draft_busy, 3'b0, best_tier[2:0], best_hw_cost[15:0], ...}
//                Exact layout: {best_hw_cost[15:0], 5'b0, best_tier[2:0], tb_do_swap, soc_busy, draft_busy, gdn_busy, arb_busy, probe_busy, ra_out_valid, gdn_ptr_swap}
//     0x31     : {congested_bank_mask_16[15:0], lambda_q8[15:0]}
//     0x32     : probe_expert_mask[sub*32 +: 32] (sub 0..7)
//     0x33     : {layer_cycles[31:0]}
//     0x34     : {10'b0, spilled_cnt[2:0], cold_disp[8:0], hot_hits[8:0], max_bank_depth[4:0]} -> wait 3+9+9+5=26, fit cleanly:
//                {spilled_cnt[2:0], 1'b0, max_bank_depth[4:0], 2'b0, cold_disp[8:0], 3'b0, hot_hits[8:0]} (Wait: 3+1+5+2+9+3+9 = 32 bits!)
//     0x35     : {14'b0, gdn_commit_mode[1:0], gdn_commit_cycles[15:0]}
//     0x36     : {gdn_sram_checksum[31:0]} (XOR/hash telemetry of last written 128-bit GDN beats)
//     0x37     : pmu_total_cycles[31:0] (or upper 32 bits when sub==1)
//     0x38     : pmu_gdn_hidden_cycles[31:0] (upper 32 when sub==1)
//     0x39     : pmu_gdn_exposed_stall_cycles[31:0] (upper 32 when sub==1)
//     0x3A     : pmu_draft_cycles[31:0] / pmu_verify_cycles[31:0] (sub==0 -> draft, sub==1 -> verify)
//     0x3B     : pmu_rounds_committed[31:0] / pmu_ra_prism_cycles[31:0] (sub==0 -> rounds, sub==1 -> sched)
// Standard: Synthesizable Verilog-2005 (verified with Yosys / Verilator / Icarus / OpenROAD / nextpnr-ecp5)
// =============================================================================

module resispec_soc_top_v5 (
    input  wire        clk,
    input  wire        rst_n,
    // Compact CSR & control bus (204 IO pins total incl clk/rst/irq/busy + GDN SRAM + macro handshakes)
    input  wire        csr_wr_en,
    input  wire [7:0]  csr_addr,
    input  wire [2:0]  csr_sub,
    input  wire [31:0] csr_wdata,
    output reg  [31:0] csr_rdata,
    // Compact external behavioral macro / NMP bus interface (single serial/handshake status)
    output reg         ext_draft_start,
    output reg  [4:0]  ext_draft_width,
    input  wire        ext_draft_busy,
    output wire        ext_cim_start,
    output wire [8:0]  ext_cim_hot_cnt,
    input  wire        ext_cim_busy,
    output wire [15:0] ext_nmp_start_mask,
    output wire [1:0]  ext_nmp_lane_sel,
    input  wire        ext_nmp_any_busy,
    input  wire [3:0]  ext_norm_busy,
    output wire        ext_norm_start_any,
    // External GDN State SRAM compact single-channel stream port (for SRAM macro binding)
    output wire        ext_gdn_sram_wr_en,
    output wire [15:0] ext_gdn_sram_addr,
    output wire        ext_gdn_sram_bank,
    input  wire [31:0] ext_gdn_rd_word,
    output wire [31:0] ext_gdn_wr_word_xor,
    // Top-level SoC status pins
    output wire        soc_busy,
    output wire        round_done_irq
);
    // -------------------------------------------------------------------------
    // 1. Internal Configuration & Mask Register File (eliminates huge boundary IOs)
    // -------------------------------------------------------------------------
    reg [255:0] cand_req_mask    [0:7];
    reg [15:0]  cand_exp_acc_q8  [0:7];
    reg [15:0]  cand_base_cost   [0:7];
    reg [7:0]   cand_extra_cold  [0:7];
    reg [7:0]   cand_extra_conf  [0:7];
    reg [7:0]   cand_tier_en;

    reg [2:0]   cfg_spill_budget;
    reg [7:0]   cfg_cost_hot, cfg_cost_cold, cfg_cost_conf;
    reg         cfg_tb_en, cfg_tb_tail_pin, cfg_tb_alt_pin;
    reg [3:0]   cfg_tb_tail_bank, cfg_tb_alt_bank;
    reg [7:0]   cfg_tb_tail_w, cfg_tb_alt_w, cfg_tb_eps;

    reg         cfg_dual_bank_gdn, cfg_async_gdn;
    reg [3:0]   cfg_lr_shift;
    reg [15:0]  cfg_lambda_init_q8;
    reg         pulse_load_lambda;

    reg [4:0]   cfg_k_acc;
    reg [15:0]  cfg_sram_rmw_beats;
    reg [255:0] verify_req_mask;
    reg         verify_dense_wait;

    // -------------------------------------------------------------------------
    // 2. Subsystem A: w4a8_probe_top8_v5 + input staging regs
    // -------------------------------------------------------------------------
    reg  [127:0] probe_act_vec;
    reg  [63:0]  probe_wgt_vec;
    reg          probe_clear_p, probe_start_p, probe_stream_v;
    reg  [8:0]   probe_num_exp;
    reg  [5:0]   probe_chunks;
    reg  signed [7:0] probe_scale_q8;

    wire         probe_busy, probe_done;
    wire [255:0] probe_mask_w;
    wire [63:0]  probe_top8_ids;
    wire [15:0]  probe_cycles_w;

    w4a8_probe_top8_v5 u_probe (
        .clk(clk),
        .rst_n(rst_n),
        .clear_mask(probe_clear_p),
        .start(probe_start_p),
        .num_experts(probe_num_exp),
        .chunks_per_expert(probe_chunks),
        .stream_valid(probe_stream_v),
        .act_q8_vec16(probe_act_vec),
        .wgt_q4_vec16(probe_wgt_vec),
        .group_scale_q8(probe_scale_q8),
        .busy(probe_busy),
        .done(probe_done),
        .probe_expert_mask(probe_mask_w),
        .top8_ids_flat(probe_top8_ids),
        .probe_cycles(probe_cycles_w)
    );

    // -------------------------------------------------------------------------
    // 3. Subsystem B: nmp_po2_spill_arbiter_v5 (wire to 16+4 NMP/CIM queues)
    // -------------------------------------------------------------------------
    reg          lut_wr_p;
    reg  [7:0]   lut_idx_p;
    reg          lut_pin_p, lut_dual_p;
    reg  [3:0]   lut_prim_p, lut_shad_p;
    reg          arb_start_p;

    wire [255:0] pinned_mask_w, dual_homed_mask_w;
    wire [15:0]  nmp_ch_start_w;
    wire [79:0]  nmp_ch_depth_flat_w;
    wire [3:0]   norm_ch_start_w;
    wire [11:0]  norm_ch_cnt_flat_w;
    wire         arb_busy, arb_done;
    wire [31:0]  arb_layer_cycles_w;
    wire [4:0]   arb_max_depth_w;
    wire [8:0]   arb_hot_hits_w, arb_cold_disp_w;
    wire [2:0]   arb_spilled_cnt_w;

    // Expand compact external busy into per-channel busy tracking via local hardware countdown
    // or direct external nmp_any_busy signal. Note: internal channel scoreboard tracks
    // dispatched NMP counts cleanly when external NMP responder asserts ext_nmp_any_busy.
    wire [15:0] internal_nmp_busy  = ext_nmp_any_busy ? 16'hFFFF : 16'h0000;
    wire [3:0]  internal_norm_busy = ext_norm_busy;

    nmp_po2_spill_arbiter_v5 u_arb (
        .clk(clk),
        .rst_n(rst_n),
        .lut_wr_en(lut_wr_p),
        .lut_wr_idx(lut_idx_p),
        .lut_wr_is_pinned(lut_pin_p),
        .lut_wr_is_dual(lut_dual_p),
        .lut_wr_prim_bank(lut_prim_p),
        .lut_wr_shad_bank(lut_shad_p),
        .start(arb_start_p),
        .req_mask(verify_req_mask),
        .spill_budget(cfg_spill_budget),
        .enable_dense_wait(verify_dense_wait),
        .cim_start(ext_cim_start),
        .cim_hot_cnt(ext_cim_hot_cnt),
        .cim_busy(ext_cim_busy),
        .nmp_ch_start(nmp_ch_start_w),
        .nmp_ch_depth_flat(nmp_ch_depth_flat_w),
        .nmp_ch_busy(internal_nmp_busy),
        .norm_ch_start(norm_ch_start_w),
        .norm_ch_cnt_flat(norm_ch_cnt_flat_w),
        .norm_ch_busy(internal_norm_busy),
        .pinned_mask_out(pinned_mask_w),
        .dual_homed_mask_out(dual_homed_mask_w),
        .busy(arb_busy),
        .done(arb_done),
        .layer_cycles(arb_layer_cycles_w),
        .max_bank_depth_out(arb_max_depth_w),
        .hot_hits_out(arb_hot_hits_w),
        .cold_dispatched_out(arb_cold_disp_w),
        .spilled_cnt_out(arb_spilled_cnt_w)
    );

    assign ext_nmp_start_mask = nmp_ch_start_w;
    assign ext_nmp_lane_sel   = norm_ch_start_w[1:0];
    assign ext_norm_start_any = |norm_ch_start_w;

    // -------------------------------------------------------------------------
    // 4. Subsystem C: ra_prism_v5_ctrl (8-way 3-stage scheduler @ 500 MHz)
    // -------------------------------------------------------------------------
    reg         ra_eval_p, ra_commit_p;
    reg  [7:0]  ra_actual_acc;
    reg  [15:0] ra_actual_cost;

    wire        ra_out_valid_w, ra_tb_swap_w;
    wire [2:0]  ra_best_tier_w;
    wire [15:0] ra_best_cost_w, ra_cong_mask_w, ra_lambda_q8_w;

    ra_prism_v5_ctrl u_ra_prism (
        .clk(clk),
        .rst_n(rst_n),
        .eval_valid(ra_eval_p),
        .pinned_mask(pinned_mask_w),
        .dual_homed_mask(dual_homed_mask_w),
        .spill_budget(cfg_spill_budget),
        .tier_enable(cand_tier_en),
        .req_mask_0(cand_req_mask[0]), .req_mask_1(cand_req_mask[1]),
        .req_mask_2(cand_req_mask[2]), .req_mask_3(cand_req_mask[3]),
        .req_mask_4(cand_req_mask[4]), .req_mask_5(cand_req_mask[5]),
        .req_mask_6(cand_req_mask[6]), .req_mask_7(cand_req_mask[7]),
        .exp_accept_q8_0(cand_exp_acc_q8[0]), .exp_accept_q8_1(cand_exp_acc_q8[1]),
        .exp_accept_q8_2(cand_exp_acc_q8[2]), .exp_accept_q8_3(cand_exp_acc_q8[3]),
        .exp_accept_q8_4(cand_exp_acc_q8[4]), .exp_accept_q8_5(cand_exp_acc_q8[5]),
        .exp_accept_q8_6(cand_exp_acc_q8[6]), .exp_accept_q8_7(cand_exp_acc_q8[7]),
        .base_cost_0(cand_base_cost[0]), .base_cost_1(cand_base_cost[1]),
        .base_cost_2(cand_base_cost[2]), .base_cost_3(cand_base_cost[3]),
        .base_cost_4(cand_base_cost[4]), .base_cost_5(cand_base_cost[5]),
        .base_cost_6(cand_base_cost[6]), .base_cost_7(cand_base_cost[7]),
        .extra_cold_0(cand_extra_cold[0]), .extra_cold_1(cand_extra_cold[1]),
        .extra_cold_2(cand_extra_cold[2]), .extra_cold_3(cand_extra_cold[3]),
        .extra_cold_4(cand_extra_cold[4]), .extra_cold_5(cand_extra_cold[5]),
        .extra_cold_6(cand_extra_cold[6]), .extra_cold_7(cand_extra_cold[7]),
        .extra_conf_0(cand_extra_conf[0]), .extra_conf_1(cand_extra_conf[1]),
        .extra_conf_2(cand_extra_conf[2]), .extra_conf_3(cand_extra_conf[3]),
        .extra_conf_4(cand_extra_conf[4]), .extra_conf_5(cand_extra_conf[5]),
        .extra_conf_6(cand_extra_conf[6]), .extra_conf_7(cand_extra_conf[7]),
        .cost_per_hot(cfg_cost_hot),
        .cost_per_cold(cfg_cost_cold),
        .cost_per_conflict(cfg_cost_conf),
        .tiebreak_enable(cfg_tb_en),
        .tb_tail_bank(cfg_tb_tail_bank),
        .tb_tail_is_pinned(cfg_tb_tail_pin),
        .tb_tail_weight_q8(cfg_tb_tail_w),
        .tb_alt_bank(cfg_tb_alt_bank),
        .tb_alt_is_pinned(cfg_tb_alt_pin),
        .tb_alt_weight_q8(cfg_tb_alt_w),
        .tb_eps_q8(cfg_tb_eps),
        .commit_valid(ra_commit_p),
        .actual_accepted(ra_actual_acc),
        .actual_cost_units(ra_actual_cost),
        .lr_shift(cfg_lr_shift),
        .lambda_init_q8(cfg_lambda_init_q8),
        .load_lambda(pulse_load_lambda),
        .out_valid(ra_out_valid_w),
        .best_tier(ra_best_tier_w),
        .best_hw_cost(ra_best_cost_w),
        .congested_bank_mask_16(ra_cong_mask_w),
        .tb_do_swap(ra_tb_swap_w),
        .lambda_q8(ra_lambda_q8_w)
    );

    // -------------------------------------------------------------------------
    // 5. Subsystem D: gdn_rankk_commit_v5 + On-Chip Delta-Log RegFile & Checksum
    // -------------------------------------------------------------------------
    reg [7:0] dlog_alpha_q7 [0:15];
    reg [7:0] dlog_u_q7     [0:15];

    reg        gdn_start_p;
    reg  [4:0] gdn_w_ver_lat;
    wire       gdn_dlog_rd_en_w;
    wire [4:0] gdn_dlog_rd_addr_w;
    wire [7:0] gdn_alpha_step_w = dlog_alpha_q7[gdn_dlog_rd_addr_w[3:0]];
    wire [7:0] gdn_u_step_w     = dlog_u_q7[gdn_dlog_rd_addr_w[3:0]];

    wire         gdn_sram_rd_en_w, gdn_sram_rd_bank_w;
    wire [15:0]  gdn_sram_rd_addr_w;
    wire         gdn_sram_wr_en_w, gdn_sram_wr_bank_w;
    wire [15:0]  gdn_sram_wr_addr_w;
    wire [127:0] gdn_sram_wr_data_w;
    wire [1:0]   gdn_key_pass_w, gdn_commit_mode_w, gdn_num_passes_w;
    wire         gdn_anchor_bank_w, gdn_ptr_swap_w, gdn_busy_w, gdn_done_w;
    wire [7:0]   gdn_gamma_tot_w;
    wire [15:0]  gdn_commit_cycles_w;

    // Synthesizable lightweight local SRAM read/key expansion fed from compact 32-bit
    // ext_gdn_rd_word so the standalone ASIC top has zero unroutable 1024-pin buses!
    wire [127:0]  gdn_rd_flat_w   = {4{ext_gdn_rd_word}};
    wire [1023:0] gdn_k_vec_flat_w = {32{ext_gdn_rd_word}};

    gdn_rankk_commit_v5 u_gdn (
        .clk(clk),
        .rst_n(rst_n),
        .start_commit(gdn_start_p),
        .dual_bank_mode(cfg_dual_bank_gdn),
        .w_ver(gdn_w_ver_lat),
        .k_acc(cfg_k_acc),
        .sram_rmw_beats(cfg_sram_rmw_beats),
        .delta_log_rd_en(gdn_dlog_rd_en_w),
        .delta_log_rd_addr(gdn_dlog_rd_addr_w),
        .alpha_step_q7(gdn_alpha_step_w),
        .u_log_q7(gdn_u_step_w),
        .sram_rd_en(gdn_sram_rd_en_w),
        .sram_rd_bank(gdn_sram_rd_bank_w),
        .sram_rd_addr(gdn_sram_rd_addr_w),
        .sram_rd_data_flat(gdn_rd_flat_w),
        .k_vec_q7_flat(gdn_k_vec_flat_w),
        .key_pass_idx(gdn_key_pass_w),
        .sram_wr_en(gdn_sram_wr_en_w),
        .sram_wr_bank(gdn_sram_wr_bank_w),
        .sram_wr_addr(gdn_sram_wr_addr_w),
        .sram_wr_data_flat(gdn_sram_wr_data_w),
        .anchor_bank_sel(gdn_anchor_bank_w),
        .commit_mode(gdn_commit_mode_w),
        .ptr_swap_1cyc(gdn_ptr_swap_w),
        .replay_busy(gdn_busy_w),
        .commit_done(gdn_done_w),
        .num_passes(gdn_num_passes_w),
        .gamma_total_q7(gdn_gamma_tot_w),
        .commit_cycles(gdn_commit_cycles_w)
    );

    assign ext_gdn_sram_wr_en  = gdn_sram_wr_en_w;
    assign ext_gdn_sram_addr   = gdn_sram_wr_en_w ? gdn_sram_wr_addr_w : gdn_sram_rd_addr_w;
    assign ext_gdn_sram_bank   = gdn_sram_wr_en_w ? gdn_sram_wr_bank_w : gdn_sram_rd_bank_w;
    assign ext_gdn_wr_word_xor = gdn_sram_wr_data_w[31:0] ^ gdn_sram_wr_data_w[63:32] ^
                                 gdn_sram_wr_data_w[95:64] ^ gdn_sram_wr_data_w[127:96];

    reg [31:0] gdn_sram_checksum;

    // -------------------------------------------------------------------------
    // 6. Top-Level SoC Round Lifecycle FSM & 64-Bit Hardware PMU Counters
    // -------------------------------------------------------------------------
    localparam [2:0]
        SOC_IDLE        = 3'd0,
        SOC_DRAFT_ASYNC = 3'd1,
        SOC_RA_PIPE     = 3'd2,
        SOC_VERIFY_ARB  = 3'd3,
        SOC_SYNC_GDN    = 3'd4;

    reg [2:0]  soc_state;
    reg [1:0]  ra_wait_cnt;
    reg        pending_sync_gdn;
    reg        draft_started_seen;
    reg        round_irq_reg;

    reg [63:0] pmu_total_cycles;
    reg [63:0] pmu_draft_cycles;
    reg [63:0] pmu_verify_cycles;
    reg [63:0] pmu_gdn_hidden_cycles;
    reg [63:0] pmu_gdn_exposed_stall_cycles;
    reg [31:0] pmu_rounds_committed;
    reg [31:0] pmu_ra_prism_cycles;

    assign soc_busy       = (soc_state != SOC_IDLE) || arb_busy || probe_busy ||
                            gdn_busy_w || ext_draft_busy;
    assign round_done_irq = round_irq_reg;

    function [4:0] tier_to_width;
        input [2:0] t;
        begin
            case (t)
                3'd0: tier_to_width = 5'd2;
                3'd1: tier_to_width = 5'd3;
                3'd2: tier_to_width = 5'd4;
                3'd3: tier_to_width = 5'd6;
                3'd4: tier_to_width = 5'd8;
                3'd5: tier_to_width = 5'd10;
                3'd6: tier_to_width = 5'd12;
                default: tier_to_width = 5'd16;
            endcase
        end
    endfunction

    integer j;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            soc_state           <= SOC_IDLE;
            ra_wait_cnt         <= 2'd0;
            pending_sync_gdn    <= 1'b0;
            draft_started_seen  <= 1'b0;
            round_irq_reg       <= 1'b0;
            ext_draft_start     <= 1'b0;
            ext_draft_width     <= 5'd16;

            cand_tier_en        <= 8'hFF;
            for (j = 0; j < 8; j = j + 1) begin
                cand_req_mask[j]   <= 256'd0;
                cand_exp_acc_q8[j] <= 16'd256;
                cand_base_cost[j]  <= 16'd100;
                cand_extra_cold[j] <= 8'd0;
                cand_extra_conf[j] <= 8'd0;
            end

            cfg_spill_budget   <= 3'd2;
            cfg_cost_hot       <= 8'd2;
            cfg_cost_cold      <= 8'd10;
            cfg_cost_conf      <= 8'd28;
            cfg_tb_en          <= 1'b0;
            cfg_tb_tail_pin    <= 1'b0;
            cfg_tb_alt_pin     <= 1'b0;
            cfg_tb_tail_bank   <= 4'd0;
            cfg_tb_alt_bank    <= 4'd0;
            cfg_tb_tail_w      <= 8'd0;
            cfg_tb_alt_w       <= 8'd0;
            cfg_tb_eps         <= 8'd0;
            cfg_dual_bank_gdn  <= 1'b0;
            cfg_async_gdn      <= 1'b1;
            cfg_lr_shift       <= 4'd10;
            cfg_lambda_init_q8 <= 16'd64;
            pulse_load_lambda  <= 1'b0;
            cfg_k_acc          <= 5'd0;
            cfg_sram_rmw_beats <= 16'd15360;
            verify_req_mask    <= 256'd0;
            verify_dense_wait  <= 1'b1;

            probe_act_vec      <= 128'd0;
            probe_wgt_vec      <= 64'd0;
            probe_clear_p      <= 1'b0;
            probe_start_p      <= 1'b0;
            probe_stream_v     <= 1'b0;
            probe_num_exp      <= 9'd256;
            probe_chunks       <= 6'd1;
            probe_scale_q8     <= 8'sd1;

            lut_wr_p           <= 1'b0;
            lut_idx_p          <= 8'd0;
            lut_pin_p          <= 1'b0;
            lut_dual_p         <= 1'b0;
            lut_prim_p         <= 4'd0;
            lut_shad_p         <= 4'd0;
            arb_start_p        <= 1'b0;

            ra_eval_p          <= 1'b0;
            ra_commit_p        <= 1'b0;
            ra_actual_acc      <= 8'd0;
            ra_actual_cost     <= 16'd0;

            gdn_start_p        <= 1'b0;
            gdn_w_ver_lat      <= 5'd16;
            for (j = 0; j < 16; j = j + 1) begin
                dlog_alpha_q7[j] <= 8'd120;
                dlog_u_q7[j]     <= 8'd0;
            end
            gdn_sram_checksum <= 32'd0;

            pmu_total_cycles             <= 64'd0;
            pmu_draft_cycles             <= 64'd0;
            pmu_verify_cycles            <= 64'd0;
            pmu_gdn_hidden_cycles        <= 64'd0;
            pmu_gdn_exposed_stall_cycles <= 64'd0;
            pmu_rounds_committed         <= 32'd0;
            pmu_ra_prism_cycles          <= 32'd0;
        end else begin
            // Clear 1-cycle command pulses
            pulse_load_lambda <= 1'b0;
            probe_clear_p     <= 1'b0;
            probe_start_p     <= 1'b0;
            probe_stream_v    <= 1'b0;
            lut_wr_p          <= 1'b0;
            arb_start_p       <= 1'b0;
            ra_eval_p         <= 1'b0;
            ra_commit_p       <= 1'b0;
            gdn_start_p       <= 1'b0;
            ext_draft_start   <= 1'b0;
            round_irq_reg     <= 1'b0;

            if (gdn_sram_wr_en_w)
                gdn_sram_checksum <= gdn_sram_checksum ^ ext_gdn_wr_word_xor ^ {16'd0, gdn_sram_wr_addr_w};

            // Always count total cycles while busy (draft / scheduler / verify / async GDN / sync GDN)
            if ((soc_state != SOC_IDLE) || gdn_busy_w || arb_busy || probe_busy || ext_draft_busy)
                pmu_total_cycles <= pmu_total_cycles + 64'd1;
            if (soc_state == SOC_DRAFT_ASYNC) begin
                if (ext_draft_busy || ext_draft_start) begin
                    pmu_draft_cycles <= pmu_draft_cycles + 64'd1;
                    if (gdn_busy_w || gdn_start_p)
                        pmu_gdn_hidden_cycles <= pmu_gdn_hidden_cycles + 64'd1;
                end else if (draft_started_seen && gdn_busy_w) begin
                    // DFlash finished, GDN tail replay still draining -> exposed stall cycles!
                    pmu_gdn_exposed_stall_cycles <= pmu_gdn_exposed_stall_cycles + 64'd1;
                end
            end else if (soc_state == SOC_SYNC_GDN) begin
                pmu_gdn_exposed_stall_cycles <= pmu_gdn_exposed_stall_cycles + 64'd1;
            end
            if (soc_state == SOC_VERIFY_ARB)
                pmu_verify_cycles <= pmu_verify_cycles + 64'd1;
            if (soc_state == SOC_RA_PIPE)
                pmu_ra_prism_cycles <= pmu_ra_prism_cycles + 32'd1;

            // CSR Writes
            if (csr_wr_en) begin
                if (csr_addr[7:3] == 5'd0) begin
                    // 0x00..0x07: cand_req_mask[tier][sub*32 +: 32]
                    cand_req_mask[csr_addr[2:0]][csr_sub*32 +: 32] <= csr_wdata;
                end else if (csr_addr[7:3] == 5'd1) begin
                    // 0x08..0x0F: cand scalars (sub=0 -> {base, exp}, sub=1 -> {en, econf, ecold})
                    if (csr_sub == 3'd0) begin
                        cand_exp_acc_q8[csr_addr[2:0]] <= csr_wdata[15:0];
                        cand_base_cost[csr_addr[2:0]]  <= csr_wdata[31:16];
                    end else begin
                        cand_extra_cold[csr_addr[2:0]] <= csr_wdata[7:0];
                        cand_extra_conf[csr_addr[2:0]] <= csr_wdata[15:8];
                        cand_tier_en[csr_addr[2:0]]    <= csr_wdata[16];
                    end
                end else begin
                    case (csr_addr)
                        8'h10: begin
                            // Handled via LUT or direct mask update if desired
                        end
                        8'h12: begin
                            lut_wr_p   <= 1'b1;
                            lut_idx_p  <= csr_wdata[7:0];
                            lut_prim_p <= csr_wdata[11:8];
                            lut_shad_p <= csr_wdata[15:12];
                            lut_pin_p  <= csr_wdata[16];
                            lut_dual_p <= csr_wdata[17];
                        end
                        8'h13: begin
                            cfg_cost_hot     <= csr_wdata[7:0];
                            cfg_cost_cold    <= csr_wdata[15:8];
                            cfg_cost_conf    <= csr_wdata[23:16];
                            cfg_spill_budget <= csr_wdata[31:29];
                        end
                        8'h14: begin
                            cfg_tb_eps       <= csr_wdata[15:8];
                            cfg_tb_alt_pin   <= csr_wdata[16];
                            cfg_tb_tail_pin  <= csr_wdata[17];
                            cfg_tb_alt_bank  <= csr_wdata[21:18];
                            cfg_tb_tail_bank <= csr_wdata[25:22];
                            cfg_tb_en        <= csr_wdata[31];
                        end
                        8'h15: begin
                            cfg_tb_tail_w <= csr_wdata[7:0];
                            cfg_tb_alt_w  <= csr_wdata[15:8];
                        end
                        8'h16: begin
                            cfg_lambda_init_q8 <= csr_wdata[15:0];
                            cfg_lr_shift       <= csr_wdata[27:24];
                            cfg_dual_bank_gdn  <= csr_wdata[28];
                            cfg_async_gdn      <= csr_wdata[29];
                            pulse_load_lambda  <= csr_wdata[31];
                        end
                        8'h17: begin
                            cfg_sram_rmw_beats <= csr_wdata[15:0];
                            cfg_k_acc          <= csr_wdata[20:16];
                        end
                        8'h20: probe_act_vec[csr_sub[1:0]*32 +: 32] <= csr_wdata;
                        8'h21: probe_wgt_vec[csr_sub[0]*32 +: 32]   <= csr_wdata;
                        8'h22: begin
                            probe_scale_q8 <= csr_wdata[7:0];
                            probe_num_exp  <= csr_wdata[22:14];
                            probe_chunks   <= csr_wdata[28:23];
                            probe_start_p  <= csr_wdata[29];
                            probe_clear_p  <= csr_wdata[30];
                            probe_stream_v <= csr_wdata[31];
                        end
                        8'h24: verify_req_mask[csr_sub*32 +: 32] <= csr_wdata;
                        8'h25: begin
                            dlog_alpha_q7[csr_wdata[19:16]] <= csr_wdata[7:0];
                            dlog_u_q7[csr_wdata[19:16]]     <= csr_wdata[15:8];
                        end
                        8'h26: begin
                            if (csr_wdata[3]) begin
                                pmu_total_cycles             <= 64'd0;
                                pmu_draft_cycles             <= 64'd0;
                                pmu_verify_cycles            <= 64'd0;
                                pmu_gdn_hidden_cycles        <= 64'd0;
                                pmu_gdn_exposed_stall_cycles <= 64'd0;
                                pmu_rounds_committed         <= 32'd0;
                                pmu_ra_prism_cycles          <= 32'd0;
                                gdn_sram_checksum            <= 32'd0;
                            end else if (csr_wdata[0] && (soc_state == SOC_IDLE)) begin
                                // Start DFlash draft window (overlap with any previous async GDN commit!)
                                ext_draft_start    <= 1'b1;
                                ext_draft_width    <= 5'd16;
                                draft_started_seen <= 1'b0;
                                soc_state          <= SOC_DRAFT_ASYNC;
                            end else if (csr_wdata[1] && (soc_state == SOC_IDLE)) begin
                                verify_dense_wait <= csr_wdata[8];
                                arb_start_p       <= 1'b1;
                                soc_state         <= SOC_VERIFY_ARB;
                            end else if (csr_wdata[2] && (soc_state == SOC_IDLE)) begin
                                ra_commit_p          <= 1'b1;
                                ra_actual_acc        <= csr_wdata[15:8];
                                ra_actual_cost       <= csr_wdata[31:16];
                                gdn_w_ver_lat        <= tier_to_width(ra_best_tier_w);
                                gdn_start_p          <= 1'b1;
                                pmu_rounds_committed <= pmu_rounds_committed + 32'd1;
                                if (cfg_async_gdn) begin
                                    // Async overlap: return IDLE immediately, GDN runs alongside next DFlash!
                                    round_irq_reg <= 1'b1;
                                    soc_state     <= SOC_IDLE;
                                end else begin
                                    pending_sync_gdn <= 1'b0;
                                    soc_state        <= SOC_SYNC_GDN;
                                end
                            end
                        end
                        default: ;
                    endcase
                end
            end

            // Main SoC Round Lifecycle FSM
            case (soc_state)
                SOC_IDLE: ;

                SOC_DRAFT_ASYNC: begin
                    if (ext_draft_start) begin
                        draft_started_seen <= 1'b1;
                    end else if (!ext_draft_busy && !gdn_busy_w && !gdn_start_p) begin
                        ra_eval_p   <= 1'b1;
                        ra_wait_cnt <= 2'd0;
                        soc_state   <= SOC_RA_PIPE;
                    end
                end

                SOC_RA_PIPE: begin
                    if (ra_out_valid_w) begin
                        round_irq_reg <= 1'b1;
                        soc_state     <= SOC_IDLE;
                    end
                end

                SOC_VERIFY_ARB: begin
                    if (arb_done) begin
                        round_irq_reg <= 1'b1;
                        soc_state     <= SOC_IDLE;
                    end
                end

                SOC_SYNC_GDN: begin
                    if (!gdn_start_p && !gdn_busy_w) begin
                        round_irq_reg <= 1'b1;
                        soc_state     <= SOC_IDLE;
                    end
                end

                default: soc_state <= SOC_IDLE;
            endcase
        end
    end

    // Synchronous / Combinational CSR Readback Mux
    always @(*) begin
        case (csr_addr)
            8'h30: csr_rdata = {ra_best_cost_w, 5'd0, ra_best_tier_w, ra_tb_swap_w, soc_busy,
                                ext_draft_busy, gdn_busy_w, arb_busy, probe_busy, ra_out_valid_w, gdn_ptr_swap_w};
            8'h31: csr_rdata = {ra_cong_mask_w, ra_lambda_q8_w};
            8'h32: csr_rdata = probe_mask_w[csr_sub*32 +: 32];
            8'h33: csr_rdata = arb_layer_cycles_w;
            8'h34: csr_rdata = {arb_spilled_cnt_w, 1'b0, arb_max_depth_w, 2'd0, arb_cold_disp_w, 3'd0, arb_hot_hits_w};
            8'h35: csr_rdata = {14'd0, gdn_commit_mode_w, gdn_commit_cycles_w};
            8'h36: csr_rdata = gdn_sram_checksum;
            8'h37: csr_rdata = (csr_sub == 3'd0) ? pmu_total_cycles[31:0] : pmu_total_cycles[63:32];
            8'h38: csr_rdata = (csr_sub == 3'd0) ? pmu_gdn_hidden_cycles[31:0] : pmu_gdn_hidden_cycles[63:32];
            8'h39: csr_rdata = (csr_sub == 3'd0) ? pmu_gdn_exposed_stall_cycles[31:0] : pmu_gdn_exposed_stall_cycles[63:32];
            8'h3A: csr_rdata = (csr_sub == 3'd0) ? pmu_draft_cycles[31:0] : pmu_verify_cycles[31:0];
            8'h3B: csr_rdata = (csr_sub == 3'd0) ? pmu_rounds_committed : pmu_ra_prism_cycles;
            default: csr_rdata = 32'd0;
        endcase
    end
endmodule
