// =============================================================================
// Module: nmp_po2_spill_arbiter_v5
// Purpose: Synthesizable 16-Channel 3D H2-NMP + 4-Channel Normal-Ch Hardware
//          Po2 Dual-Homed Queue Comparator, Spillover Arbiter & Scoreboard
//
// Hardware Flow per MoE Layer:
//   ARB_IDLE        -> Latch req_mask[255:0], separate pinned SRAM-CIM experts (`hot_hits`)
//                      from cold experts (`cold_single_vec` and `cold_dual_vec`).
//   ARB_SCAN_SINGLE -> Pop lowest set bit from `cold_single_vec` (1 bit/cycle) into its
//                      graph-colored `primary_bank_lut[id]`, incrementing `bank_q[b]`.
//   ARB_SCAN_DUAL   -> Pop lowest set bit from `cold_dual_vec` (1 bit/cycle), compare
//                      `bank_q[primary]` vs `bank_q[shadow]`, and assign to shallower bank
//                      (Mitzenmacher Po2 hardware comparator).
//   ARB_SPILL       -> Up to 4 cycles (or while `spill_rem > 0`): locate current deepest
//                      congested NMP bank `max_b` (depth > 1, bank_spilled[max_b] < spill_budget);
//                      peel 1 tail expert from `bank_q[max_b]` onto the least-loaded
//                      Normal-Ch lane `norm_q[0..3]`.
//   ARB_DISPATCH    -> Emit `cim_start` (`hot_hits`), 16-bank `nmp_ch_start[15:0]` + depths,
//                      and 4-lane `norm_ch_start[3:0]` + counts to memory/macro responders.
//   ARB_EXEC_WAIT   -> Wait on real external macro/channel busy flags (`cim_busy`,
//                      `nmp_ch_busy[15:0]`, `norm_ch_busy[3:0]`), counting `layer_cycles`.
// Standard: Synthesizable Verilog-2005 (Yosys/Verilator/Icarus/OpenROAD compatible)
// =============================================================================

module nmp_po2_spill_arbiter_v5 (
    input  wire         clk,
    input  wire         rst_n,
    // Placement LUT write interface (loaded at initialization via CSR)
    input  wire         lut_wr_en,
    input  wire [7:0]   lut_wr_idx,
    input  wire         lut_wr_is_pinned,
    input  wire         lut_wr_is_dual,
    input  wire [3:0]   lut_wr_prim_bank,
    input  wire [3:0]   lut_wr_shad_bank,
    // Per-layer dispatch trigger
    input  wire         start,
    input  wire [255:0] req_mask,
    input  wire [2:0]   spill_budget,         // e.g., 0 or 2 (capped at 4 Normal-Ch total/layer)
    input  wire         enable_dense_wait,    // 1: also wait on external target_dense/cim macro busy
    // Physical macro & channel handshake interfaces
    output reg          cim_start,
    output reg  [8:0]   cim_hot_cnt,
    input  wire         cim_busy,
    output reg  [15:0]  nmp_ch_start,
    output reg  [16*5-1:0] nmp_ch_depth_flat,
    input  wire [15:0]  nmp_ch_busy,
    output reg  [3:0]   norm_ch_start,
    output reg  [4*3-1:0] norm_ch_cnt_flat,
    input  wire [3:0]   norm_ch_busy,
    // Status & hardware telemetry
    output wire [255:0] pinned_mask_out,
    output wire [255:0] dual_homed_mask_out,
    output reg          busy,
    output reg          done,
    output reg  [31:0]  layer_cycles,
    output reg  [4:0]   max_bank_depth_out,
    output reg  [8:0]   hot_hits_out,
    output reg  [8:0]   cold_dispatched_out,
    output reg  [2:0]   spilled_cnt_out
);
    localparam [2:0]
        ARB_IDLE        = 3'd0,
        ARB_SCAN_SINGLE = 3'd1,
        ARB_SCAN_DUAL   = 3'd2,
        ARB_SPILL       = 3'd3,
        ARB_DISPATCH    = 3'd4,
        ARB_EXEC_WAIT   = 3'd5;

    reg [2:0]   state;
    reg [255:0] pinned_mask_reg;
    reg [255:0] dual_homed_mask_reg;
    reg [3:0]   prim_bank_lut [0:255];
    reg [3:0]   shad_bank_lut [0:255];

    assign pinned_mask_out     = pinned_mask_reg;
    assign dual_homed_mask_out = dual_homed_mask_reg;

    reg [255:0] scan_vec;
    reg [255:0] dual_pending_vec;
    reg [2:0]   spill_cfg;
    reg [2:0]   norm_next_lane;
    reg [2:0]   spills_total;
    reg         dense_wait_lat;
    reg         exec_armed;

    reg [4:0] bank_q       [0:15];
    reg [2:0] bank_spilled [0:15];
    reg [2:0] norm_q       [0:3];

    // Combinational lowest-set-bit encoder over 256-bit mask (16x16 hierarchical priority)
    wire [15:0] grp_nonempty;
    wire [3:0]  grp_lsb [0:15];
    genvar g, b;
    generate
        for (g = 0; g < 16; g = g + 1) begin : gen_scan_grp
            wire [15:0] slice = scan_vec[g*16 +: 16];
            assign grp_nonempty[g] = |slice;
            assign grp_lsb[g] =
                slice[0]  ? 4'd0  : slice[1]  ? 4'd1  : slice[2]  ? 4'd2  : slice[3]  ? 4'd3  :
                slice[4]  ? 4'd4  : slice[5]  ? 4'd5  : slice[6]  ? 4'd6  : slice[7]  ? 4'd7  :
                slice[8]  ? 4'd8  : slice[9]  ? 4'd9  : slice[10] ? 4'd10 : slice[11] ? 4'd11 :
                slice[12] ? 4'd12 : slice[13] ? 4'd13 : slice[14] ? 4'd14 : 4'd15;
        end
    endgenerate

    wire [3:0] win_grp =
        grp_nonempty[0]  ? 4'd0  : grp_nonempty[1]  ? 4'd1  : grp_nonempty[2]  ? 4'd2  : grp_nonempty[3]  ? 4'd3  :
        grp_nonempty[4]  ? 4'd4  : grp_nonempty[5]  ? 4'd5  : grp_nonempty[6]  ? 4'd6  : grp_nonempty[7]  ? 4'd7  :
        grp_nonempty[8]  ? 4'd8  : grp_nonempty[9]  ? 4'd9  : grp_nonempty[10] ? 4'd10 : grp_nonempty[11] ? 4'd11 :
        grp_nonempty[12] ? 4'd12 : grp_nonempty[13] ? 4'd13 : grp_nonempty[14] ? 4'd14 : 4'd15;

    wire       scan_nonempty = |grp_nonempty;
    wire [7:0] scan_lsb_id   = {win_grp, grp_lsb[win_grp]};
    wire [255:0] scan_cleared = scan_vec & (scan_vec - 256'd1);

    // Popcount hot hits during launch using reusable popcount256_v5
    wire [8:0] req_hot_pop;
    popcount256_v5 u_req_hot_pop (
        .bits_in(req_mask & pinned_mask_reg),
        .total_cnt(req_hot_pop)
    );

    wire [8:0] req_cold_pop;
    popcount256_v5 u_req_cold_pop (
        .bits_in(req_mask & (~pinned_mask_reg)),
        .total_cnt(req_cold_pop)
    );

    // Combinational argmax over eligible banks for spillover (depth > 1 && bank_spilled < spill_cfg)
    reg [4:0] cur_max_depth;
    reg [4:0] elig_max_depth;
    reg [3:0] elig_max_bank;
    reg       elig_found;
    integer bi;
    always @(*) begin
        cur_max_depth  = 5'd0;
        elig_max_depth = 5'd0;
        elig_max_bank  = 4'd0;
        elig_found     = 1'b0;
        for (bi = 0; bi < 16; bi = bi + 1) begin
            if (bank_q[bi] > cur_max_depth)
                cur_max_depth = bank_q[bi];
            if ((bank_q[bi] > 5'd1) && (bank_spilled[bi] < spill_cfg)) begin
                if (!elig_found || (bank_q[bi] > elig_max_depth)) begin
                    elig_found     = 1'b1;
                    elig_max_depth = bank_q[bi];
                    elig_max_bank  = bi[3:0];
                end
            end
        end
    end

    wire [3:0] cur_prim_b = prim_bank_lut[scan_lsb_id];
    wire [3:0] cur_shad_b = shad_bank_lut[scan_lsb_id];
    wire [3:0] po2_pick_b = (bank_q[cur_prim_b] <= bank_q[cur_shad_b]) ? cur_prim_b : cur_shad_b;

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state               <= ARB_IDLE;
            pinned_mask_reg     <= 256'd0;
            dual_homed_mask_reg <= 256'd0;
            for (i = 0; i < 256; i = i + 1) begin
                prim_bank_lut[i] <= i[3:0];
                shad_bank_lut[i] <= (i[3:0] + 4'd5);
            end
            for (i = 0; i < 16; i = i + 1) begin
                bank_q[i]       <= 5'd0;
                bank_spilled[i] <= 3'd0;
            end
            for (i = 0; i < 4; i = i + 1)
                norm_q[i] <= 3'd0;
            scan_vec            <= 256'd0;
            dual_pending_vec    <= 256'd0;
            spill_cfg           <= 3'd0;
            norm_next_lane      <= 3'd0;
            spills_total        <= 3'd0;
            dense_wait_lat      <= 1'b0;
            exec_armed          <= 1'b0;
            cim_start           <= 1'b0;
            cim_hot_cnt         <= 9'd0;
            nmp_ch_start        <= 16'd0;
            nmp_ch_depth_flat   <= 80'd0;
            norm_ch_start       <= 4'd0;
            norm_ch_cnt_flat    <= 12'd0;
            busy                <= 1'b0;
            done                <= 1'b0;
            layer_cycles        <= 32'd0;
            max_bank_depth_out  <= 5'd0;
            hot_hits_out        <= 9'd0;
            cold_dispatched_out <= 9'd0;
            spilled_cnt_out     <= 3'd0;
        end else begin
            done          <= 1'b0;
            cim_start     <= 1'b0;
            nmp_ch_start  <= 16'd0;
            norm_ch_start <= 4'd0;

            if (lut_wr_en) begin
                pinned_mask_reg[lut_wr_idx]     <= lut_wr_is_pinned;
                dual_homed_mask_reg[lut_wr_idx] <= lut_wr_is_dual;
                prim_bank_lut[lut_wr_idx]       <= lut_wr_prim_bank;
                shad_bank_lut[lut_wr_idx]       <= lut_wr_shad_bank;
            end

            case (state)
                ARB_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        for (i = 0; i < 16; i = i + 1) begin
                            bank_q[i]       <= 5'd0;
                            bank_spilled[i] <= 3'd0;
                        end
                        for (i = 0; i < 4; i = i + 1)
                            norm_q[i] <= 3'd0;
                        hot_hits_out        <= req_hot_pop;
                        cold_dispatched_out <= req_cold_pop;
                        scan_vec            <= (req_mask & (~pinned_mask_reg)) & (~dual_homed_mask_reg);
                        dual_pending_vec    <= (req_mask & (~pinned_mask_reg)) & dual_homed_mask_reg;
                        spill_cfg           <= spill_budget;
                        norm_next_lane      <= 3'd0;
                        spills_total        <= 3'd0;
                        dense_wait_lat      <= enable_dense_wait;
                        layer_cycles        <= 32'd1;
                        busy                <= 1'b1;
                        state               <= ARB_SCAN_SINGLE;
                    end
                end

                ARB_SCAN_SINGLE: begin
                    layer_cycles <= layer_cycles + 32'd1;
                    if (scan_nonempty) begin
                        bank_q[cur_prim_b] <= bank_q[cur_prim_b] + 5'd1;
                        scan_vec           <= scan_cleared;
                    end else begin
                        scan_vec <= dual_pending_vec;
                        state    <= ARB_SCAN_DUAL;
                    end
                end

                ARB_SCAN_DUAL: begin
                    layer_cycles <= layer_cycles + 32'd1;
                    if (scan_nonempty) begin
                        bank_q[po2_pick_b] <= bank_q[po2_pick_b] + 5'd1;
                        scan_vec           <= scan_cleared;
                    end else begin
                        state <= ARB_SPILL;
                    end
                end

                ARB_SPILL: begin
                    layer_cycles <= layer_cycles + 32'd1;
                    if ((spill_cfg != 3'd0) && (spills_total < 3'd4) && elig_found) begin
                        bank_q[elig_max_bank]       <= bank_q[elig_max_bank] - 5'd1;
                        bank_spilled[elig_max_bank] <= bank_spilled[elig_max_bank] + 3'd1;
                        norm_q[norm_next_lane[1:0]] <= norm_q[norm_next_lane[1:0]] + 3'd1;
                        norm_next_lane              <= (norm_next_lane == 3'd3) ? 3'd0 : (norm_next_lane + 3'd1);
                        spills_total                <= spills_total + 3'd1;
                    end else begin
                        max_bank_depth_out <= cur_max_depth;
                        spilled_cnt_out    <= spills_total;
                        state              <= ARB_DISPATCH;
                    end
                end

                ARB_DISPATCH: begin
                    layer_cycles <= layer_cycles + 32'd1;
                    cim_start    <= dense_wait_lat || (hot_hits_out != 9'd0);
                    cim_hot_cnt  <= hot_hits_out;
                    for (i = 0; i < 16; i = i + 1) begin
                        nmp_ch_depth_flat[i*5 +: 5] <= bank_q[i];
                        nmp_ch_start[i]             <= (bank_q[i] != 5'd0);
                    end
                    for (i = 0; i < 4; i = i + 1) begin
                        norm_ch_cnt_flat[i*3 +: 3] <= norm_q[i];
                        norm_ch_start[i]           <= (norm_q[i] != 3'd0);
                    end
                    exec_armed <= 1'b0;
                    state      <= ARB_EXEC_WAIT;
                end

                ARB_EXEC_WAIT: begin
                    // Wait 1 edge for external macro/channel responders to latch start -> busy
                    if (!exec_armed) begin
                        exec_armed   <= 1'b1;
                        layer_cycles <= layer_cycles + 32'd1;
                    end else if (!cim_busy && (nmp_ch_busy == 16'd0) && (norm_ch_busy == 4'd0)) begin
                        busy  <= 1'b0;
                        done  <= 1'b1;
                        state <= ARB_IDLE;
                    end else begin
                        layer_cycles <= layer_cycles + 32'd1;
                    end
                end

                default: state <= ARB_IDLE;
            endcase
        end
    end
endmodule
