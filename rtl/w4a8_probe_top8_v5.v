// =============================================================================
// Module: w4a8_probe_top8_v5
// Purpose: Synthesizable 16-lane INT8 x INT4 Streaming Matrix-Vector Engine +
//          8-Slot Hardware Top-8 Priority Insertion Sorter for ResiSpec-CIM v5.0
//
// Physical Contract (per representative probe layer):
//   - Input activation: INT8 per-token quantized draft pre-lm_head hidden state
//   - Probe weights:    Group-wise INT4 (2's complement [-8, 7]) + INT8 group scales
//   - Streams 16 parallel MAC lanes/cycle -> accumulates each expert's dot product,
//     maintains top-8 highest-scoring expert IDs, and asserts `probe_expert_mask[255:0]`.
// Standard: Synthesizable Verilog-2005
// =============================================================================

module probe_mac16_w4a8_v5 (
    input  wire [16*8-1:0] act_q8_vec16,
    input  wire [16*4-1:0] wgt_q4_vec16,
    output wire signed [16:0] dot16_s17
);
    wire signed [11:0] prod [0:15];
    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : gen_mac16
            wire signed [7:0] a_i = $signed(act_q8_vec16[i*8 +: 8]);
            wire signed [3:0] w_i = $signed(wgt_q4_vec16[i*4 +: 4]);
            assign prod[i] = a_i * w_i;
        end
    endgenerate

    wire signed [12:0] s1_0 = prod[0]  + prod[1];
    wire signed [12:0] s1_1 = prod[2]  + prod[3];
    wire signed [12:0] s1_2 = prod[4]  + prod[5];
    wire signed [12:0] s1_3 = prod[6]  + prod[7];
    wire signed [12:0] s1_4 = prod[8]  + prod[9];
    wire signed [12:0] s1_5 = prod[10] + prod[11];
    wire signed [12:0] s1_6 = prod[12] + prod[13];
    wire signed [12:0] s1_7 = prod[14] + prod[15];

    wire signed [13:0] s2_0 = s1_0 + s1_1;
    wire signed [13:0] s2_1 = s1_2 + s1_3;
    wire signed [13:0] s2_2 = s1_4 + s1_5;
    wire signed [13:0] s2_3 = s1_6 + s1_7;

    wire signed [14:0] s3_0 = s2_0 + s2_1;
    wire signed [14:0] s3_1 = s2_2 + s2_3;

    assign dot16_s17 = {{2{s3_0[14]}}, s3_0} + {{2{s3_1[14]}}, s3_1};
endmodule

module w4a8_probe_top8_v5 (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              clear_mask,
    input  wire              start,
    input  wire [8:0]        num_experts,         // e.g. 256 or 128
    input  wire [5:0]        chunks_per_expert,   // >= 1 (16 lanes/chunk)
    input  wire              stream_valid,
    input  wire [16*8-1:0]   act_q8_vec16,
    input  wire [16*4-1:0]   wgt_q4_vec16,
    input  wire signed [7:0] group_scale_q8,
    output reg               busy,
    output reg               done,
    output reg  [255:0]      probe_expert_mask,   // Accumulated union OR explicit reset via clear_mask
    output reg  [8*8-1:0]    top8_ids_flat,
    output reg  [15:0]       probe_cycles
);
    localparam [1:0] ST_IDLE = 2'd0;
    localparam [1:0] ST_RUN  = 2'd1;
    localparam [1:0] ST_DONE = 2'd2;

    reg [1:0]        state;
    reg [8:0]        exp_cnt;
    reg [8:0]        exp_idx;
    reg [5:0]        chunks_cfg;
    reg [5:0]        chunk_idx;
    reg signed [31:0] acc_score;

    // 8-entry descending hardware priority queue: top_val[0] >= ... >= top_val[7]
    reg signed [31:0] top_val [0:7];
    reg        [7:0]  top_id  [0:7];

    wire signed [16:0] dot16;
    probe_mac16_w4a8_v5 u_mac16 (
        .act_q8_vec16(act_q8_vec16),
        .wgt_q4_vec16(wgt_q4_vec16),
        .dot16_s17(dot16)
    );

    wire signed [24:0] scaled_dot = dot16 * group_scale_q8;
    wire signed [31:0] next_acc   = acc_score + {{7{scaled_dot[24]}}, scaled_dot};

    wire last_chunk = (chunk_idx + 6'd1 >= chunks_cfg);
    wire last_exp   = (exp_idx + 9'd1 >= exp_cnt);

    // Next sorted 8-entry priority queue computed combinationally when an expert completes
    wire [7:0] cmp_gt;
    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : gen_cmp
            assign cmp_gt[j] = (next_acc > top_val[j]);
        end
    endgenerate

    reg signed [31:0] nxt_top_val [0:7];
    reg        [7:0]  nxt_top_id  [0:7];
    integer k;
    always @(*) begin
        for (k = 0; k < 8; k = k + 1) begin
            nxt_top_val[k] = top_val[k];
            nxt_top_id[k]  = top_id[k];
        end
        if (cmp_gt[0]) begin
            nxt_top_val[0] = next_acc; nxt_top_id[0] = exp_idx[7:0];
            for (k = 1; k < 8; k = k + 1) begin
                nxt_top_val[k] = top_val[k - 1];
                nxt_top_id[k]  = top_id[k - 1];
            end
        end else if (cmp_gt[1]) begin
            nxt_top_val[1] = next_acc; nxt_top_id[1] = exp_idx[7:0];
            for (k = 2; k < 8; k = k + 1) begin
                nxt_top_val[k] = top_val[k - 1];
                nxt_top_id[k]  = top_id[k - 1];
            end
        end else if (cmp_gt[2]) begin
            nxt_top_val[2] = next_acc; nxt_top_id[2] = exp_idx[7:0];
            for (k = 3; k < 8; k = k + 1) begin
                nxt_top_val[k] = top_val[k - 1];
                nxt_top_id[k]  = top_id[k - 1];
            end
        end else if (cmp_gt[3]) begin
            nxt_top_val[3] = next_acc; nxt_top_id[3] = exp_idx[7:0];
            for (k = 4; k < 8; k = k + 1) begin
                nxt_top_val[k] = top_val[k - 1];
                nxt_top_id[k]  = top_id[k - 1];
            end
        end else if (cmp_gt[4]) begin
            nxt_top_val[4] = next_acc; nxt_top_id[4] = exp_idx[7:0];
            for (k = 5; k < 8; k = k + 1) begin
                nxt_top_val[k] = top_val[k - 1];
                nxt_top_id[k]  = top_id[k - 1];
            end
        end else if (cmp_gt[5]) begin
            nxt_top_val[5] = next_acc; nxt_top_id[5] = exp_idx[7:0];
            for (k = 6; k < 8; k = k + 1) begin
                nxt_top_val[k] = top_val[k - 1];
                nxt_top_id[k]  = top_id[k - 1];
            end
        end else if (cmp_gt[6]) begin
            nxt_top_val[6] = next_acc; nxt_top_id[6] = exp_idx[7:0];
            nxt_top_val[7] = top_val[6];
            nxt_top_id[7]  = top_id[6];
        end else if (cmp_gt[7]) begin
            nxt_top_val[7] = next_acc; nxt_top_id[7] = exp_idx[7:0];
        end
    end

    integer m;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= ST_IDLE;
            exp_cnt           <= 9'd0;
            exp_idx           <= 9'd0;
            chunks_cfg        <= 6'd1;
            chunk_idx         <= 6'd0;
            acc_score         <= 32'sd0;
            busy              <= 1'b0;
            done              <= 1'b0;
            probe_expert_mask <= 256'd0;
            top8_ids_flat     <= 64'd0;
            probe_cycles      <= 16'd0;
            for (m = 0; m < 8; m = m + 1) begin
                top_val[m] <= -32'sd2147483647;
                top_id[m]  <= 8'd0;
            end
        end else begin
            done <= 1'b0;
            if (clear_mask)
                probe_expert_mask <= 256'd0;

            case (state)
                ST_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        exp_cnt      <= (num_experts == 9'd0) ? 9'd1 : num_experts;
                        chunks_cfg   <= (chunks_per_expert == 6'd0) ? 6'd1 : chunks_per_expert;
                        exp_idx      <= 9'd0;
                        chunk_idx    <= 6'd0;
                        acc_score    <= 32'sd0;
                        probe_cycles <= 16'd1;
                        busy         <= 1'b1;
                        for (m = 0; m < 8; m = m + 1) begin
                            top_val[m] <= -32'sd2147483647;
                            top_id[m]  <= 8'd0;
                        end
                        state <= ST_RUN;
                    end
                end

                ST_RUN: begin
                    probe_cycles <= probe_cycles + 16'd1;
                    if (stream_valid) begin
                        if (!last_chunk) begin
                            acc_score <= next_acc;
                            chunk_idx <= chunk_idx + 6'd1;
                        end else begin
                            for (m = 0; m < 8; m = m + 1) begin
                                top_val[m] <= nxt_top_val[m];
                                top_id[m]  <= nxt_top_id[m];
                            end
                            acc_score <= 32'sd0;
                            chunk_idx <= 6'd0;
                            if (last_exp) begin
                                state <= ST_DONE;
                            end else begin
                                exp_idx <= exp_idx + 9'd1;
                            end
                        end
                    end
                end

                ST_DONE: begin
                    probe_cycles <= probe_cycles + 16'd1;
                    top8_ids_flat <= {
                        top_id[7], top_id[6], top_id[5], top_id[4],
                        top_id[3], top_id[2], top_id[1], top_id[0]
                    };
                    for (m = 0; m < 8; m = m + 1) begin
                        if (m < exp_cnt)
                            probe_expert_mask[top_id[m]] <= 1'b1;
                    end
                    busy  <= 1'b0;
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
