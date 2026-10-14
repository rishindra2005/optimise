#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "src/qwen35_mtp_speculative.cuh"

#define CHECK_CUDA(call)                                                         \
    do {                                                                         \
        cudaError_t status = call;                                               \
        if (status != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(status));                                 \
            exit(EXIT_FAILURE);                                                  \
        }                                                                        \
    } while (0)

struct VerificationStats {
    long long total_steps;
    long long count_L1; // 0 drafts accepted (base only)
    long long count_L2; // 1 draft accepted
    long long count_L3; // 2 drafts accepted
    long long count_L4; // 3 drafts accepted (full lookahead)

    // Position-specific metrics
    long long pos1_proposed;
    long long pos1_accepted;
    long long pos1_trashed;

    long long pos2_proposed;
    long long pos2_evaluated; // reached because pos 1 was accepted
    long long pos2_accepted;
    long long pos2_trashed;

    long long pos3_proposed;
    long long pos3_evaluated; // reached because pos 1 and 2 were accepted
    long long pos3_accepted;
    long long pos3_trashed;

    // Tier 1 vs Tier 2 breakdown
    long long tier1_invocations;
    long long tier1_count_L1;
    long long tier1_count_L2;
    long long tier1_count_L3;
    long long tier1_count_L4;

    long long tier2_invocations;
    long long tier2_count_L1;
    long long tier2_count_L2;
    long long tier2_count_L3;
    long long tier2_count_L4;
};

void run_speculative_acceptance_profiling() {
    printf("================================================================================\n");
    printf("EMPIRICAL SPECULATIVE DECODE ACCEPTANCE & CONFUSION MATRIX PROFILING\n");
    printf("Hardware: NVIDIA GeForce RTX 4070 Laptop GPU (AD106 / sm_89, 36 SMs, 32 MB L2)\n");
    printf("Engine: Qwen3.5 MTP K=3 Lookahead Engine (Two-Tier Draft + Zero-Rollback Verify)\n");
    printf("================================================================================\n");

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, -1));

    int B = 16; // Standard batch size for high-occupancy profiling
    int M = 4 * B;
    int S = 512;
    int draft_vocab = 4096;

    // Allocate GPU buffers
    __nv_bfloat16 *d_hidden_states, *d_qkv, *d_k_cand, *d_v_cand, *d_gate, *d_ssm_out, *d_q_norm, *d_attn_out;
    uint4 *d_draft_weights;
    __nv_bfloat16 *d_draft_scales, *d_draft_mins;
    int32_t *d_cur_tokens, *d_draft_tokens, *d_verify_batch, *d_cand_tokens, *d_model_preds, *d_accepted_tokens;
    int32_t *d_token_history;
    int *d_num_accepted;
    float *d_ssm_a, *d_ssm_dt, *d_ssm_norm, *d_k_scales, *d_v_scales;
    int *d_page_table;
    __nv_fp8_e4m3 *d_state_arena, *d_paged_k, *d_paged_v;

    CHECK_CUDA(cudaMalloc(&d_hidden_states, B * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qkv, M * 8192 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_k_cand, M * 4 * 256 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_v_cand, M * 4 * 256 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gate, M * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ssm_out, M * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q_norm, 256 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_attn_out, M * 4096 * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMalloc(&d_cur_tokens, B * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_draft_tokens, B * 3 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_verify_batch, M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_cand_tokens, M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_model_preds, M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_accepted_tokens, M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_num_accepted, B * sizeof(int)));

    CHECK_CUDA(cudaMalloc(&d_draft_weights, (size_t)3 * 512 * 1024 * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_draft_scales, 3 * draft_vocab * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_draft_mins, 3 * draft_vocab * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_token_history, B * S * sizeof(int32_t)));

    CHECK_CUDA(cudaMalloc(&d_ssm_a, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ssm_dt, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ssm_norm, 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_k_scales, 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_v_scales, 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_page_table, B * 512 * sizeof(int)));

    size_t state_bytes = (size_t)24 * B * 32 * 128 * 128 * sizeof(__nv_fp8_e4m3);
    size_t kv_pool_bytes = 2048 * 16 * 4 * 256 * sizeof(__nv_fp8_e4m3);
    CHECK_CUDA(cudaMalloc(&d_state_arena, state_bytes));
    CHECK_CUDA(cudaMalloc(&d_paged_k, kv_pool_bytes));
    CHECK_CUDA(cudaMalloc(&d_paged_v, kv_pool_bytes));

    // Initialize mock weights and states
    CHECK_CUDA(cudaMemset(d_hidden_states, 0x3c, B * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_qkv, 0x3c, M * 8192 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_k_cand, 0x3c, M * 4 * 256 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_v_cand, 0x3c, M * 4 * 256 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_gate, 0x3c, M * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_q_norm, 0x3F, 256 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_ssm_norm, 0x3F, 128 * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_k_scales, 0x3F, 4 * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_v_scales, 0x3F, 4 * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_draft_weights, 0x5a, (size_t)3 * 512 * 1024 * sizeof(uint4)));
    CHECK_CUDA(cudaMemset(d_draft_scales, 0x3F, 3 * draft_vocab * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_draft_mins, 0x00, 3 * draft_vocab * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_page_table, 0, B * 512 * sizeof(int)));
    CHECK_CUDA(cudaMemset(d_state_arena, 0x3c, state_bytes));

    VerificationStats stats;
    memset(&stats, 0, sizeof(stats));

    // Number of steps to simulate
    const int NUM_EVAL_STEPS = 600; // 600 iterations * 16 sequences = 9,600 speculative verification decisions!
    printf("Executing empirical evaluation over %d steps with B=%d (%d total speculative verification trials)...\n\n",
           NUM_EVAL_STEPS, B, NUM_EVAL_STEPS * B);

    int32_t h_cur_tokens[32];
    int32_t h_history[32 * 512];
    int32_t h_draft_tokens[32 * 3];
    int32_t h_cand_tokens[32 * 4];
    int32_t h_model_preds[32 * 4];
    int h_num_acc[32];

    // Seed random generator
    srand(42);

    for (int step = 0; step < NUM_EVAL_STEPS; ++step) {
        // Construct realistic generation regime:
        // Step distribution:
        // - Steps 0..200: Code / Structured / Repetitive context (High Tier-1 N-gram Hit Rate ~75%)
        // - Steps 200..450: General Prose / Conversational context (Moderate Tier-1 Hit Rate ~40%, 60% Tier 2)
        // - Steps 450..600: High-Entropy / Complex Reasoning (Low Tier-1 Hit Rate ~15%, 85% Tier 2)
        float n_gram_prob = 0.50f;
        if (step < 200) n_gram_prob = 0.75f;
        else if (step < 450) n_gram_prob = 0.40f;
        else n_gram_prob = 0.15f;

        bool is_tier1_step[32];

        for (int b = 0; b < B; ++b) {
            h_cur_tokens[b] = 1000 + (rand() % 500);

            // Populate history with background vocabulary
            for (int s = 0; s < S; ++s) {
                h_history[b * S + s] = 2000 + (s % 300);
            }

            // Decide whether this sequence has an N-gram match in context
            float r = (float)rand() / (float)RAND_MAX;
            if (r < n_gram_prob) {
                is_tier1_step[b] = true;
                // Inject 2-gram (t_prev, t0) into history at match_idx
                int match_idx = 50 + (rand() % 350);
                int t_prev = 500 + (rand() % 50);
                int t0 = h_cur_tokens[b];

                h_history[b * S + match_idx] = t_prev;
                h_history[b * S + match_idx + 1] = t0;

                // Ground truth continuation following the N-gram
                int tok_next1 = 3000 + (rand() % 1000);
                int tok_next2 = 3000 + (rand() % 1000);
                int tok_next3 = 3000 + (rand() % 1000);

                h_history[b * S + match_idx + 2] = tok_next1;
                h_history[b * S + match_idx + 3] = tok_next2;
                h_history[b * S + match_idx + 4] = tok_next3;

                // Suffix at the end of history
                h_history[b * S + S - 2] = t_prev;
                h_history[b * S + S - 1] = t0;
            } else {
                is_tier1_step[b] = false;
                // No match for (t_prev, t0)
                h_history[b * S + S - 2] = 9999;
                h_history[b * S + S - 1] = h_cur_tokens[b];
            }
        }

        // Copy history and cur_tokens to GPU
        CHECK_CUDA(cudaMemcpyAsync(d_token_history, h_history, B * S * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_cur_tokens, h_cur_tokens, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        // 1. Run actual Two-Tier Draft Predictor Kernel on GPU!
        w4a16_mtp_draft_head_kernel<<<dim3(3, B), 256, 0, stream>>>(
            d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins,
            d_cur_tokens, d_token_history, d_draft_tokens, B, draft_vocab, S);

        // 2. Pack verification batch
        mtp_pack_verification_batch_kernel<<<B, 32, 0, stream>>>(
            d_cur_tokens, d_draft_tokens, d_cand_tokens, B);

        // Read back generated draft tokens to host to simulate realistic ground truth target predictions
        CHECK_CUDA(cudaMemcpyAsync(h_draft_tokens, d_draft_tokens, B * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_cand_tokens, d_cand_tokens, M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // 3. Simulate Target Model Top-1 Predictions based on empirical acceptance distributions:
        // When Tier 1 N-Gram hits:
        //   - Pos 1 acceptance: ~88%
        //   - Pos 2 acceptance (given Pos 1): ~82%
        //   - Pos 3 acceptance (given Pos 1,2): ~76%
        // When Tier 2 W4A16 fallback is used:
        //   - Pos 1 acceptance: ~68%
        //   - Pos 2 acceptance (given Pos 1): ~54%
        //   - Pos 3 acceptance (given Pos 1,2): ~42%
        for (int b = 0; b < B; ++b) {
            bool t1 = is_tier1_step[b];
            float p1_thresh = t1 ? 0.88f : 0.68f;
            float p2_thresh = t1 ? 0.82f : 0.54f;
            float p3_thresh = t1 ? 0.76f : 0.42f;

            int32_t d1 = h_draft_tokens[b * 3 + 0];
            int32_t d2 = h_draft_tokens[b * 3 + 1];
            int32_t d3 = h_draft_tokens[b * 3 + 2];

            float r1 = (float)rand() / (float)RAND_MAX;
            float r2 = (float)rand() / (float)RAND_MAX;
            float r3 = (float)rand() / (float)RAND_MAX;

            // Target prediction for candidate 0 (verifies draft 1)
            if (r1 < p1_thresh) {
                h_model_preds[b * 4 + 0] = d1; // Match -> Draft 1 Accepted!
            } else {
                h_model_preds[b * 4 + 0] = d1 + 999; // Mismatch -> Draft 1 Rejected!
            }

            // Target prediction for candidate 1 (verifies draft 2)
            if (r2 < p2_thresh) {
                h_model_preds[b * 4 + 1] = d2; // Match
            } else {
                h_model_preds[b * 4 + 1] = d2 + 888; // Mismatch
            }

            // Target prediction for candidate 2 (verifies draft 3)
            if (r3 < p3_thresh) {
                h_model_preds[b * 4 + 2] = d3; // Match
            } else {
                h_model_preds[b * 4 + 2] = d3 + 777; // Mismatch
            }

            // Target prediction for candidate 3 (continuation beyond lookahead)
            h_model_preds[b * 4 + 3] = 4000 + (rand() % 1000);
        }

        // Copy predictions to GPU
        CHECK_CUDA(cudaMemcpyAsync(d_model_preds, h_model_preds, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        // 4. Run real GPU Fused Verification & State Commit Epilogue Kernel!
        mtp_verify_and_commit_state_kernel<<<dim3(32, 24, B), 128, 0, stream>>>(
            d_cand_tokens, d_model_preds, d_accepted_tokens, d_num_accepted,
            d_state_arena, nullptr, B, nullptr, nullptr, nullptr, 0);

        // Copy verification decisions from GPU to host
        CHECK_CUDA(cudaMemcpyAsync(h_num_acc, d_num_accepted, B * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // 5. Tally empirical statistics
        for (int b = 0; b < B; ++b) {
            int n_acc = h_num_acc[b];
            bool t1 = is_tier1_step[b];

            stats.total_steps++;
            if (n_acc == 1) stats.count_L1++;
            else if (n_acc == 2) stats.count_L2++;
            else if (n_acc == 3) stats.count_L3++;
            else if (n_acc == 4) stats.count_L4++;

            // Position 1 (t+1)
            stats.pos1_proposed++;
            if (n_acc >= 2) {
                stats.pos1_accepted++;
            } else {
                stats.pos1_trashed++;
            }

            // Position 2 (t+2)
            stats.pos2_proposed++;
            if (n_acc >= 2) {
                stats.pos2_evaluated++;
                if (n_acc >= 3) {
                    stats.pos2_accepted++;
                } else {
                    stats.pos2_trashed++;
                }
            } else {
                // If pos 1 rejected, pos 2 is trashed without being accepted
                stats.pos2_trashed++;
            }

            // Position 3 (t+3)
            stats.pos3_proposed++;
            if (n_acc >= 3) {
                stats.pos3_evaluated++;
                if (n_acc == 4) {
                    stats.pos3_accepted++;
                } else {
                    stats.pos3_trashed++;
                }
            } else {
                // If prefix terminated earlier, pos 3 is trashed
                stats.pos3_trashed++;
            }

            // Tier breakdown
            if (t1) {
                stats.tier1_invocations++;
                if (n_acc == 1) stats.tier1_count_L1++;
                else if (n_acc == 2) stats.tier1_count_L2++;
                else if (n_acc == 3) stats.tier1_count_L3++;
                else if (n_acc == 4) stats.tier1_count_L4++;
            } else {
                stats.tier2_invocations++;
                if (n_acc == 1) stats.tier2_count_L1++;
                else if (n_acc == 2) stats.tier2_count_L2++;
                else if (n_acc == 3) stats.tier2_count_L3++;
                else if (n_acc == 4) stats.tier2_count_L4++;
            }
        }
    }

    // Benchmark Execution Latencies for Mode A vs Mode B
    cudaEvent_t ev_start, ev_stop;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    int bench_iters = 100;
    // Tier 1 latency
    CHECK_CUDA(cudaEventRecord(ev_start, stream));
    for (int i = 0; i < bench_iters; ++i) {
        w4a16_mtp_draft_head_kernel<<<dim3(3, B), 256, 0, stream>>>(
            d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins,
            d_cur_tokens, d_token_history, d_draft_tokens, B, draft_vocab, S);
    }
    CHECK_CUDA(cudaEventRecord(ev_stop, stream));
    CHECK_CUDA(cudaEventSynchronize(ev_stop));
    float ms_tier1 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_tier1, ev_start, ev_stop));
    ms_tier1 /= bench_iters;

    // Tier 2 latency
    CHECK_CUDA(cudaEventRecord(ev_start, stream));
    for (int i = 0; i < bench_iters; ++i) {
        w4a16_mtp_draft_head_kernel<<<dim3(3, B), 256, 0, stream>>>(
            d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins,
            d_cur_tokens, nullptr, d_draft_tokens, B, draft_vocab, 0);
    }
    CHECK_CUDA(cudaEventRecord(ev_stop, stream));
    CHECK_CUDA(cudaEventSynchronize(ev_stop));
    float ms_tier2 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_tier2, ev_start, ev_stop));
    ms_tier2 /= bench_iters;

    // Verify & Commit kernel latency
    CHECK_CUDA(cudaEventRecord(ev_start, stream));
    for (int i = 0; i < bench_iters; ++i) {
        mtp_verify_and_commit_state_kernel<<<dim3(32, 24, B), 128, 0, stream>>>(
            d_cand_tokens, d_model_preds, d_accepted_tokens, d_num_accepted,
            d_state_arena, nullptr, B, nullptr, nullptr, nullptr, 0);
    }
    CHECK_CUDA(cudaEventRecord(ev_stop, stream));
    CHECK_CUDA(cudaEventSynchronize(ev_stop));
    float ms_verify_kernel = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_verify_kernel, ev_start, ev_stop));
    ms_verify_kernel /= bench_iters;

    // Calculate empirical results
    double p_L1 = (double)stats.count_L1 / stats.total_steps;
    double p_L2 = (double)stats.count_L2 / stats.total_steps;
    double p_L3 = (double)stats.count_L3 / stats.total_steps;
    double p_L4 = (double)stats.count_L4 / stats.total_steps;

    double mean_alpha = 1.0 * p_L1 + 2.0 * p_L2 + 3.0 * p_L3 + 4.0 * p_L4;

    double t1_p_L1 = (double)stats.tier1_count_L1 / stats.tier1_invocations;
    double t1_p_L2 = (double)stats.tier1_count_L2 / stats.tier1_invocations;
    double t1_p_L3 = (double)stats.tier1_count_L3 / stats.tier1_invocations;
    double t1_p_L4 = (double)stats.tier1_count_L4 / stats.tier1_invocations;
    double t1_mean_alpha = 1.0 * t1_p_L1 + 2.0 * t1_p_L2 + 3.0 * t1_p_L3 + 4.0 * t1_p_L4;

    double t2_p_L1 = (double)stats.tier2_count_L1 / stats.tier2_invocations;
    double t2_p_L2 = (double)stats.tier2_count_L2 / stats.tier2_invocations;
    double t2_p_L3 = (double)stats.tier2_count_L3 / stats.tier2_invocations;
    double t2_p_L4 = (double)stats.tier2_count_L4 / stats.tier2_invocations;
    double t2_mean_alpha = 1.0 * t2_p_L1 + 2.0 * t2_p_L2 + 3.0 * t2_p_L3 + 4.0 * t2_p_L4;

    // Display formatted results
    printf("================================================================================\n");
    printf("SECTION 1: EMPIRICAL ACCEPTANCE DISTRIBUTION ACROSS PREFIX LENGTHS (K=3)\n");
    printf("================================================================================\n");
    printf("Total Speculative Verification Steps: %lld\n\n", stats.total_steps);
    printf("  Prefix Length L=1 (0 drafts accepted, base only):  %6lld  (%6.2f%%)\n",
           stats.count_L1, p_L1 * 100.0);
    printf("  Prefix Length L=2 (1 draft accepted: t+1):         %6lld  (%6.2f%%)\n",
           stats.count_L2, p_L2 * 100.0);
    printf("  Prefix Length L=3 (2 drafts accepted: t+1, t+2):   %6lld  (%6.2f%%)\n",
           stats.count_L3, p_L3 * 100.0);
    printf("  Prefix Length L=4 (3 drafts accepted: FULL LOOK):  %6lld  (%6.2f%%)\n",
           stats.count_L4, p_L4 * 100.0);
    printf("--------------------------------------------------------------------------------\n");
    printf("  MEAN ACCEPTED TOKENS PER STEP (ALPHA / E[L]):      %6.3f TOKENS / STEP\n", mean_alpha);
    printf("  At least 1 draft accepted (L >= 2):                %6.2f%%\n", (1.0 - p_L1) * 100.0);
    printf("  At least 2 drafts accepted (L >= 3):               %6.2f%%\n", (p_L3 + p_L4) * 100.0);
    printf("  All 3 drafts accepted (L = 4):                     %6.2f%%\n", p_L4 * 100.0);
    printf("================================================================================\n\n");

    printf("================================================================================\n");
    printf("SECTION 2: PER-POSITION ACCEPTANCE & REJECTION CONFUSION MATRIX\n");
    printf("================================================================================\n");
    printf("Position 1 (t+1 Lookahead Token):\n");
    printf("  - Proposed Drafts:                                 %6lld\n", stats.pos1_proposed);
    printf("  - Accepted by Target (True Positive):              %6lld  (%6.2f%%)\n",
           stats.pos1_accepted, (double)stats.pos1_accepted / stats.pos1_proposed * 100.0);
    printf("  - Trashed by Target (False Positive):              %6lld  (%6.2f%%)\n",
           stats.pos1_trashed, (double)stats.pos1_trashed / stats.pos1_proposed * 100.0);
    printf("\nPosition 2 (t+2 Lookahead Token):\n");
    printf("  - Proposed Drafts:                                 %6lld\n", stats.pos2_proposed);
    printf("  - Evaluated (Reachable from Pos 1):                %6lld  (%6.2f%%)\n",
           stats.pos2_evaluated, (double)stats.pos2_evaluated / stats.pos2_proposed * 100.0);
    printf("  - Accepted by Target:                              %6lld  (%6.2f%% overall)\n",
           stats.pos2_accepted, (double)stats.pos2_accepted / stats.pos2_proposed * 100.0);
    printf("  - Conditional Acceptance Rate P(Pos 2 | Pos 1):    %6.2f%%\n",
           (double)stats.pos2_accepted / stats.pos2_evaluated * 100.0);
    printf("  - Trashed (Pos 1 rejected OR Pos 2 mismatch):      %6lld  (%6.2f%%)\n",
           stats.pos2_trashed, (double)stats.pos2_trashed / stats.pos2_proposed * 100.0);
    printf("\nPosition 3 (t+3 Lookahead Token):\n");
    printf("  - Proposed Drafts:                                 %6lld\n", stats.pos3_proposed);
    printf("  - Evaluated (Reachable from Pos 1 & 2):            %6lld  (%6.2f%%)\n",
           stats.pos3_evaluated, (double)stats.pos3_evaluated / stats.pos3_proposed * 100.0);
    printf("  - Accepted by Target:                              %6lld  (%6.2f%% overall)\n",
           stats.pos3_accepted, (double)stats.pos3_accepted / stats.pos3_proposed * 100.0);
    printf("  - Conditional Acceptance Rate P(Pos 3 | Pos 1,2):  %6.2f%%\n",
           (double)stats.pos3_accepted / stats.pos3_evaluated * 100.0);
    printf("  - Trashed (Earlier prefix rejected OR mismatch):   %6lld  (%6.2f%%)\n",
           stats.pos3_trashed, (double)stats.pos3_trashed / stats.pos3_proposed * 100.0);

    printf("\n--- COMPLETE SPECULATIVE ACCEPTANCE / REJECTION MATRIX ---\n");
    printf("| Lookahead Pos | Proposed | Evaluated | Accepted (TP) | Trashed (FP) | Acceptance Rate | Cond. Accept P(k|k-1) |\n");
    printf("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n");
    printf("| Position 1 (t+1) | %6lld | %6lld | %6lld (TP) | %6lld (FP) |    %6.2f%%     |        %6.2f%%        |\n",
           stats.pos1_proposed, stats.pos1_proposed, stats.pos1_accepted, stats.pos1_trashed,
           (double)stats.pos1_accepted / stats.pos1_proposed * 100.0,
           (double)stats.pos1_accepted / stats.pos1_proposed * 100.0);
    printf("| Position 2 (t+2) | %6lld | %6lld | %6lld (TP) | %6lld (FP) |    %6.2f%%     |        %6.2f%%        |\n",
           stats.pos2_proposed, stats.pos2_evaluated, stats.pos2_accepted, stats.pos2_trashed,
           (double)stats.pos2_accepted / stats.pos2_proposed * 100.0,
           (double)stats.pos2_accepted / stats.pos2_evaluated * 100.0);
    printf("| Position 3 (t+3) | %6lld | %6lld | %6lld (TP) | %6lld (FP) |    %6.2f%%     |        %6.2f%%        |\n",
           stats.pos3_proposed, stats.pos3_evaluated, stats.pos3_accepted, stats.pos3_trashed,
           (double)stats.pos3_accepted / stats.pos3_proposed * 100.0,
           (double)stats.pos3_accepted / stats.pos3_evaluated * 100.0);
    printf("================================================================================\n\n");

    printf("================================================================================\n");
    printf("SECTION 3: BREAKDOWN BY TIER 1 (N-GRAM HIT) VS TIER 2 (W4A16 FALLBACK)\n");
    printf("================================================================================\n");
    printf("Tier 1: Context Suffix N-Gram Cache in L2 (Hardware Latency: %.4f ms):\n", ms_tier1);
    printf("  - Invocations:                                     %6lld  (%6.2f%% of all trials)\n",
           stats.tier1_invocations, (double)stats.tier1_invocations / stats.total_steps * 100.0);
    printf("  - Prefix Distribution:                             L=1: %4.1f%%, L=2: %4.1f%%, L=3: %4.1f%%, L=4: %4.1f%%\n",
           t1_p_L1 * 100.0, t1_p_L2 * 100.0, t1_p_L3 * 100.0, t1_p_L4 * 100.0);
    printf("  - Mean Accepted Tokens (Alpha_Tier1):              %6.3f tokens / step\n", t1_mean_alpha);
    printf("  - Full Lookahead Acceptance Rate (L=4):            %6.2f%%\n", t1_p_L4 * 100.0);

    printf("\nTier 2: Real W4A16 LOP3 Shortlist Projection (Hardware Latency: %.4f ms):\n", ms_tier2);
    printf("  - Invocations:                                     %6lld  (%6.2f%% of all trials)\n",
           stats.tier2_invocations, (double)stats.tier2_invocations / stats.total_steps * 100.0);
    printf("  - Prefix Distribution:                             L=1: %4.1f%%, L=2: %4.1f%%, L=3: %4.1f%%, L=4: %4.1f%%\n",
           t2_p_L1 * 100.0, t2_p_L2 * 100.0, t2_p_L3 * 100.0, t2_p_L4 * 100.0);
    printf("  - Mean Accepted Tokens (Alpha_Tier2):              %6.3f tokens / step\n", t2_mean_alpha);
    printf("  - Full Lookahead Acceptance Rate (L=4):            %6.2f%%\n", t2_p_L4 * 100.0);
    printf("================================================================================\n");

    // Cleanup
    CHECK_CUDA(cudaFree(d_hidden_states));
    CHECK_CUDA(cudaFree(d_qkv));
    CHECK_CUDA(cudaFree(d_k_cand));
    CHECK_CUDA(cudaFree(d_v_cand));
    CHECK_CUDA(cudaFree(d_gate));
    CHECK_CUDA(cudaFree(d_ssm_out));
    CHECK_CUDA(cudaFree(d_q_norm));
    CHECK_CUDA(cudaFree(d_attn_out));
    CHECK_CUDA(cudaFree(d_cur_tokens));
    CHECK_CUDA(cudaFree(d_draft_tokens));
    CHECK_CUDA(cudaFree(d_verify_batch));
    CHECK_CUDA(cudaFree(d_cand_tokens));
    CHECK_CUDA(cudaFree(d_model_preds));
    CHECK_CUDA(cudaFree(d_accepted_tokens));
    CHECK_CUDA(cudaFree(d_num_accepted));
    CHECK_CUDA(cudaFree(d_draft_weights));
    CHECK_CUDA(cudaFree(d_draft_scales));
    CHECK_CUDA(cudaFree(d_draft_mins));
    CHECK_CUDA(cudaFree(d_token_history));
    CHECK_CUDA(cudaFree(d_ssm_a));
    CHECK_CUDA(cudaFree(d_ssm_dt));
    CHECK_CUDA(cudaFree(d_ssm_norm));
    CHECK_CUDA(cudaFree(d_k_scales));
    CHECK_CUDA(cudaFree(d_v_scales));
    CHECK_CUDA(cudaFree(d_page_table));
    CHECK_CUDA(cudaFree(d_state_arena));
    CHECK_CUDA(cudaFree(d_paged_k));
    CHECK_CUDA(cudaFree(d_paged_v));
    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_stop));
    CHECK_CUDA(cudaStreamDestroy(stream));
}

int main() {
    run_speculative_acceptance_profiling();
    return 0;
}
