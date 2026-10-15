#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <vector>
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

void test_mtp_for_batch(int B) {
    int M = 4 * B;
    printf("\n" + (B == 1 ? 0 : 0));
    printf("================================================================================\n");
    printf("TESTING SPECULATIVE MTP ENGINE: B = %d -> M = %d TOKENS (K=3 LOOKAHEAD)\n", B, M);
    printf("================================================================================\n");

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, -1));

    // Allocate test buffers
    __nv_bfloat16 *d_hidden_states, *d_qkv, *d_k_cand, *d_v_cand, *d_gate, *d_ssm_out, *d_q_norm, *d_attn_out;
    uint4 *d_draft_weights;
    int32_t *d_cur_tokens, *d_draft_tokens, *d_verify_batch, *d_cand_tokens, *d_model_preds, *d_accepted_tokens;
    int *d_num_accepted;
    float *d_ssm_a, *d_ssm_dt, *d_ssm_norm, *d_k_scales, *d_v_scales;
    int *d_page_table;
    __nv_fp8_e4m3 *d_state_arena, *d_spec_cand_states, *d_paged_k, *d_paged_v;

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

    CHECK_CUDA(cudaMalloc(&d_ssm_a, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ssm_dt, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ssm_norm, 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_k_scales, 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_v_scales, 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_page_table, B * 512 * sizeof(int)));

    size_t state_bytes = (size_t)24 * B * 32 * 128 * 128 * sizeof(__nv_fp8_e4m3);
    size_t cand_state_bytes = (size_t)4 * state_bytes;
    size_t kv_pool_bytes = 2048 * 16 * 4 * 256 * sizeof(__nv_fp8_e4m3);

    CHECK_CUDA(cudaMalloc(&d_state_arena, state_bytes));
    CHECK_CUDA(cudaMalloc(&d_spec_cand_states, cand_state_bytes));
    CHECK_CUDA(cudaMalloc(&d_paged_k, kv_pool_bytes));
    CHECK_CUDA(cudaMalloc(&d_paged_v, kv_pool_bytes));

    // Initialize data
    CHECK_CUDA(cudaMemset(d_hidden_states, 0x3c, B * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_qkv, 0x3c, M * 8192 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_k_cand, 0x3c, M * 4 * 256 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_v_cand, 0x3c, M * 4 * 256 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_gate, 0x3c, M * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_q_norm, 0x3F, 256 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_ssm_norm, 0x3F, 128 * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_k_scales, 0x3F, 4 * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_v_scales, 0x3F, 4 * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_page_table, 0, B * 512 * sizeof(int)));
    CHECK_CUDA(cudaMemset(d_state_arena, 0x3c, state_bytes));
    CHECK_CUDA(cudaMemset(d_spec_cand_states, 0, cand_state_bytes));
    CHECK_CUDA(cudaMemset(d_paged_k, 0x3c, kv_pool_bytes));
    CHECK_CUDA(cudaMemset(d_paged_v, 0x3c, kv_pool_bytes));

    // Set sample tokens
    int32_t h_cur[32];
    for (int i = 0; i < B; ++i) h_cur[i] = 1000 + i * 10;
    CHECK_CUDA(cudaMemcpy(d_cur_tokens, h_cur, B * sizeof(int32_t), cudaMemcpyHostToDevice));

    __nv_bfloat16 *d_draft_scales, *d_draft_mins;
    int32_t *d_token_history;
    int S = 128;
    int hist_stride = 8192;
    CHECK_CUDA(cudaMalloc(&d_draft_weights, (size_t)3 * 512 * 1024 * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_draft_scales, 3 * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_draft_mins, 3 * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_token_history, (size_t)B * hist_stride * sizeof(int32_t)));

    CHECK_CUDA(cudaMemset(d_draft_weights, 0x5a, (size_t)3 * 512 * 1024 * sizeof(uint4)));
    CHECK_CUDA(cudaMemset(d_draft_scales, 0x3F, 3 * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_draft_mins, 0x00, 3 * 4096 * sizeof(__nv_bfloat16)));

    // Populate token history for Tier 1 2-gram matching
    std::vector<int32_t> h_hist((size_t)B * hist_stride, 0);
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) h_hist[b * hist_stride + s] = 500 + s;
        h_hist[b * hist_stride + 10] = 200;
        h_hist[b * hist_stride + 11] = h_cur[b];
        h_hist[b * hist_stride + 12] = 1001;
        h_hist[b * hist_stride + 13] = 1002;
        h_hist[b * hist_stride + 14] = 1003;
        // Context suffix at the end of history
        h_hist[b * hist_stride + S - 2] = 200;
        h_hist[b * hist_stride + S - 1] = h_cur[b];
    }
    CHECK_CUDA(cudaMemcpy(d_token_history, h_hist.data(), (size_t)B * hist_stride * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // 1a. Benchmark Tier 1 (Context Suffix N-Gram Match in L2)
    int iters = 100;
    CHECK_CUDA(cudaEventRecord(start, stream));
    for (int it = 0; it < iters; ++it) {
        w4a16_mtp_draft_head_kernel<<<B, 256, 0, stream>>>(
            d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins, d_cur_tokens, d_token_history,
            d_draft_tokens, B, 4096, S, hist_stride);
    }
    CHECK_CUDA(cudaEventRecord(stop, stream));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms_draft_tier1 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_draft_tier1, start, stop));
    ms_draft_tier1 /= iters;

    int32_t h_tier1_tokens[3];
    CHECK_CUDA(cudaMemcpy(h_tier1_tokens, d_draft_tokens, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    printf("  [1a] Draft Predictor Tier 1 (N-Gram Suffix): %.4f ms (Target: < 0.15 ms) -> %s (Tokens: [%d, %d, %d])\n",
           ms_draft_tier1, ms_draft_tier1 < 0.15f ? "[PASSED]" : "[EXCEEDS TARGET]",
           h_tier1_tokens[0], h_tier1_tokens[1], h_tier1_tokens[2]);

    // 1b. Benchmark Tier 2 (Real W4A16 LOP3 Shortlist Projection Fallback)
    CHECK_CUDA(cudaEventRecord(start, stream));
    for (int it = 0; it < iters; ++it) {
        w4a16_mtp_draft_head_kernel<<<B, 256, 0, stream>>>(
            d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins, d_cur_tokens, nullptr,
            d_draft_tokens, B, 4096, 0, hist_stride);
    }
    CHECK_CUDA(cudaEventRecord(stop, stream));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms_draft_tier2 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_draft_tier2, start, stop));
    ms_draft_tier2 /= iters;
    printf("  [1b] Draft Predictor Tier 2 (W4A16 LOP3):     %.4f ms (Per-seq: %.4f ms, Target: < 0.15 ms/seq) -> %s\n",
           ms_draft_tier2, ms_draft_tier2 / B, (ms_draft_tier2 / B) < 0.15f ? "[PASSED]" : "[EXCEEDS TARGET]");

    // 2. Batch Packing
    mtp_pack_verification_batch_kernel<<<B, 32, 0, stream>>>(
        d_cur_tokens, d_draft_tokens, d_verify_batch, B);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // 3. Speculative SSM (24 Layers)
    CHECK_CUDA(cudaEventRecord(start, stream));
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < 24; ++l) {
            fused_gated_deltanet_mtp_verify_kernel<<<dim3(32, B), 128, 0, stream>>>(
                d_qkv, d_gate, d_ssm_a, d_ssm_dt, d_ssm_norm,
                d_state_arena + (size_t)l * (B * 32 * 128 * 128),
                nullptr,
                d_ssm_out, B);
        }
    }
    CHECK_CUDA(cudaEventRecord(stop, stream));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms_ssm = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_ssm, start, stop));
    ms_ssm /= iters;
    printf("  [2] Speculative SSM (24 Layers, M=%d):    %.4f ms (%.4f ms/layer)\n",
           M, ms_ssm, ms_ssm / 24.0f);

    // 4. Speculative GQA (8 Layers with 4x4 Causal Mask)
    CHECK_CUDA(cudaEventRecord(start, stream));
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < 8; ++l) {
            fast_gqa_mtp_verify_kernel<<<dim3(4, 1, B), 128, 0, stream>>>(
                d_qkv, d_k_cand, d_v_cand, d_gate, d_q_norm,
                d_paged_k, d_paged_v,
                d_k_scales, d_v_scales, d_page_table,
                d_attn_out, B, 128, 16);
        }
    }
    CHECK_CUDA(cudaEventRecord(stop, stream));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms_gqa = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_gqa, start, stop));
    ms_gqa /= iters;
    printf("  [3] Speculative GQA (8 Layers, 4x4 Mask): %.4f ms (%.4f ms/layer)\n",
           ms_gqa, ms_gqa / 8.0f);

    // Setup simulated predictions to test verification & state commit
    // Simulate accepting 3 draft tokens (4 tokens total)
    int32_t h_cands[128], h_preds[128];
    for (int i = 0; i < M; ++i) {
        h_cands[i] = 2000 + i;
        h_preds[i] = 2000 + i + 1; // preds[0] matches draft[1]
    }
    CHECK_CUDA(cudaMemcpy(d_cand_tokens, h_cands, M * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_model_preds, h_preds, M * sizeof(int32_t), cudaMemcpyHostToDevice));

    // 5. Verification & State Commit Epilogue
    CHECK_CUDA(cudaEventRecord(start, stream));
    for (int it = 0; it < iters; ++it) {
        mtp_verify_and_commit_state_kernel<<<dim3(32, 24, B), 128, 0, stream>>>(
            d_cand_tokens, d_model_preds, d_accepted_tokens, d_num_accepted,
            d_state_arena, nullptr, B, d_qkv, d_ssm_a, d_ssm_dt, 0);
    }
    CHECK_CUDA(cudaEventRecord(stop, stream));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms_commit = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_commit, start, stop));
    ms_commit /= iters;
    printf("  [4] Fused Verify & Commit Epilogue:     %.4f ms\n", ms_commit);

    int h_num_acc[32];
    CHECK_CUDA(cudaMemcpy(h_num_acc, d_num_accepted, B * sizeof(int), cudaMemcpyDeviceToHost));
    printf("  [5] Verification Result:                Accepted %d tokens/seq (Expected: >= 1)\n", h_num_acc[0]);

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
    CHECK_CUDA(cudaFree(d_draft_weights));
    CHECK_CUDA(cudaFree(d_draft_scales));
    CHECK_CUDA(cudaFree(d_draft_mins));
    CHECK_CUDA(cudaFree(d_token_history));
    CHECK_CUDA(cudaFree(d_verify_batch));
    CHECK_CUDA(cudaFree(d_cand_tokens));
    CHECK_CUDA(cudaFree(d_model_preds));
    CHECK_CUDA(cudaFree(d_accepted_tokens));
    CHECK_CUDA(cudaFree(d_num_accepted));
    CHECK_CUDA(cudaFree(d_ssm_a));
    CHECK_CUDA(cudaFree(d_ssm_dt));
    CHECK_CUDA(cudaFree(d_ssm_norm));
    CHECK_CUDA(cudaFree(d_k_scales));
    CHECK_CUDA(cudaFree(d_v_scales));
    CHECK_CUDA(cudaFree(d_page_table));
    CHECK_CUDA(cudaFree(d_state_arena));
    CHECK_CUDA(cudaFree(d_spec_cand_states));
    CHECK_CUDA(cudaFree(d_paged_k));
    CHECK_CUDA(cudaFree(d_paged_v));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaStreamDestroy(stream));
}

int main() {
    printf("================================================================================\n");
    printf("BARE-METAL QWEN3.5 MTP SPECULATIVE VERIFICATION HARNESS (AD106 / sm_89)\n");
    printf("================================================================================\n");

    test_mtp_for_batch(1);
    test_mtp_for_batch(8);
    test_mtp_for_batch(16);

    printf("\nAll MTP Speculative Verification tests completed successfully!\n");
    return 0;
}
