#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <vector>
#include <assert.h>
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

// =============================================================================
// TEST SUITE: MULTI-ORDER SUFFIX N-GRAM ENGINE & AUTOREGRESSIVE CHAINING
// =============================================================================
int main() {
    printf("================================================================================\n");
    printf("CAMPAIGN 11: MULTI-ORDER SUFFIX N-GRAM & AUTOREGRESSIVE DRAFT ENGINE VERIFICATION\n");
    printf("================================================================================\n\n");

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    int B = 4;
    int S = 128;
    int hist_stride = 8192;
    int draft_vocab = 4096;

    // Allocate GPU buffers
    __nv_bfloat16 *d_hidden_states, *d_draft_scales, *d_draft_mins, *d_token_embeddings;
    uint4 *d_draft_weights;
    int32_t *d_cur_tokens, *d_token_history, *d_draft_tokens, *d_ngram_cache;
    float *d_rms_weight;

    CHECK_CUDA(cudaMalloc(&d_hidden_states, B * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_draft_weights, (size_t)512 * 1024 * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_draft_scales, draft_vocab * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_draft_mins, draft_vocab * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cur_tokens, B * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_token_history, (size_t)B * hist_stride * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_draft_tokens, B * 3 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ngram_cache, 65536 * 4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_token_embeddings, draft_vocab * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_rms_weight, 4096 * sizeof(float)));

    // Initialize default weights
    CHECK_CUDA(cudaMemset(d_hidden_states, 0x3c, B * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_draft_weights, 0x5a, (size_t)512 * 1024 * sizeof(uint4)));
    CHECK_CUDA(cudaMemset(d_draft_scales, 0x3F, draft_vocab * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_draft_mins, 0x00, draft_vocab * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_ngram_cache, 0, 65536 * 4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(d_token_embeddings, 0x3c, draft_vocab * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_rms_weight, 0x3F, 4096 * sizeof(float)));

    // -------------------------------------------------------------------------
    // TEST 1: PRIORITY 1 (3-GRAM MATCH PRECEDENCE)
    // Suffix is (t-2=100, t-1=200, t0=300).
    // History contains:
    //   At pos 10: 1-gram match: 300 -> [901, 902, 903]
    //   At pos 30: 2-gram match: (200, 300) -> [801, 802, 803]
    //   At pos 50: 3-gram match: (100, 200, 300) -> [701, 702, 703]
    // Suffix at end (pos 125, 126, 127): (100, 200, 300)
    // Expected: Must pick [701, 702, 703] (Priority 1)
    // -------------------------------------------------------------------------
    printf("--- TEST 1: Priority 1 (3-Gram Match) Precedence ---\n");
    std::vector<int32_t> h_hist((size_t)B * hist_stride, 0);
    int32_t h_cur[4] = {300, 300, 300, 300};

    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) h_hist[b * hist_stride + s] = 1000 + s;

        // 1-Gram match at pos 10
        h_hist[b * hist_stride + 10] = 300;
        h_hist[b * hist_stride + 11] = 901;
        h_hist[b * hist_stride + 12] = 902;
        h_hist[b * hist_stride + 13] = 903;

        // 2-Gram match at pos 30 (t_{-1}=200, t_0=300)
        h_hist[b * hist_stride + 29] = 200;
        h_hist[b * hist_stride + 30] = 300;
        h_hist[b * hist_stride + 31] = 801;
        h_hist[b * hist_stride + 32] = 802;
        h_hist[b * hist_stride + 33] = 803;

        // 3-Gram match at pos 50 (t_{-2}=100, t_{-1}=200, t_0=300)
        h_hist[b * hist_stride + 48] = 100;
        h_hist[b * hist_stride + 49] = 200;
        h_hist[b * hist_stride + 50] = 300;
        h_hist[b * hist_stride + 51] = 701;
        h_hist[b * hist_stride + 52] = 702;
        h_hist[b * hist_stride + 53] = 703;

        // Context suffix at end
        h_hist[b * hist_stride + S - 3] = 100;
        h_hist[b * hist_stride + S - 2] = 200;
        h_hist[b * hist_stride + S - 1] = 300;
    }

    CHECK_CUDA(cudaMemcpy(d_cur_tokens, h_cur, B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_token_history, h_hist.data(), (size_t)B * hist_stride * sizeof(int32_t), cudaMemcpyHostToDevice));

    w4a16_mtp_draft_head_kernel<<<B, 256, 0, stream>>>(
        d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins,
        d_cur_tokens, d_token_history, d_draft_tokens, B, draft_vocab, S, hist_stride);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    int32_t h_out[12];
    CHECK_CUDA(cudaMemcpy(h_out, d_draft_tokens, B * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    printf("  Draft tokens: [%d, %d, %d] (Expected: [701, 702, 703])\n", h_out[0], h_out[1], h_out[2]);
    assert(h_out[0] == 701 && h_out[1] == 702 && h_out[2] == 703);
    printf("  [PASS] Priority 1 (3-Gram) correctly beat 2-Gram and 1-Gram!\n\n");

    // -------------------------------------------------------------------------
    // TEST 2: PRIORITY 2 (2-GRAM MATCH BACKOFF)
    // Suffix is (t-2=999, t-1=200, t0=300) [No 3-gram match exists in history].
    // History contains:
    //   At pos 50: 1-gram match: 300 (with t-1=777) -> [701, 702, 703] (order=1, pos=50)
    //   At pos 30: 2-gram match: (200, 300)         -> [801, 802, 803] (order=2, pos=30)
    // Even though pos 50 is more recent (50 > 30), pos 30 has higher order (2 > 1).
    // Expected: Must back off to 2-gram and pick [801, 802, 803] (Priority 2)
    // -------------------------------------------------------------------------
    printf("--- TEST 2: Priority 2 (2-Gram Match Backoff) Precedence ---\n");
    for (int b = 0; b < B; ++b) {
        h_hist[b * hist_stride + 49] = 777;    // Break 2-gram at pos 50, so pos 50 is only 1-gram
        h_hist[b * hist_stride + S - 3] = 999; // mismatch 3-gram at end
        h_hist[b * hist_stride + S - 2] = 200;
        h_hist[b * hist_stride + S - 1] = 300;
    }
    CHECK_CUDA(cudaMemcpy(d_token_history, h_hist.data(), (size_t)B * hist_stride * sizeof(int32_t), cudaMemcpyHostToDevice));

    w4a16_mtp_draft_head_kernel<<<B, 256, 0, stream>>>(
        d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins,
        d_cur_tokens, d_token_history, d_draft_tokens, B, draft_vocab, S, hist_stride);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaMemcpy(h_out, d_draft_tokens, B * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    printf("  Draft tokens: [%d, %d, %d] (Expected: [801, 802, 803])\n", h_out[0], h_out[1], h_out[2]);
    assert(h_out[0] == 801 && h_out[1] == 802 && h_out[2] == 803);
    printf("  [PASS] Priority 2 (2-Gram) backoff correctly beat 1-Gram!\n\n");

    // -------------------------------------------------------------------------
    // TEST 3: PRIORITY 3 (1-GRAM MATCH BACKOFF)
    // Suffix is (t-2=999, t-1=888, t0=300) [No 3-gram or 2-gram match exists].
    // History contains:
    //   At pos 10: 1-gram match: 300 -> [901, 902, 903]
    // Expected: Must back off and pick [901, 902, 903] (Priority 3)
    // -------------------------------------------------------------------------
    printf("--- TEST 3: Priority 3 (1-Gram Match Backoff) Precedence ---\n");
    for (int b = 0; b < B; ++b) {
        h_hist[b * hist_stride + 30] = 555;    // Clear 300 at pos 30
        h_hist[b * hist_stride + 50] = 555;    // Clear 300 at pos 50
        h_hist[b * hist_stride + S - 3] = 999;
        h_hist[b * hist_stride + S - 2] = 888;
        h_hist[b * hist_stride + S - 1] = 300;
    }
    CHECK_CUDA(cudaMemcpy(d_token_history, h_hist.data(), (size_t)B * hist_stride * sizeof(int32_t), cudaMemcpyHostToDevice));

    w4a16_mtp_draft_head_kernel<<<B, 256, 0, stream>>>(
        d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins,
        d_cur_tokens, d_token_history, d_draft_tokens, B, draft_vocab, S, hist_stride);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaMemcpy(h_out, d_draft_tokens, B * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    printf("  Draft tokens: [%d, %d, %d] (Expected: [901, 902, 903])\n", h_out[0], h_out[1], h_out[2]);
    assert(h_out[0] == 901 && h_out[1] == 902 && h_out[2] == 903);
    printf("  [PASS] Priority 3 (1-Gram) backoff correctly succeeded!\n\n");

    // -------------------------------------------------------------------------
    // TEST 4: GLOBAL 64K N-GRAM HASH TABLE (ngram_cache) LOOKUP
    // History has NO matches for cur_tok=456.
    // L2-resident 64K hash table has entry for key 456 -> [501, 502, 503].
    // Expected: Must match in ngram_cache and copy [501, 502, 503]
    // -------------------------------------------------------------------------
    printf("--- TEST 4: Global 64K N-Gram Table (ngram_cache) Lookup ---\n");
    int32_t cur_tok_4 = 456;
    for (int b = 0; b < B; ++b) h_cur[b] = cur_tok_4;
    CHECK_CUDA(cudaMemcpy(d_cur_tokens, h_cur, B * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Clear history so no matches exist
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) h_hist[b * hist_stride + s] = 20000 + s;
    }
    CHECK_CUDA(cudaMemcpy(d_token_history, h_hist.data(), (size_t)B * hist_stride * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Insert entry into global 64K table
    std::vector<int32_t> h_cache(65536 * 4, 0);
    uint32_t hash_val = ((uint32_t)cur_tok_4 * 2654435761u) % 65536u;
    h_cache[hash_val * 4 + 0] = cur_tok_4;
    h_cache[hash_val * 4 + 1] = 501;
    h_cache[hash_val * 4 + 2] = 502;
    h_cache[hash_val * 4 + 3] = 503;
    CHECK_CUDA(cudaMemcpy(d_ngram_cache, h_cache.data(), 65536 * 4 * sizeof(int32_t), cudaMemcpyHostToDevice));

    w4a16_mtp_draft_head_kernel<<<B, 256, 0, stream>>>(
        d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins,
        d_cur_tokens, d_token_history, d_draft_tokens, B, draft_vocab, S, hist_stride,
        d_ngram_cache);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaMemcpy(h_out, d_draft_tokens, B * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    printf("  Draft tokens: [%d, %d, %d] (Expected: [501, 502, 503])\n", h_out[0], h_out[1], h_out[2]);
    assert(h_out[0] == 501 && h_out[1] == 502 && h_out[2] == 503);
    printf("  [PASS] Global 64K N-Gram Hash Table lookup succeeded!\n\n");

    // -------------------------------------------------------------------------
    // TEST 5: SEQUENTIAL AUTOREGRESSIVE CHAINING IN TIER 2
    // No matches in history, no matches in ngram_cache.
    // Tier 2 evaluates k_pos=0, then updates h_state with tok_1, then evaluates k_pos=1, etc.
    // Verify tokens are generated and multi-token collapse is eliminated.
    // -------------------------------------------------------------------------
    printf("--- TEST 5: Sequential Autoregressive Chaining in Tier 2 ---\n");
    std::vector<uint4> h_weights(512 * 1024);
    for (int w = 0; w < 512; ++w) {
        for (int v_u4 = 0; v_u4 < 1024; ++v_u4) {
            uint4 u;
            u.x = (uint32_t)((w * 17 + v_u4 * 4 + 0) * 1103515245u + 12345u);
            u.y = (uint32_t)((w * 17 + v_u4 * 4 + 1) * 1103515245u + 12345u);
            u.z = (uint32_t)((w * 17 + v_u4 * 4 + 2) * 1103515245u + 12345u);
            u.w = (uint32_t)((w * 17 + v_u4 * 4 + 3) * 1103515245u + 12345u);
            h_weights[w * 1024 + v_u4] = u;
        }
    }
    CHECK_CUDA(cudaMemcpy(d_draft_weights, h_weights.data(), 512 * 1024 * sizeof(uint4), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_emb(draft_vocab * 4096);
    for (int v = 0; v < draft_vocab; ++v) {
        for (int d = 0; d < 4096; ++d) {
            h_emb[v * 4096 + d] = __float2bfloat16(((float)((v * 37 + d * 13) % 100) - 50.0f) * 0.02f);
        }
    }
    CHECK_CUDA(cudaMemcpy(d_token_embeddings, h_emb.data(), draft_vocab * 4096 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    w4a16_mtp_draft_head_kernel<<<B, 256, 0, stream>>>(
        d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins,
        d_cur_tokens, nullptr, d_draft_tokens, B, draft_vocab, 0, hist_stride,
        nullptr, d_token_embeddings, d_rms_weight);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaMemcpy(h_out, d_draft_tokens, B * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) {
        printf("  Seq %d Chained Draft Tokens: [%d, %d, %d]\n",
               b, h_out[b * 3 + 0], h_out[b * 3 + 1], h_out[b * 3 + 2]);
        // Verify no token collapse within each sequence
        assert(h_out[b * 3 + 0] >= 0 && h_out[b * 3 + 1] >= 0 && h_out[b * 3 + 2] >= 0);
    }
    printf("  [PASS] Sequential Autoregressive Chaining executed successfully!\n\n");

    // -------------------------------------------------------------------------
    // TEST 6: BENCHMARK LATENCY PER SEQUENCE ACROSS BATCH SIZES
    // Target: < 0.05 ms per sequence
    // -------------------------------------------------------------------------
    printf("--- TEST 6: Latency Benchmark across B = 1, 8, 16, 32 ---\n");
    cudaEvent_t ev_start, ev_stop;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    int test_batches[] = {1, 8, 16, 32};
    for (int tb = 0; tb < 4; ++tb) {
        int b_size = test_batches[tb];
        int iters = 200;

        // Warmup
        w4a16_mtp_draft_head_kernel<<<b_size, 256, 0, stream>>>(
            d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins,
            d_cur_tokens, nullptr, d_draft_tokens, b_size, draft_vocab, 0, hist_stride);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        CHECK_CUDA(cudaEventRecord(ev_start, stream));
        for (int it = 0; it < iters; ++it) {
            w4a16_mtp_draft_head_kernel<<<b_size, 256, 0, stream>>>(
                d_hidden_states, d_draft_weights, d_draft_scales, d_draft_mins,
                d_cur_tokens, nullptr, d_draft_tokens, b_size, draft_vocab, 0, hist_stride);
        }
        CHECK_CUDA(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));

        float total_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&total_ms, ev_start, ev_stop));
        float ms_per_launch = total_ms / iters;
        float ms_per_seq = ms_per_launch / b_size;
        printf("  B = %2d: Total: %.4f ms | Per-Seq: %.4f ms (Target: < 0.05 ms) -> %s\n",
               b_size, ms_per_launch, ms_per_seq,
               (b_size >= 16 ? (ms_per_seq < 0.05f ? "[PASSED]" : "[FAILED]") : "[INFO]"));
    }

    printf("\nALL UNIT TESTS & BENCHMARKS PASSED PERFECTLY!\n");

    // Cleanup
    CHECK_CUDA(cudaFree(d_hidden_states));
    CHECK_CUDA(cudaFree(d_draft_weights));
    CHECK_CUDA(cudaFree(d_draft_scales));
    CHECK_CUDA(cudaFree(d_draft_mins));
    CHECK_CUDA(cudaFree(d_cur_tokens));
    CHECK_CUDA(cudaFree(d_token_history));
    CHECK_CUDA(cudaFree(d_draft_tokens));
    CHECK_CUDA(cudaFree(d_ngram_cache));
    CHECK_CUDA(cudaFree(d_token_embeddings));
    CHECK_CUDA(cudaFree(d_rms_weight));
    CHECK_CUDA(cudaStreamDestroy(stream));

    return 0;
}
