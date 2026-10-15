#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/qwen35_fused_elementwise.cuh"
#include "src/qwen35_mtp_speculative.cuh"

#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

int main() {
    printf("================================================================================\n");
    printf("CAMPAIGN 12: LONG-CONTEXT (S=128..8192) SPECULATIVE MTP SPLIT-KV BENCHMARK\n");
    printf("Hardware: NVIDIA GeForce RTX 4070 Laptop GPU (AD106 / sm_89, 36 SMs, 32 MB L2)\n");
    printf("================================================================================\n\n");

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    std::vector<int> batch_sizes = {1, 2, 4, 8, 16, 32};
    std::vector<int> seq_lengths = {128, 512, 1024, 2048, 4096, 8192};
    const int page_size = 64;

    printf("%-6s | %-8s | %-8s | %-12s | %-15s | %-15s\n",
           "Batch", "SeqLen", "Splits", "Verify (us)", "Merge (us)", "Total (us)");
    printf("-------+----------+----------+--------------+-----------------+----------------\n");

    for (int B : batch_sizes) {
        int max_m = 4 * B;
        int max_splits = 16;

        // Allocate inputs
        __nv_bfloat16 *d_q, *d_k_cand, *d_v_cand, *d_attn_gate, *d_q_norm_w, *d_out;
        __nv_fp8_e4m3 *d_paged_k, *d_paged_v;
        float *d_k_scales, *d_v_scales, *d_split_max, *d_split_sum, *d_split_accum;
        int *d_page_table;

        CHECK_CUDA(cudaMalloc(&d_q, (size_t)max_m * 16 * 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_k_cand, (size_t)max_m * 4 * 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_v_cand, (size_t)max_m * 4 * 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_attn_gate, (size_t)max_m * 16 * 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_q_norm_w, 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out, (size_t)max_m * 16 * 256 * sizeof(__nv_bfloat16)));

        int max_s = 8192;
        int num_pages = (B * max_s + 63) / 64;
        CHECK_CUDA(cudaMalloc(&d_paged_k, (size_t)num_pages * page_size * 4 * 256 * sizeof(__nv_fp8_e4m3)));
        CHECK_CUDA(cudaMalloc(&d_paged_v, (size_t)num_pages * page_size * 4 * 256 * sizeof(__nv_fp8_e4m3)));

        CHECK_CUDA(cudaMalloc(&d_k_scales, 4 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v_scales, 4 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_page_table, (size_t)B * ((max_s + 63) / 64) * sizeof(int)));

        CHECK_CUDA(cudaMalloc(&d_split_max, (size_t)max_m * 16 * max_splits * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_split_sum, (size_t)max_m * 16 * max_splits * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_split_accum, (size_t)max_m * 16 * max_splits * 256 * sizeof(float)));

        // Initialize mock page table
        std::vector<int> h_pt(B * ((max_s + 63) / 64));
        for (size_t i = 0; i < h_pt.size(); ++i) h_pt[i] = (int)(i % num_pages);
        CHECK_CUDA(cudaMemcpy(d_page_table, h_pt.data(), h_pt.size() * sizeof(int), cudaMemcpyHostToDevice));

        // Memset buffers
        CHECK_CUDA(cudaMemset(d_q, 0x3c, (size_t)max_m * 16 * 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_k_cand, 0x3c, (size_t)max_m * 4 * 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_v_cand, 0x3c, (size_t)max_m * 4 * 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_attn_gate, 0x3c, (size_t)max_m * 16 * 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_q_norm_w, 0x3f, 256 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_paged_k, 0x3c, (size_t)num_pages * page_size * 4 * 256 * sizeof(__nv_fp8_e4m3)));
        CHECK_CUDA(cudaMemset(d_paged_v, 0x3c, (size_t)num_pages * page_size * 4 * 256 * sizeof(__nv_fp8_e4m3)));

        for (int S : seq_lengths) {
            int splits = get_adaptive_split_kv_splits(B, S);

            // Warmup
            for (int w = 0; w < 10; ++w) {
                dispatch_fast_gqa_mtp_verify(
                    stream, d_q, d_k_cand, d_v_cand, d_attn_gate, d_q_norm_w,
                    d_paged_k, d_paged_v, d_k_scales, d_v_scales, d_page_table,
                    d_out, B, S, page_size,
                    d_split_max, d_split_sum, d_split_accum);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // Benchmark Total
            const int iters = 50;
            CHECK_CUDA(cudaEventRecord(start, stream));
            for (int i = 0; i < iters; ++i) {
                dispatch_fast_gqa_mtp_verify(
                    stream, d_q, d_k_cand, d_v_cand, d_attn_gate, d_q_norm_w,
                    d_paged_k, d_paged_v, d_k_scales, d_v_scales, d_page_table,
                    d_out, B, S, page_size,
                    d_split_max, d_split_sum, d_split_accum);
            }
            CHECK_CUDA(cudaEventRecord(stop, stream));
            CHECK_CUDA(cudaEventSynchronize(stop));

            float total_ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));
            float total_us = (total_ms / (float)iters) * 1000.0f;

            // Measure merge isolated if splits > 1
            float merge_us = 0.0f;
            if (splits > 1) {
                dim3 grid_merge(16, 4 * B);
                dim3 block_merge(32);
                CHECK_CUDA(cudaEventRecord(start, stream));
                for (int i = 0; i < iters; ++i) {
                    fast_gqa_mtp_merge_kernel<<<grid_merge, block_merge, 0, stream>>>(
                        d_split_max, d_split_sum, d_split_accum,
                        d_attn_gate, d_out, B, splits);
                }
                CHECK_CUDA(cudaEventRecord(stop, stream));
                CHECK_CUDA(cudaEventSynchronize(stop));
                float merge_ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&merge_ms, start, stop));
                merge_us = (merge_ms / (float)iters) * 1000.0f;
            }

            float verify_us = total_us - merge_us;

            printf("B=%-4d | S=%-6d | %-8d | %-12.2f | %-15.2f | %-15.2f\n",
                   B, S, splits, verify_us, merge_us, total_us);
        }
        printf("-------+----------+----------+--------------+-----------------+----------------\n");

        CHECK_CUDA(cudaFree(d_q));
        CHECK_CUDA(cudaFree(d_k_cand));
        CHECK_CUDA(cudaFree(d_v_cand));
        CHECK_CUDA(cudaFree(d_attn_gate));
        CHECK_CUDA(cudaFree(d_q_norm_w));
        CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_paged_k));
        CHECK_CUDA(cudaFree(d_paged_v));
        CHECK_CUDA(cudaFree(d_k_scales));
        CHECK_CUDA(cudaFree(d_v_scales));
        CHECK_CUDA(cudaFree(d_page_table));
        CHECK_CUDA(cudaFree(d_split_max));
        CHECK_CUDA(cudaFree(d_split_sum));
        CHECK_CUDA(cudaFree(d_split_accum));
    }

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaStreamDestroy(stream));

    printf("\nAll long-context Split-KV benchmarks completed successfully!\n");
    return 0;
}
