#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <vector>
#include <chrono>

#define CHECK_CUDA(call)                                                         \
    do {                                                                         \
        cudaError_t status = call;                                               \
        if (status != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(status));                                 \
                    exit(EXIT_FAILURE);                                          \
        }                                                                        \
    } while (0)

#include "../src/qwen35_b32_dual_hmma.cuh"

// -----------------------------------------------------------------------------
// Baseline Output Projection GEMM (SplitK=1, 32 blocks, 128 cols)
// Suffers from Under-Occupancy on 36 SMs (4 SMs idle)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) w4a16_gemm_b16_baseline_32blk_kernel(
    const __nv_bfloat16* __restrict__ A,          // [M=16, K=4096]
    const uint4* __restrict__ W_q4,               // [K / 64, N / 128, 256] packed weights
    __nv_bfloat16* __restrict__ residual_inout,   // [M, N] in-place residual add
    int M, int K, int N) 
{
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    int n_tiles = (N + 127) / 128;
    int tile_n = blockIdx.x;
    if (tile_n >= n_tiles) return;

    __shared__ __align__(128) __nv_bfloat16 sA[2][16][72];
    __shared__ __align__(128) uint4 sW[2][256];

    int a_load_row = tid / 8;
    int a_load_col = (tid % 8) * 8;
    uint32_t shift = 4 * (lane_id % 4);

    int n_base = tile_n * 128;
    int w_tile_stride = n_tiles * 256;

    float c0[4] = {0.0f};
    float c1[4] = {0.0f};
    int smem_buf = 0;

    if (tid < 128 && a_load_row < M && a_load_col < K) {
        *reinterpret_cast<uint4*>(&sA[0][a_load_row][a_load_col]) = 
            *reinterpret_cast<const uint4*>(&A[a_load_row * K + a_load_col]);
    }
    const uint4* w_src = &W_q4[0 * w_tile_stride + tile_n * 256 + tid];
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(sW[0][tid].x), "=r"(sW[0][tid].y), "=r"(sW[0][tid].z), "=r"(sW[0][tid].w)
                 : "l"(w_src));
    __syncthreads();

    for (int k_idx = 0; k_idx < K; k_idx += 64) {
        int next_k = k_idx + 64;
        int next_smem_buf = 1 - smem_buf;

        if (next_k < K) {
            if (tid < 128 && a_load_row < M && (next_k + a_load_col) < K) {
                *reinterpret_cast<uint4*>(&sA[next_smem_buf][a_load_row][a_load_col]) = 
                    *reinterpret_cast<const uint4*>(&A[a_load_row * K + (next_k + a_load_col)]);
            }
            const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n * 256 + tid];
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(sW[next_smem_buf][tid].x), "=r"(sW[next_smem_buf][tid].y), 
                           "=r"(sW[next_smem_buf][tid].z), "=r"(sW[next_smem_buf][tid].w)
                         : "l"(next_w_src));
        }

        #pragma unroll
        for (int sub_k = 0; sub_k < 64; sub_k += 16) {
            int k_sub_idx = sub_k / 16;
            int a_r0 = lane_id / 4;
            int a_r1 = a_r0 + 8;
            int a_c0 = sub_k + 2 * (lane_id % 4);
            int a_c1 = a_c0 + 8;

            uint32_t a_frag[4] = {
                *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c0]),
                *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c0]),
                *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c1]),
                *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c1])
            };

            int w_base = k_sub_idx * 64 + warp_id * 8;
            int b_col_idx = lane_id / 4;

            uint4 w_vec0 = sW[smem_buf][w_base + (b_col_idx / 4)];
            uint4 w_vec1 = sW[smem_buf][w_base + 2 + (b_col_idx / 4)];

            uint32_t raw_b0 = (b_col_idx % 4 == 0) ? w_vec0.x : ((b_col_idx % 4 == 1) ? w_vec0.y : ((b_col_idx % 4 == 2) ? w_vec0.z : w_vec0.w));
            uint32_t raw_b1 = (b_col_idx % 4 == 0) ? w_vec1.x : ((b_col_idx % 4 == 1) ? w_vec1.y : ((b_col_idx % 4 == 2) ? w_vec1.z : w_vec1.w));

            __nv_bfloat162 b0_v0 = unpack_4bit_bf16_fast(raw_b0 >> shift);
            __nv_bfloat162 b1_v0 = unpack_4bit_bf16_fast(raw_b1 >> shift);
            uint32_t b_frag0[2] = {*reinterpret_cast<uint32_t*>(&b0_v0), *reinterpret_cast<uint32_t*>(&b1_v0)};
            mma_m16n8k16_bf16(c0, a_frag, b_frag0);

            uint4 w_vec2 = sW[smem_buf][w_base + 4 + (b_col_idx / 4)];
            uint4 w_vec3 = sW[smem_buf][w_base + 6 + (b_col_idx / 4)];

            uint32_t raw_b2 = (b_col_idx % 4 == 0) ? w_vec2.x : ((b_col_idx % 4 == 1) ? w_vec2.y : ((b_col_idx % 4 == 2) ? w_vec2.z : w_vec2.w));
            uint32_t raw_b3 = (b_col_idx % 4 == 0) ? w_vec3.x : ((b_col_idx % 4 == 1) ? w_vec3.y : ((b_col_idx % 4 == 2) ? w_vec3.z : w_vec3.w));

            __nv_bfloat162 b0_v1 = unpack_4bit_bf16_fast(raw_b2 >> shift);
            __nv_bfloat162 b1_v1 = unpack_4bit_bf16_fast(raw_b3 >> shift);
            uint32_t b_frag1[2] = {*reinterpret_cast<uint32_t*>(&b0_v1), *reinterpret_cast<uint32_t*>(&b1_v1)};
            mma_m16n8k16_bf16(c1, a_frag, b_frag1);
        }
        __syncthreads();
        smem_buf = next_smem_buf;
    }

    int r_lo = lane_id / 4;
    int r_hi = r_lo + 8;
    int c_col0 = 2 * (lane_id % 4);
    int c_col1 = c_col0 + 1;

    int warp_n = n_base + warp_id * 16;
    int out_c0 = warp_n + c_col0;
    int out_c1 = warp_n + c_col1;
    int out_c2 = warp_n + 8 + c_col0;
    int out_c3 = warp_n + 8 + c_col1;

    const float scale_factor = 0.001f;
    if (residual_inout != nullptr) {
        if (r_lo < M && out_c0 < N) residual_inout[r_lo * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_lo * N + out_c0]) + c0[0] * scale_factor);
        if (r_lo < M && out_c1 < N) residual_inout[r_lo * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_lo * N + out_c1]) + c0[1] * scale_factor);
        if (r_hi < M && out_c0 < N) residual_inout[r_hi * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_hi * N + out_c0]) + c0[2] * scale_factor);
        if (r_hi < M && out_c1 < N) residual_inout[r_hi * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_hi * N + out_c1]) + c0[3] * scale_factor);

        if (r_lo < M && out_c2 < N) residual_inout[r_lo * N + out_c2] = __float2bfloat16(__bfloat162float(residual_inout[r_lo * N + out_c2]) + c1[0] * scale_factor);
        if (r_lo < M && out_c3 < N) residual_inout[r_lo * N + out_c3] = __float2bfloat16(__bfloat162float(residual_inout[r_lo * N + out_c3]) + c1[1] * scale_factor);
        if (r_hi < M && out_c2 < N) residual_inout[r_hi * N + out_c2] = __float2bfloat16(__bfloat162float(residual_inout[r_hi * N + out_c2]) + c1[2] * scale_factor);
        if (r_hi < M && out_c3 < N) residual_inout[r_hi * N + out_c3] = __float2bfloat16(__bfloat162float(residual_inout[r_hi * N + out_c3]) + c1[3] * scale_factor);
    }
}



// -----------------------------------------------------------------------------
// BENCHMARKING HARNESS
// -----------------------------------------------------------------------------
void benchmark_all_kernels() {
    printf("======================================================================\n");
    printf("BENCHMARKING B=32 DUAL-HMMA KERNELS & 36-SM OUT_PROJ ON sm_89 (AD106)\n");
    printf("======================================================================\n");

    int device_id = 0;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id));
    printf("Device: %s | SMs: %d | Peak GDDR6 BW: 256.0 GB/s\n\n", prop.name, prop.multiProcessorCount);

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // -------------------------------------------------------------------------
    // TEST 1: Task 2 - Output Projection Under-Occupancy Fix (B=16, 4096, 4096)
    // Direct Head-to-Head Comparison: Baseline 32 blocks vs New 64 blocks
    // -------------------------------------------------------------------------
    {
        int M = 16, K = 4096, N = 4096;
        size_t a_bytes = M * K * sizeof(__nv_bfloat16);
        size_t w_matrix_bytes = (size_t)(K / 64) * ((N + 127) / 128) * 256 * sizeof(uint4); // 8.0 MB
        size_t res_bytes = M * N * sizeof(__nv_bfloat16); // 128 KB

        // 12 rotating buffers = 96 MB > 32 MB L2 cache (guarantees cold DRAM on every iter!)
        const int num_pools = 12;
        uint4** d_W_pool = (uint4**)malloc(num_pools * sizeof(uint4*));
        for (int i = 0; i < num_pools; ++i) {
            CHECK_CUDA(cudaMalloc(&d_W_pool[i], w_matrix_bytes));
            CHECK_CUDA(cudaMemset(d_W_pool[i], 0x12 + i, w_matrix_bytes));
        }

        __nv_bfloat16 *d_A, *d_res;
        CHECK_CUDA(cudaMalloc(&d_A, a_bytes));
        CHECK_CUDA(cudaMalloc(&d_res, res_bytes));
        CHECK_CUDA(cudaMemset(d_A, 0x3F, a_bytes));
        CHECK_CUDA(cudaMemset(d_res, 0x38, res_bytes));

        int iters = 120;

        // 1. Baseline 32-block launch (SplitK=1, 32 blocks, 4 SMs idle)
        for (int i = 0; i < 12; ++i) {
            w4a16_gemm_b16_baseline_32blk_kernel<<<32, 256>>>(d_A, d_W_pool[i % num_pools], d_res, M, K, N);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaEventRecord(start));
        for (int i = 0; i < iters; ++i) {
            w4a16_gemm_b16_baseline_32blk_kernel<<<32, 256>>>(d_A, d_W_pool[i % num_pools], d_res, M, K, N);
        }
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float ms_base = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_base, start, stop));
        float avg_ms_base = ms_base / iters;
        double dram_bytes = w_matrix_bytes + a_bytes + 2 * res_bytes;
        double bw_base = dram_bytes / (avg_ms_base * 1e-3) / 1e9;
        double tflops_base = (2.0 * M * N * K) / (avg_ms_base * 1e-3) / 1e12;

        // 2. New 64-block launch (N_TILE=64, 64 blocks, all 36 SMs 100% occupied!)
        for (int i = 0; i < 12; ++i) {
            w4a16_gemm_b16_out_proj_kernel<<<64, 256>>>(d_A, d_W_pool[i % num_pools], nullptr, nullptr, nullptr, nullptr, d_res, M, K, N);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaEventRecord(start));
        for (int i = 0; i < iters; ++i) {
            w4a16_gemm_b16_out_proj_kernel<<<64, 256>>>(d_A, d_W_pool[i % num_pools], nullptr, nullptr, nullptr, nullptr, d_res, M, K, N);
        }
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float ms_opt = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_opt, start, stop));
        float avg_ms_opt = ms_opt / iters;
        double bw_opt = dram_bytes / (avg_ms_opt * 1e-3) / 1e9;
        double tflops_opt = (2.0 * M * N * K) / (avg_ms_opt * 1e-3) / 1e12;

        printf("----------------------------------------------------------------------\n");
        printf("[Task 2] Output Projection Head-to-Head Comparison (B=16, 4096, 4096):\n");
        printf("  [A] Baseline 32-Block (128 cols, SplitK=1, 4 SMs Idle):\n");
        printf("      Grid:            32 blocks (88.9%% SM occupancy, 4 idle SMs)\n");
        printf("      Cold DRAM Lat:   %.4f ms (%.1f us)\n", avg_ms_base, avg_ms_base * 1e3);
        printf("      Cold DRAM BW:    %.2f GB/s (%.1f%% of 256 GB/s Peak)\n", bw_base, (bw_base / 256.0) * 100.0);
        printf("      Compute Rate:    %.2f TFLOPs\n", tflops_base);
        printf("\n");
        printf("  [B] New 64-Block Out Proj (64 cols, Fused Residual Add, 36 SMs Saturated):\n");
        printf("      Grid:            64 blocks (100%% SM occupancy, 0 idle SMs)\n");
        printf("      Cold DRAM Lat:   %.4f ms (%.1f us)\n", avg_ms_opt, avg_ms_opt * 1e3);
        printf("      Cold DRAM BW:    %.2f GB/s (%.1f%% of 256 GB/s Peak)\n", bw_opt, (bw_opt / 256.0) * 100.0);
        printf("      Compute Rate:    %.2f TFLOPs\n", tflops_opt);
        printf("      Speedup Factor:  %.2fx faster!\n", avg_ms_base / avg_ms_opt);
        printf("      Residual Add:    Fused In-Place into d_hidden_states in registers!\n");
        printf("----------------------------------------------------------------------\n\n");

        CHECK_CUDA(cudaFree(d_A));
        CHECK_CUDA(cudaFree(d_res));
        for (int i = 0; i < num_pools; ++i) CHECK_CUDA(cudaFree(d_W_pool[i]));
        free(d_W_pool);
    }

    // -------------------------------------------------------------------------
    // TEST 2: Task 3 - B=32 Compile-Time Specialized Dual-HMMA Kernel
    // Tested on Out Proj [4096, 4096], Gate+Up [4096, 24576], Down [12288, 4096]
    // -------------------------------------------------------------------------
    {
        int M = 32;
        struct Shape { int K; int N; const char* desc; int split_k; };
        Shape shapes[] = {
            {4096, 4096, "Output Projection", 1},
            {4096, 12288, "QKV Projection", 1},
            {4096, 24576, "Gate+Up FFN Projection", 1},
            {12288, 4096, "Down FFN Projection", 2}
        };

        for (const auto& s : shapes) {
            int K = s.K, N = s.N;
            size_t a_bytes = M * K * sizeof(__nv_bfloat16);
            size_t w_matrix_bytes = (size_t)(K / 64) * ((N + 127) / 128) * 256 * sizeof(uint4);
            size_t c_bytes = M * N * sizeof(__nv_bfloat16);
            size_t c_accum_bytes = M * N * sizeof(float);

            // Cold rotating pool > 64 MB
            int num_pools = (80 * 1024 * 1024) / w_matrix_bytes + 2;
            if (num_pools < 4) num_pools = 4;
            uint4** d_W_pool = (uint4**)malloc(num_pools * sizeof(uint4*));
            for (int i = 0; i < num_pools; ++i) {
                CHECK_CUDA(cudaMalloc(&d_W_pool[i], w_matrix_bytes));
                CHECK_CUDA(cudaMemset(d_W_pool[i], 0x12 + i, w_matrix_bytes));
            }

            __nv_bfloat16 *d_A, *d_C;
            float *d_C_accum;
            CHECK_CUDA(cudaMalloc(&d_A, a_bytes));
            CHECK_CUDA(cudaMalloc(&d_C, c_bytes));
            CHECK_CUDA(cudaMalloc(&d_C_accum, c_accum_bytes));
            CHECK_CUDA(cudaMemset(d_A, 0x3F, a_bytes));
            CHECK_CUDA(cudaMemset(d_C, 0, c_bytes));
            CHECK_CUDA(cudaMemset(d_C_accum, 0, c_accum_bytes));

            int n_tiles_64 = (N + 63) / 64;
            int total_blocks = n_tiles_64 * s.split_k;
            int iters = 80;

            // Warmup
            for (int i = 0; i < 4; ++i) {
                w4a16_gemm_b32_engine_kernel<<<total_blocks, 256>>>(
                    d_A, d_W_pool[i % num_pools], nullptr, nullptr, nullptr, d_C, nullptr, M, K, N, s.split_k);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            CHECK_CUDA(cudaEventRecord(start));
            for (int i = 0; i < iters; ++i) {
                w4a16_gemm_b32_engine_kernel<<<total_blocks, 256>>>(
                    d_A, d_W_pool[i % num_pools], nullptr, nullptr, nullptr, d_C, nullptr, M, K, N, s.split_k);
            }
            CHECK_CUDA(cudaEventRecord(stop));
            CHECK_CUDA(cudaEventSynchronize(stop));

            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
            float avg_ms = ms / iters;
            double dram_bytes = w_matrix_bytes + a_bytes + c_bytes;
            double bw = dram_bytes / (avg_ms * 1e-3) / 1e9;
            double tflops = (2.0 * M * N * K) / (avg_ms * 1e-3) / 1e12;

            printf("[Task 3] w4a16_gemm_b32_engine_kernel: %s (M=32, K=%d, N=%d):\n", s.desc, K, N);
            printf("  Grid:              %d blocks x 256 threads (N_TILE=64, SplitK=%d)\n", total_blocks, s.split_k);
            printf("  Average Latency:   %.4f ms (%.1f us)\n", avg_ms, avg_ms * 1e3);
            printf("  DRAM Throughput:   %.2f GB/s (%.1f%% of 256 GB/s Peak)\n", bw, (bw / 256.0) * 100.0);
            printf("  Compute Rate:      %.2f TFLOPs\n\n", tflops);

            CHECK_CUDA(cudaFree(d_A));
            CHECK_CUDA(cudaFree(d_C));
            CHECK_CUDA(cudaFree(d_C_accum));
            for (int i = 0; i < num_pools; ++i) CHECK_CUDA(cudaFree(d_W_pool[i]));
            free(d_W_pool);
        }
    }

    // -------------------------------------------------------------------------
    // TEST 3: Task 4 - B=32 LM Head Persistent Argmax Kernel (388 blocks)
    // -------------------------------------------------------------------------
    {
        int M = 32, K = 4096, N = 248320;
        int num_blocks = 388;
        size_t a_bytes = M * K * sizeof(__nv_bfloat16);
        size_t w_bytes = (size_t)(K / 64) * ((N + 127) / 128) * 256 * sizeof(uint4); // 485 MB INT4
        size_t cands_bytes = (size_t)M * num_blocks * sizeof(ArgmaxCandidate); // 99.3 KB
        size_t tokens_out_bytes = M * sizeof(int32_t);

        __nv_bfloat16 *d_A;
        uint4 *d_W;
        ArgmaxCandidate *d_cands;
        int32_t *d_tokens;

        CHECK_CUDA(cudaMalloc(&d_A, a_bytes));
        CHECK_CUDA(cudaMalloc(&d_W, w_bytes));
        CHECK_CUDA(cudaMalloc(&d_cands, cands_bytes));
        CHECK_CUDA(cudaMalloc(&d_tokens, tokens_out_bytes));

        CHECK_CUDA(cudaMemset(d_A, 0x3F, a_bytes));
        CHECK_CUDA(cudaMemset(d_W, 0x12, w_bytes));
        CHECK_CUDA(cudaMemset(d_cands, 0, cands_bytes));

        int iters = 20;

        // Warmup
        for (int i = 0; i < 5; ++i) {
            w4a16_lm_head_b32_tile_argmax_kernel<<<num_blocks, 256>>>(
                d_A, d_W, nullptr, nullptr, d_cands, M, K, N, num_blocks);
            final_argmax_reduction_b32_kernel<<<M, 256>>>(d_cands, d_tokens, num_blocks);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaEventRecord(start));
        for (int i = 0; i < iters; ++i) {
            w4a16_lm_head_b32_tile_argmax_kernel<<<num_blocks, 256>>>(
                d_A, d_W, nullptr, nullptr, d_cands, M, K, N, num_blocks);
            final_argmax_reduction_b32_kernel<<<M, 256>>>(d_cands, d_tokens, num_blocks);
        }
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        float avg_ms = ms / iters;
        double dram_bytes = w_bytes + a_bytes + cands_bytes;
        double bw = dram_bytes / (avg_ms * 1e-3) / 1e9;
        double tflops = (2.0 * M * N * K) / (avg_ms * 1e-3) / 1e12;

        printf("----------------------------------------------------------------------\n");
        printf("[Task 4] w4a16_lm_head_b32_tile_argmax_kernel (M=32, K=4096, N=248320):\n");
        printf("  Grid:              %d persistent blocks x 256 threads\n", num_blocks);
        printf("  L2 Candidate Data: %.1f KB (32 x 388 candidate pairs)\n", cands_bytes / 1024.0);
        printf("  Average Latency:   %.4f ms (Total GEMM + Argmax + Reduction)\n", avg_ms);
        printf("  Cold DRAM BW:      %.2f GB/s (%.1f%% of 256 GB/s Peak)\n", bw, (bw / 256.0) * 100.0);
        printf("  Compute Rate:      %.2f TFLOPs\n", tflops);
        printf("----------------------------------------------------------------------\n\n");

        CHECK_CUDA(cudaFree(d_A));
        CHECK_CUDA(cudaFree(d_W));
        CHECK_CUDA(cudaFree(d_cands));
        CHECK_CUDA(cudaFree(d_tokens));
    }

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    printf("======================================================================\n");
    printf("ALL BENCHMARKS EXECUTED SUCCESSFULLY!\n");
    printf("======================================================================\n");
}

int main() {
    benchmark_all_kernels();
    return 0;
}
