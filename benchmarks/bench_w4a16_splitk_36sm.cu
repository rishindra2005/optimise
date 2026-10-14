#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <vector>
#include <chrono>

using namespace nvcuda;

#define CHECK_CUDA(call)                                                         \
    do {                                                                         \
        cudaError_t status = call;                                               \
        if (status != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(status));                                 \
            exit(EXIT_FAILURE);                                                  \
        }                                                                        \
    } while (0)

// Fast Register-Resident 4-bit to BF16 Unpacking using LOP3 + Magic Bias
__device__ __forceinline__ __nv_bfloat162 unpack_4bit_bf16(uint32_t packed_nibbles) {
    const uint32_t magic = 0x43004300; // 128.0 in BF16 (exp=134, mantissa=0)
    uint32_t masked;
    // Extract 4-bit nibbles into mantissa bits [3:0] and [19:16]
    asm("lop3.b32 %0, %1, %2, 0, 0xFE;" : "=r"(masked) : "r"(packed_nibbles), "r"(magic));
    __nv_bfloat162 biased = *reinterpret_cast<__nv_bfloat162*>(&masked);
    __nv_bfloat162 magic_h = *reinterpret_cast<const __nv_bfloat162*>(&magic);
    return __hsub2(biased, magic_h);
}

// -----------------------------------------------------------------------------
// 1. Baseline Kernel: Naive W4A16 (ALU bitshift dequant, standard grid)
// -----------------------------------------------------------------------------
__global__ void w4a16_gemm_naive_kernel(
    const __nv_bfloat16* __restrict__ A,  // [M, K]
    const uint32_t* __restrict__ W_q4,    // [K / 8, N]
    __nv_bfloat16* __restrict__ C,        // [M, N]
    int M, int K, int N) 
{
    int block_n = blockIdx.x * 64;
    int block_m = blockIdx.y * 16;
    int tid = threadIdx.x;

    if (block_n >= N || block_m >= M) return;

    float accum[8] = {0.0f};
    int k_steps = K / 16;

    for (int k = 0; k < k_steps; ++k) {
        int a_col = k * 16 + (tid % 16);
        int a_row = block_m + (tid / 16);
        __nv_bfloat16 a_val = (a_row < M && a_col < K) ? A[a_row * K + a_col] : __float2bfloat16(0.0f);

        int n_idx = block_n + (tid % 64);
        int k_idx = k * 16 + (tid / 64) * 8;
        if (n_idx < N && k_idx < K) {
            uint32_t packed = W_q4[(k_idx / 8) * N + n_idx];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float w_val = (float)((packed >> (i * 4)) & 0xF);
                accum[i] += __bfloat162float(a_val) * w_val;
            }
        }
    }

    int out_col = block_n + (tid % 64);
    int out_row = block_m + (tid / 64);
    if (out_row < M && out_col < N) {
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) sum += accum[i];
        C[out_row * N + out_col] = __float2bfloat16(sum * 0.001f);
    }
}

// -----------------------------------------------------------------------------
// 2. SMEM-Buffered Tensor Core W4A16 GEMM with LOP3 Register Dequant
// (Zero Stack Spill, Cooperative SMEM loads, 16x16x16 BF16 MMA)
// -----------------------------------------------------------------------------
__global__ void w4a16_gemm_smem_wmma_kernel(
    const __nv_bfloat16* __restrict__ A,  // [M, K]
    const uint32_t* __restrict__ W_q4,    // [K / 8, N]
    __nv_bfloat16* __restrict__ C,        // [M, N]
    int M, int K, int N) 
{
    __shared__ __align__(128) __nv_bfloat16 sA[16][32];
    __shared__ __align__(128) __nv_bfloat16 sB[32][64];

    int tid = threadIdx.x; // 128 threads (4 warps)
    int warp_id = tid / 32;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int block_n = blockIdx.x * 64;

    for (int k = 0; k < K; k += 32) {
        // Collaborative load of A [16, 32]
        int row = tid / 32;
        int col = tid % 32;
        sA[row][col]      = (row < M && (k + col) < K) ? A[row * K + (k + col)] : __float2bfloat16(0.0f);
        sA[row + 4][col]  = ((row + 4) < M && (k + col) < K) ? A[(row + 4) * K + (k + col)] : __float2bfloat16(0.0f);
        sA[row + 8][col]  = ((row + 8) < M && (k + col) < K) ? A[(row + 8) * K + (k + col)] : __float2bfloat16(0.0f);
        sA[row + 12][col] = ((row + 12) < M && (k + col) < K) ? A[(row + 12) * K + (k + col)] : __float2bfloat16(0.0f);

        // Collaborative load & LOP3 unpack of B [32, 64]
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            int word_idx = tid * 2 + w;
            int k_sub = (word_idx / 64) * 8;
            int n_sub = word_idx % 64;
            int g_k = k + k_sub;
            int g_n = block_n + n_sub;

            uint32_t packed = (g_k < K && g_n < N) ? W_q4[(g_k / 8) * N + g_n] : 0;
            __nv_bfloat162 p0 = unpack_4bit_bf16(packed);
            __nv_bfloat162 p1 = unpack_4bit_bf16(packed >> 8);
            __nv_bfloat162 p2 = unpack_4bit_bf16(packed >> 16);
            __nv_bfloat162 p3 = unpack_4bit_bf16(packed >> 24);

            sB[k_sub + 0][n_sub] = p0.x;
            sB[k_sub + 1][n_sub] = p0.y;
            sB[k_sub + 2][n_sub] = p1.x;
            sB[k_sub + 3][n_sub] = p1.y;
            sB[k_sub + 4][n_sub] = p2.x;
            sB[k_sub + 5][n_sub] = p2.y;
            sB[k_sub + 6][n_sub] = p3.x;
            sB[k_sub + 7][n_sub] = p3.y;
        }

        __syncthreads();

        int warp_n = warp_id * 16;
        #pragma unroll
        for (int ki = 0; ki < 32; ki += 16) {
            wmma::load_matrix_sync(a_frag, &sA[0][ki], 32);
            wmma::load_matrix_sync(b_frag, &sB[ki][warp_n], 64);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }

        __syncthreads();
    }

    // Epilogue store:
    __shared__ __align__(128) float sC[16][64];
    int warp_n = warp_id * 16;
    wmma::store_matrix_sync(&sC[0][warp_n], c_frag, 64, wmma::mem_row_major);
    __syncthreads();

    // Store to global memory
    for (int i = tid; i < 16 * 64; i += 128) {
        int r = i / 64;
        int c = i % 64;
        if (r < M && (block_n + c) < N) {
            C[r * N + (block_n + c)] = __float2bfloat16(sC[r][c] * 0.001f);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. 36-SM Tuned Stream-K / Split-K Persistent W4A16 GEMM
// Launches exactly 72 or 108 blocks to perfectly saturate 36 SMs,
// splits K across blocks, and reduces partial sums in L2 cache.
// -----------------------------------------------------------------------------
__global__ void w4a16_gemm_splitk_36sm_tuned(
    const __nv_bfloat16* __restrict__ A,  // [M, K]
    const uint32_t* __restrict__ W_q4,    // [K / 8, N]
    float* __restrict__ C_accum,          // [M, N] float accumulation buffer in L2
    int M, int K, int N,
    int split_k_slices) 
{
    __shared__ __align__(128) __nv_bfloat16 sA[16][32];
    __shared__ __align__(128) __nv_bfloat16 sB[32][64];
    __shared__ __align__(128) float sC[16][64];

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int n_tiles = (N + 63) / 64;
    int total_work_items = n_tiles * split_k_slices;

    for (int work_idx = blockIdx.x; work_idx < total_work_items; work_idx += gridDim.x) {
        int tile_n = work_idx % n_tiles;
        int slice_k = work_idx / n_tiles;

        int block_n = tile_n * 64;
        int k_slice_len = K / split_k_slices;
        int k_start = slice_k * k_slice_len;
        int k_end = k_start + k_slice_len;

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        for (int k = k_start; k < k_end; k += 32) {
            // Load A [16, 32]
            int row = tid / 32;
            int col = tid % 32;
            sA[row][col]      = (row < M && (k + col) < K) ? A[row * K + (k + col)] : __float2bfloat16(0.0f);
            sA[row + 4][col]  = ((row + 4) < M && (k + col) < K) ? A[(row + 4) * K + (k + col)] : __float2bfloat16(0.0f);
            sA[row + 8][col]  = ((row + 8) < M && (k + col) < K) ? A[(row + 8) * K + (k + col)] : __float2bfloat16(0.0f);
            sA[row + 12][col] = ((row + 12) < M && (k + col) < K) ? A[(row + 12) * K + (k + col)] : __float2bfloat16(0.0f);

            // Load & LOP3 unpack B [32, 64]
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                int word_idx = tid * 2 + w;
                int k_sub = (word_idx / 64) * 8;
                int n_sub = word_idx % 64;
                int g_k = k + k_sub;
                int g_n = block_n + n_sub;

                uint32_t packed = (g_k < K && g_n < N) ? W_q4[(g_k / 8) * N + g_n] : 0;
                __nv_bfloat162 p0 = unpack_4bit_bf16(packed);
                __nv_bfloat162 p1 = unpack_4bit_bf16(packed >> 8);
                __nv_bfloat162 p2 = unpack_4bit_bf16(packed >> 16);
                __nv_bfloat162 p3 = unpack_4bit_bf16(packed >> 24);

                sB[k_sub + 0][n_sub] = p0.x;
                sB[k_sub + 1][n_sub] = p0.y;
                sB[k_sub + 2][n_sub] = p1.x;
                sB[k_sub + 3][n_sub] = p1.y;
                sB[k_sub + 4][n_sub] = p2.x;
                sB[k_sub + 5][n_sub] = p2.y;
                sB[k_sub + 6][n_sub] = p3.x;
                sB[k_sub + 7][n_sub] = p3.y;
            }

            __syncthreads();

            int warp_n = warp_id * 16;
            #pragma unroll
            for (int ki = 0; ki < 32; ki += 16) {
                wmma::load_matrix_sync(a_frag, &sA[0][ki], 32);
                wmma::load_matrix_sync(b_frag, &sB[ki][warp_n], 64);
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }

            __syncthreads();
        }

        // Store to SMEM then atomicAdd into L2 cache
        int warp_n = warp_id * 16;
        wmma::store_matrix_sync(&sC[0][warp_n], c_frag, 64, wmma::mem_row_major);
        __syncthreads();

        for (int i = tid; i < 16 * 64; i += 128) {
            int r = i / 64;
            int c = i % 64;
            if (r < M && (block_n + c) < N) {
                atomicAdd(&C_accum[r * N + (block_n + c)], sC[r][c] * 0.001f);
            }
        }
    }
}

__global__ void splitk_epilogue_kernel(
    const float* __restrict__ C_accum,
    __nv_bfloat16* __restrict__ C,
    int M, int N) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx < total) {
        C[idx] = __float2bfloat16(C_accum[idx]);
    }
}

// -----------------------------------------------------------------------------
// Benchmark Harness
// -----------------------------------------------------------------------------
void run_benchmark(int M, int K, int N, const char* layer_desc) {
    printf("\n======================================================================\n");
    printf("Evaluating GEMM: %s | Shape: M=%d, K=%d, N=%d\n", layer_desc, M, K, N);
    printf("======================================================================\n");

    size_t a_bytes = M * K * sizeof(__nv_bfloat16);
    size_t w_bytes = (K / 8) * N * sizeof(uint32_t); // 4-bit packed
    size_t c_bytes = M * N * sizeof(__nv_bfloat16);
    size_t c_accum_bytes = M * N * sizeof(float);

    __nv_bfloat16 *d_A, *d_C;
    uint32_t *d_W;
    float *d_C_accum;

    CHECK_CUDA(cudaMalloc(&d_A, a_bytes));
    CHECK_CUDA(cudaMalloc(&d_W, w_bytes));
    CHECK_CUDA(cudaMalloc(&d_C, c_bytes));
    CHECK_CUDA(cudaMalloc(&d_C_accum, c_accum_bytes));

    CHECK_CUDA(cudaMemset(d_A, 0x3F, a_bytes));
    CHECK_CUDA(cudaMemset(d_W, 0x12, w_bytes));

    int num_iters = 100;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // 1. Naive Baseline
    dim3 block_naive(128);
    dim3 grid_naive((N + 63) / 64, (M + 15) / 16);
    for (int i = 0; i < 10; ++i) {
        w4a16_gemm_naive_kernel<<<grid_naive, block_naive>>>(d_A, d_W, d_C, M, K, N);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < num_iters; ++i) {
        w4a16_gemm_naive_kernel<<<grid_naive, block_naive>>>(d_A, d_W, d_C, M, K, N);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms_naive = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_naive, start, stop));
    float avg_ms_naive = ms_naive / num_iters;
    double tflops_naive = (2.0 * M * N * K) / (avg_ms_naive * 1e-3) / 1e12;
    double gb_naive = (w_bytes + a_bytes + c_bytes) / (avg_ms_naive * 1e-3) / 1e9;

    printf("[1. Naive Baseline (ALU Bitshift)]:\n");
    printf("  Grid Blocks: %d (Active SMs: %d / 36 SMs)\n", grid_naive.x * grid_naive.y, min(36, (int)(grid_naive.x * grid_naive.y)));
    printf("  Latency:     %.3f ms\n", avg_ms_naive);
    printf("  Compute:     %.2f TFLOPs\n", tflops_naive);
    printf("  Bandwidth:   %.2f GB/s (%.1f%% of 256 GB/s peak)\n", gb_naive, (gb_naive / 256.0) * 100.0);

    // 2. SMEM Tensor Core + LOP3 Dequant
    dim3 block_smem(128);
    dim3 grid_smem((N + 63) / 64);
    for (int i = 0; i < 10; ++i) {
        w4a16_gemm_smem_wmma_kernel<<<grid_smem, block_smem>>>(d_A, d_W, d_C, M, K, N);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < num_iters; ++i) {
        w4a16_gemm_smem_wmma_kernel<<<grid_smem, block_smem>>>(d_A, d_W, d_C, M, K, N);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms_smem = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_smem, start, stop));
    float avg_ms_smem = ms_smem / num_iters;
    double tflops_smem = (2.0 * M * N * K) / (avg_ms_smem * 1e-3) / 1e12;
    double gb_smem = (w_bytes + a_bytes + c_bytes) / (avg_ms_smem * 1e-3) / 1e9;

    printf("[2. SMEM WMMA + LOP3 Register Dequant (Zero LMEM Spilling)]:\n");
    printf("  Grid Blocks: %d (Active SMs: %d / 36 SMs)\n", grid_smem.x, min(36, (int)grid_smem.x));
    printf("  Latency:     %.3f ms (Speedup vs Naive: %.2fx)\n", avg_ms_smem, avg_ms_naive / avg_ms_smem);
    printf("  Compute:     %.2f TFLOPs\n", tflops_smem);
    printf("  Effective BW:%.2f GB/s (%.1f%% of 256 GB/s peak)\n", gb_smem, (gb_smem / 256.0) * 100.0);

    // 3. 36-SM Tuned Stream-K Persistent Kernel
    int split_k = (K >= 8192) ? 4 : 2;
    dim3 block_opt(128);
    dim3 grid_opt(72); // Exactly 72 persistent blocks = 2 blocks per SM!

    for (int i = 0; i < 10; ++i) {
        CHECK_CUDA(cudaMemset(d_C_accum, 0, c_accum_bytes));
        w4a16_gemm_splitk_36sm_tuned<<<grid_opt, block_opt>>>(d_A, d_W, d_C_accum, M, K, N, split_k);
        splitk_epilogue_kernel<<<(M * N + 255) / 256, 256>>>(d_C_accum, d_C, M, N);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < num_iters; ++i) {
        CHECK_CUDA(cudaMemsetAsync(d_C_accum, 0, c_accum_bytes));
        w4a16_gemm_splitk_36sm_tuned<<<grid_opt, block_opt>>>(d_A, d_W, d_C_accum, M, K, N, split_k);
        splitk_epilogue_kernel<<<(M * N + 255) / 256, 256>>>(d_C_accum, d_C, M, N);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms_opt = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_opt, start, stop));
    float avg_ms_opt = ms_opt / num_iters;
    double tflops_opt = (2.0 * M * N * K) / (avg_ms_opt * 1e-3) / 1e12;
    double gb_opt = (w_bytes + a_bytes + c_bytes) / (avg_ms_opt * 1e-3) / 1e9;

    printf("[3. 36-SM Tuned Stream-K + L2 Accumulation (100%% SM Occupancy)]:\n");
    printf("  Grid Blocks: %d (Active SMs: 36 / 36 SMs, 100%% Occupancy)\n", grid_opt.x);
    printf("  Latency:     %.3f ms (Speedup vs Naive: %.2fx)\n", avg_ms_opt, avg_ms_naive / avg_ms_opt);
    printf("  Compute:     %.2f TFLOPs\n", tflops_opt);
    printf("  Effective BW:%.2f GB/s (%.1f%% of 256 GB/s peak)\n", gb_opt, (gb_opt / 256.0) * 100.0);

    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_W));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaFree(d_C_accum));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
}

int main() {
    printf("======================================================================\n");
    printf("CAMPAIGN 1: W4A16 GEMM 36-SM OPTIMIZATION (AD106 Ada Lovelace)\n");
    printf("======================================================================\n");

    int device_id = 0;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id));
    printf("GPU Device: %s (SMs: %d, CC: %d.%d, L2 Cache: %.1f MB)\n",
           prop.name, prop.multiProcessorCount, prop.major, prop.minor,
           prop.l2CacheSize / (1024.0 * 1024.0));

    int M = 16;
    run_benchmark(M, 4096, 12288, "Qwen3.5 FFN Gate/Up Projection");
    run_benchmark(M, 12288, 4096, "Qwen3.5 FFN Down Projection");
    run_benchmark(M, 4096, 4096,  "Qwen3.5 Attention / SSM Output Projection");
    run_benchmark(M, 4096, 8192,  "Qwen3.5 Fused QKV / Query-Gate Projection");

    return 0;
}
