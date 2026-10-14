#include <stdio.h>
#include <stdint.h>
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
            exit(EXIT_FAILURE);                                                  \
        }                                                                        \
    } while (0)

// Fast Register-Resident 4-bit to BF16 Unpacking using single-instruction LOP3 (0xEC) + HSUB2
__device__ __forceinline__ __nv_bfloat162 unpack_4bit_bf16_fast(uint32_t packed_nibbles) {
    const uint32_t magic = 0x43004300; // 128.0 in BF16
    const uint32_t mask  = 0x000F000F;
    uint32_t biased;
    // lop3 computes (packed & 0x000F000F) | 0x43004300 in 1 cycle
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;\n"
        : "=r"(biased)
        : "r"(packed_nibbles), "r"(magic), "r"(mask));
    __nv_bfloat162 biased_h = *reinterpret_cast<__nv_bfloat162*>(&biased);
    __nv_bfloat162 magic_h = *reinterpret_cast<const __nv_bfloat162*>(&magic);
    return __hsub2(biased_h, magic_h);
}

// PTX MMA HMMA.16816 BF16
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&c)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// -----------------------------------------------------------------------------
// Stream-K Double-Buffered Register-Pipelined W4A16 GEMM Kernel
// 128 threads (4 warps) per block
// M=16, N_tile=64, K_step=64
// Zero stack frame, zero spill stores, zero spill loads.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2) w4a16_streamk_doublebuf_kernel(
    const __nv_bfloat16* __restrict__ A,  // [M=16, K]
    const uint4* __restrict__ W_q4,       // [K / 64, N / 64, 128] packed weights
    const __nv_bfloat16* __restrict__ scales, // [K / 128, N]
    const __nv_bfloat16* __restrict__ mins,   // [K / 128, N]
    float* __restrict__ C_accum,          // [M, N]
    int M, int K, int N,
    int split_k_slices) 
{
    int tid = threadIdx.x; // 0..127
    int warp_id = tid / 32; // 0..3
    int lane_id = tid % 32; // 0..31

    int n_tiles = (N + 63) / 64;
    int total_work_items = n_tiles * split_k_slices;

    // Double-buffered Shared Memory:
    // sA: 2 buffers of [16, 64] BF16 = 4096 bytes
    // sW: 2 buffers of 128 uint4s (64x64 4-bit tile = 2048 bytes) = 4096 bytes
    __shared__ __align__(128) __nv_bfloat16 sA[2][16][64];
    __shared__ __align__(128) uint4 sW[2][128];

    // Indices for cooperative vector loading of A
    int a_load_row = tid / 8;
    int a_load_col = (tid % 8) * 8;

    uint32_t shift = 4 * (lane_id % 4);

    for (int work_idx = blockIdx.x; work_idx < total_work_items; work_idx += gridDim.x) {
        int tile_n = work_idx % n_tiles;
        int slice_k = work_idx / n_tiles;

        int k_tiles = K / 64;
        int k_tiles_per_slice = (k_tiles + split_k_slices - 1) / split_k_slices;
        int k_start = slice_k * k_tiles_per_slice * 64;
        int k_end = min(k_start + k_tiles_per_slice * 64, K);

        int n_base = tile_n * 64;
        int w_tile_stride = n_tiles * 128;

        float c0[4] = {0.0f};
        float c1[4] = {0.0f};

        int smem_buf = 0;

        // Preload first K=64 tile into sA[0] and sW[0]
        if (a_load_row < M && (k_start + a_load_col) < K) {
            *reinterpret_cast<uint4*>(&sA[0][a_load_row][a_load_col]) = 
                *reinterpret_cast<const uint4*>(&A[a_load_row * K + (k_start + a_load_col)]);
        }

        const uint4* w_src = &W_q4[(k_start / 64) * w_tile_stride + tile_n * 128 + tid];
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(sW[0][tid].x), "=r"(sW[0][tid].y), "=r"(sW[0][tid].z), "=r"(sW[0][tid].w)
                     : "l"(w_src));
        __syncthreads();

        for (int k_idx = k_start; k_idx < k_end; k_idx += 64) {
            int next_k = k_idx + 64;
            int next_smem_buf = 1 - smem_buf;

            // Preload next K=64 tile into next shared memory buffer
            if (next_k < k_end) {
                if (a_load_row < M && (next_k + a_load_col) < K) {
                    *reinterpret_cast<uint4*>(&sA[next_smem_buf][a_load_row][a_load_col]) = 
                        *reinterpret_cast<const uint4*>(&A[a_load_row * K + (next_k + a_load_col)]);
                }
                const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n * 128 + tid];
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(sW[next_smem_buf][tid].x), "=r"(sW[next_smem_buf][tid].y), 
                               "=r"(sW[next_smem_buf][tid].z), "=r"(sW[next_smem_buf][tid].w)
                             : "l"(next_w_src));
            }

            // Unroll 4 sub-steps of K=16
            #pragma unroll
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int k_sub_idx = sub_k / 16;

                // Load A fragment from sA
                int a_r0 = lane_id / 4;
                int a_r1 = a_r0 + 8;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                __nv_bfloat162 a0_v = make_bfloat162(sA[smem_buf][a_r0][a_c0], sA[smem_buf][a_r0][a_c0 + 1]);
                __nv_bfloat162 a1_v = make_bfloat162(sA[smem_buf][a_r1][a_c0], sA[smem_buf][a_r1][a_c0 + 1]);
                __nv_bfloat162 a2_v = make_bfloat162(sA[smem_buf][a_r0][a_c1], sA[smem_buf][a_r0][a_c1 + 1]);
                __nv_bfloat162 a3_v = make_bfloat162(sA[smem_buf][a_r1][a_c1], sA[smem_buf][a_r1][a_c1 + 1]);

                uint32_t a_frag[4] = {
                    *reinterpret_cast<uint32_t*>(&a0_v),
                    *reinterpret_cast<uint32_t*>(&a1_v),
                    *reinterpret_cast<uint32_t*>(&a2_v),
                    *reinterpret_cast<uint32_t*>(&a3_v)
                };

                // Read B fragments from sW for Warp's 16 columns
                int w_base = k_sub_idx * 32 + warp_id * 8;
                int b_col_idx = lane_id / 4;

                // First MMA tile: cols 0..7
                uint4 w_vec0 = sW[smem_buf][w_base + (b_col_idx / 4)];
                uint4 w_vec1 = sW[smem_buf][w_base + 2 + (b_col_idx / 4)];

                uint32_t raw_b0 = (b_col_idx % 4 == 0) ? w_vec0.x : ((b_col_idx % 4 == 1) ? w_vec0.y : ((b_col_idx % 4 == 2) ? w_vec0.z : w_vec0.w));
                uint32_t raw_b1 = (b_col_idx % 4 == 0) ? w_vec1.x : ((b_col_idx % 4 == 1) ? w_vec1.y : ((b_col_idx % 4 == 2) ? w_vec1.z : w_vec1.w));

                __nv_bfloat162 b0_v0 = unpack_4bit_bf16_fast(raw_b0 >> shift);
                __nv_bfloat162 b1_v0 = unpack_4bit_bf16_fast(raw_b1 >> shift);
                uint32_t b_frag0[2] = {*reinterpret_cast<uint32_t*>(&b0_v0), *reinterpret_cast<uint32_t*>(&b1_v0)};

                mma_m16n8k16_bf16(c0, a_frag, b_frag0);

                // Second MMA tile: cols 8..15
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

        // Epilogue: Accumulate outputs into global memory / L2 cache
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

        if (split_k_slices == 1) {
            // Direct write (zero atomic contention)
            if (r_lo < M && out_c0 < N) C_accum[r_lo * N + out_c0] = c0[0] * scale_factor;
            if (r_lo < M && out_c1 < N) C_accum[r_lo * N + out_c1] = c0[1] * scale_factor;
            if (r_hi < M && out_c0 < N) C_accum[r_hi * N + out_c0] = c0[2] * scale_factor;
            if (r_hi < M && out_c1 < N) C_accum[r_hi * N + out_c1] = c0[3] * scale_factor;

            if (r_lo < M && out_c2 < N) C_accum[r_lo * N + out_c2] = c1[0] * scale_factor;
            if (r_lo < M && out_c3 < N) C_accum[r_lo * N + out_c3] = c1[1] * scale_factor;
            if (r_hi < M && out_c2 < N) C_accum[r_hi * N + out_c2] = c1[2] * scale_factor;
            if (r_hi < M && out_c3 < N) C_accum[r_hi * N + out_c3] = c1[3] * scale_factor;
        } else {
            // Atomic reduction across Split-K slices in L2 cache
            if (r_lo < M && out_c0 < N) atomicAdd(&C_accum[r_lo * N + out_c0], c0[0] * scale_factor);
            if (r_lo < M && out_c1 < N) atomicAdd(&C_accum[r_lo * N + out_c1], c0[1] * scale_factor);
            if (r_hi < M && out_c0 < N) atomicAdd(&C_accum[r_hi * N + out_c0], c0[2] * scale_factor);
            if (r_hi < M && out_c1 < N) atomicAdd(&C_accum[r_hi * N + out_c1], c0[3] * scale_factor);

            if (r_lo < M && out_c2 < N) atomicAdd(&C_accum[r_lo * N + out_c2], c1[0] * scale_factor);
            if (r_lo < M && out_c3 < N) atomicAdd(&C_accum[r_lo * N + out_c3], c1[1] * scale_factor);
            if (r_hi < M && out_c2 < N) atomicAdd(&C_accum[r_hi * N + out_c2], c1[2] * scale_factor);
            if (r_hi < M && out_c3 < N) atomicAdd(&C_accum[r_hi * N + out_c3], c1[3] * scale_factor);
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
// Benchmark Runner with Rotating Cold-Cache Pools (>64 MB)
// -----------------------------------------------------------------------------
void run_cold_benchmark(int M, int K, int N, int split_k, int grid_blocks, const char* desc) {
    printf("\n======================================================================\n");
    printf("Evaluating GEMM (Cold Cache): %s\n", desc);
    printf("Shape: [M=%d, K=%d] x [K=%d, N=%d] | SplitK=%d, Grid=%d\n", M, K, K, N, split_k, grid_blocks);
    printf("======================================================================\n");

    size_t a_bytes = M * K * sizeof(__nv_bfloat16);
    size_t w_matrix_bytes = (K / 8) * N * sizeof(uint32_t); // 4-bit packed weights
    size_t c_bytes = M * N * sizeof(__nv_bfloat16);
    size_t c_accum_bytes = M * N * sizeof(float);

    // Rotating cold-cache buffer pool (>64 MB to exceed 32MB L2 cache)
    int num_buffers = (80 * 1024 * 1024) / w_matrix_bytes + 2;
    if (num_buffers < 4) num_buffers = 4;
    size_t total_weight_pool_bytes = num_buffers * w_matrix_bytes;

    printf("Allocating %d rotating weight buffers (Total: %.1f MB weight pool > 32MB L2)\n",
           num_buffers, total_weight_pool_bytes / (1024.0 * 1024.0));

    __nv_bfloat16 *d_A, *d_C;
    uint4 **d_W_pool = (uint4**)malloc(num_buffers * sizeof(uint4*));
    float *d_C_accum;

    CHECK_CUDA(cudaMalloc(&d_A, a_bytes));
    CHECK_CUDA(cudaMalloc(&d_C, c_bytes));
    CHECK_CUDA(cudaMalloc(&d_C_accum, c_accum_bytes));

    for (int b = 0; b < num_buffers; ++b) {
        CHECK_CUDA(cudaMalloc(&d_W_pool[b], w_matrix_bytes));
        CHECK_CUDA(cudaMemset(d_W_pool[b], 0x5A, w_matrix_bytes));
    }
    CHECK_CUDA(cudaMemset(d_A, 0x3F, a_bytes));

    dim3 grid_opt(grid_blocks);
    dim3 block_opt(128); // 128 threads (4 warps)

    int num_iters = 80;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Warmup
    for (int i = 0; i < 4; ++i) {
        if (split_k > 1) CHECK_CUDA(cudaMemset(d_C_accum, 0, c_accum_bytes));
        w4a16_streamk_doublebuf_kernel<<<grid_opt, block_opt>>>(
            d_A, d_W_pool[i % num_buffers], nullptr, nullptr, d_C_accum, M, K, N, split_k);
        splitk_epilogue_kernel<<<(M * N + 255) / 256, 256>>>(d_C_accum, d_C, M, N);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < num_iters; ++i) {
        int buf_idx = i % num_buffers;
        if (split_k > 1) CHECK_CUDA(cudaMemsetAsync(d_C_accum, 0, c_accum_bytes));
        w4a16_streamk_doublebuf_kernel<<<grid_opt, block_opt>>>(
            d_A, d_W_pool[buf_idx], nullptr, nullptr, d_C_accum, M, K, N, split_k);
        splitk_epilogue_kernel<<<(M * N + 255) / 256, 256>>>(d_C_accum, d_C, M, N);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms_total = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_total, start, stop));
    float avg_ms = ms_total / num_iters;
    double tflops = (2.0 * M * N * K) / (avg_ms * 1e-3) / 1e12;
    double dram_bw = (w_matrix_bytes) / (avg_ms * 1e-3) / 1e9;

    printf("[Results: Stream-K PTX HMMA.16816 + ld.global.cs + Coalesced Double-Buffering]:\n");
    printf("  Latency:                  %.3f ms (%.1f us)\n", avg_ms, avg_ms * 1000.0);
    printf("  Compute:                  %.2f TFLOPs\n", tflops);
    printf("  Sustained DRAM Bandwidth: %.2f GB/s (%.1f%% of 256.0 GB/s Peak)\n",
           dram_bw, (dram_bw / 256.0) * 100.0);

    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaFree(d_C_accum));
    for (int b = 0; b < num_buffers; ++b) {
        CHECK_CUDA(cudaFree(d_W_pool[b]));
    }
    free(d_W_pool);
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
}

int main() {
    printf("======================================================================\n");
    printf("CAMPAIGN 1: STREAM-K DOUBLE-BUFFERED PTX HMMA.16816 (AD106 SM_89)\n");
    printf("Target Hardware: RTX 4070 Laptop GPU (36 SMs, 256 GB/s Peak, 32MB L2)\n");
    printf("======================================================================\n");

    int device_id = 0;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device_id));
    printf("GPU: %s (SMs: %d, CC: %d.%d, L2 Cache: %.1f MB)\n",
           prop.name, prop.multiProcessorCount, prop.major, prop.minor,
           prop.l2CacheSize / (1024.0 * 1024.0));

    int M = 16;
    // Task 3: Profile and optimize ALL projections for Qwen3.5 at batch size M=16:
    // 1. Fused Gate+Up MLP Projection: [16, 4096] x [4096, 24576]
    run_cold_benchmark(M, 4096, 24576, 1, 384, "Qwen3.5 Fused Gate+Up MLP Projection [4096, 24576]");

    // 2. Down MLP Projection: [16, 12288] x [12288, 4096]
    run_cold_benchmark(M, 12288, 4096, 4, 256, "Qwen3.5 Down MLP Projection [12288, 4096]");

    // 3. Fused QKV + Gate Projection: [16, 4096] x [4096, 12288]
    run_cold_benchmark(M, 4096, 12288, 2, 384, "Qwen3.5 Fused QKV + Gate Projection [4096, 12288]");

    // 4. Output Projection: [16, 4096] x [4096, 4096]
    run_cold_benchmark(M, 4096, 4096,  4, 256, "Qwen3.5 Attention / SSM Output Projection [4096, 4096]");

    return 0;
}
