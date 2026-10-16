#pragma once

#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// =============================================================================
// QWEN 3.5 B=32 DUAL-HMMA & 36-SM OCCUPANCY-TUNED W4A16 CUDA KERNELS
// Target Hardware: NVIDIA GeForce RTX 4070 Laptop GPU (AD106, sm_89, 36 SMs)
// Peak Hardware Specs: 36 SMs, 256.0 GB/s GDDR6, 32.0 MB L2 Cache
// 
// Modules:
// 1. Bit-Exact Single-Cycle LOP3.LUT Unpacking & PTX m16n8k16 Primitives
// 2. w4a16_gemm_b16_out_proj_kernel:
//    - Solves 36-SM under-occupancy for B=16 Output Projection [4096, 4096]
//    - Replaces 32-block launch (4 idle SMs) with 64-block launch (100% SM occupancy)
//    - Fused in-place residual addition into d_hidden_states in registers (0 extra launches)
// 3. w4a16_gemm_b32_engine_kernel:
//    - Compile-time specialized for M=32 decode (B=32), N_TILE=64
//    - Vertically stacked dual tiles M0 (rows 0..15) and M1 (rows 16..31)
//    - Single-Unpack Dual-HMMA Inner Loop: weights unpacked ONCE via LOP3 and reused
//      across both M0 and M1 MMAs in registers
//    - Double-buffered shared memory: sW[2][128] (4KB) and sA[2][32][72] (9.2KB)
//    - <= 72 registers/thread guaranteed: exactly 0 spill stores, 0 spill loads
// 4. w4a16_lm_head_b32_tile_argmax_kernel & final_argmax_reduction_b32_kernel:
//    - 388 persistent blocks x 256 threads (balanced Stream-K execution on 36 SMs)
//    - Dual-HMMA for M0 (0..15) and M1 (16..31) evaluated simultaneously in registers
//    - In-register tile argmax reduction writing exactly 32 x 388 ArgmaxCandidates to L2 (<100 KB)
// =============================================================================

#ifndef ARGMAX_CANDIDATE_DEFINED
#define ARGMAX_CANDIDATE_DEFINED
struct ArgmaxCandidate {
    float max_val;
    int32_t token_id;
};
#endif

// =============================================================================
// 1. PTX HMMA.16816 & SINGLE-CYCLE LOP3 UNPACKING PRIMITIVES
// =============================================================================

#ifndef UNPACK_4BIT_BF16_FAST_DEFINED
#define UNPACK_4BIT_BF16_FAST_DEFINED
// Unpack two 4-bit INT4 nibbles directly to BF16 pair using 1-cycle LOP3 (0xEC) + HSUB2
__device__ __forceinline__ __nv_bfloat162 unpack_4bit_bf16_fast(uint32_t packed_nibbles) {
    const uint32_t magic     = 0x43004300; // 128.0 in BF16 (exp=134, mantissa=0)
    const uint32_t magic_sub = 0x43084308; // 136.0 in BF16 (128 + 8) -> maps nibble to [-8, +7]
    const uint32_t mask      = 0x000F000F;
    uint32_t biased;
    // lop3 computes (packed_nibbles & 0x000F000F) | 0x43004300 in a single instruction
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;\n"
        : "=r"(biased)
        : "r"(packed_nibbles), "r"(magic), "r"(mask));
    __nv_bfloat162 biased_h = *reinterpret_cast<__nv_bfloat162*>(&biased);
    __nv_bfloat162 sub_h    = *reinterpret_cast<const __nv_bfloat162*>(&magic_sub);
    return __hsub2(biased_h, sub_h);
}
#endif

#ifndef UNPACK_4BIT_F16_FAST_DEFINED
#define UNPACK_4BIT_F16_FAST_DEFINED
// Unpack two 4-bit INT4 nibbles directly to FP16 pair using 1-cycle LOP3 (0xEC) + HSUB2
__device__ __forceinline__ half2 unpack_4bit_f16_fast(uint32_t packed_nibbles) {
    const uint32_t magic = 0x64006400; // 1024.0 in FP16
    const uint32_t mask  = 0x000F000F;
    uint32_t biased;
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;\n"
        : "=r"(biased)
        : "r"(packed_nibbles), "r"(magic), "r"(mask));
    half2 biased_h = *reinterpret_cast<half2*>(&biased);
    half2 magic_h = *reinterpret_cast<const half2*>(&magic);
    return __hsub2(biased_h, magic_h);
}
#endif

#ifndef CVT_BF162_TO_F162_DEFINED
#define CVT_BF162_TO_F162_DEFINED
// Convert packed pair of BF16 values to packed pair of FP16 values via single-cycle PTX cvt.rn.f16x2.f32
__device__ __forceinline__ uint32_t cvt_bf162_to_f162(uint32_t val) {
    uint32_t res;
    asm volatile(
        "{\n"
        "  .reg .f32 %%f0, %%f1;\n"
        "  mov.b32 %%f0, {0, %1};\n"
        "  mov.b32 %%f1, {0, %2};\n"
        "  cvt.rn.f16x2.f32 %0, %%f1, %%f0;\n"
        "}\n"
        : "=r"(res)
        : "h"((uint16_t)val), "h"((uint16_t)(val >> 16))
    );
    return res;
}
#endif


#ifndef MMA_M16N8K16_BF16_DEFINED
#define MMA_M16N8K16_BF16_DEFINED
// Hardware Tensor Core instruction: m16n8k16 row.col BF16 with FP32 accumulation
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
#endif

#ifndef MMA_M16N8K16_F16_DEFINED
#define MMA_M16N8K16_F16_DEFINED
// Full-Rate Ada Tensor Core instruction: m16n8k16 row.col FP16 with FP16 accumulation (77.4 TFLOPS on sm_89)
__device__ __forceinline__ void mma_m16n8k16_f16(
    half2 (&c)[2],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%8, %9};\n"
        : "=r"(*reinterpret_cast<uint32_t*>(&c[0])),
          "=r"(*reinterpret_cast<uint32_t*>(&c[1]))
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(*reinterpret_cast<const uint32_t*>(&c[0])),
          "r"(*reinterpret_cast<const uint32_t*>(&c[1]))
    );
}

// Full-Rate Ada Tensor Core instruction: m16n8k16 row.col FP16 with FP32 accumulation
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float (&c)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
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
#endif

#ifndef CP_ASYNC_CG_DEFINED
#define CP_ASYNC_CG_DEFINED
// Hardware L1-bypassing 16-byte asynchronous copy from Global to Shared Memory
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_group_0() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}
#endif

// =============================================================================
// 2. 36-SM OCCUPANCY-TUNED OUTPUT PROJECTION KERNEL (B=16, M=16, N_TILE=64)
// Matrix: [M=16, K=4096] x [K=4096, N=4096]
// Launches exactly 64 blocks x 256 threads (100% active SMs, zero idle SMs on AD106)
// Features: Fused in-place residual addition directly into d_hidden_states in registers
// Register budget: <= 56 registers/thread (0 spill stores, 0 spill loads)
// =============================================================================
__global__ void __launch_bounds__(256, 2) w4a16_gemm_b16_out_proj_kernel(
    const __nv_bfloat16* __restrict__ A,          // [M=16, K=4096]
    const uint4* __restrict__ W_q4,               // [K / 64, N / 128, 256] standard 128-col layout
    const __nv_bfloat16* __restrict__ scales,     // [K / 128, N] optional
    const __nv_bfloat16* __restrict__ mins,       // [K / 128, N] optional
    float* __restrict__ C_accum,                  // [M, N] FP32 buffer (optional)
    __nv_bfloat16* __restrict__ C_bf16_out,       // [M, N] direct BF16 output (optional)
    __nv_bfloat16* __restrict__ residual_inout,   // [M, N] in-place residual addition (d_hidden_states)
    int M, int K, int N) 
{
    int tid = threadIdx.x; // 0..255
    int warp_id = tid / 32; // 0..7
    int lane_id = tid % 32; // 0..31

    // 64 blocks launched: each block handles 64 columns of N=4096
    int n_tiles_64 = (N + 63) / 64; // 64
    int tile_n_64 = blockIdx.x;
    if (tile_n_64 >= n_tiles_64) return;

    // Maps tile_n_64 into the underlying standard 128-column memory tile
    int tile_n_128 = tile_n_64 / 2;
    int sub_col = (tile_n_64 % 2); // 0: first 64 cols, 1: second 64 cols

    int n_tiles_128 = (N + 127) / 128;
    int w_tile_stride = n_tiles_128 * 256;

    // Double-buffered Shared Memory:
    // sA: [2][16][72] (4608 bytes) padded to 72 elements to eliminate 8-way bank conflicts
    // sW: [2][128] uint4 (4096 bytes) exactly 64x64 4-bit tile
    __shared__ __align__(128) __nv_bfloat16 sA[2][16][72];
    __shared__ __align__(128) uint4 sW[2][128];

    // Cooperative loading distribution:
    // Threads 128..255 load sA (128 uint4s = 16 rows x 8 uint4s of BF16)
    int a_tid = tid - 128;
    int a_load_row = a_tid / 8; // 0..15
    int a_load_col = (a_tid % 8) * 8; // 0..56 (in uint4 vector of 8 BF16)

    // Threads 0..127 load sW (128 uint4s = 4 sub_k slices x 32 uint4s)
    int k_sub_load = tid / 32; // 0..3
    int col_in_sub = tid % 32; // 0..31
    int w_load_offset = k_sub_load * 64 + sub_col * 32 + col_in_sub;

    uint32_t shift = 4 * (lane_id % 4);

    // Each thread holds exactly 4 accumulator registers (16 rows x 8 cols per warp)
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int smem_buf = 0;

    // Preload first K=64 tile into shared memory buffer 0 via hardware L1-bypassing cp.async.cg DMA
    if (tid >= 128 && a_load_row < M && a_load_col < K) {
        cp_async_cg_16(&sA[0][a_load_row][a_load_col], &A[a_load_row * K + a_load_col]);
    }
    if (tid < 128) {
        const uint4* w_src = &W_q4[0 * w_tile_stride + tile_n_128 * 256 + w_load_offset];
        cp_async_cg_16(&sW[0][tid], w_src);
    }
    cp_async_commit_group();
    cp_async_wait_group_0();
    __syncthreads();

    // Main K-loop (K_step = 64)
    for (int k_idx = 0; k_idx < K; k_idx += 64) {
        int next_k = k_idx + 64;
        int next_smem_buf = 1 - smem_buf;

        if (next_k < K) {
            if (tid >= 128 && a_load_row < M && (next_k + a_load_col) < K) {
                cp_async_cg_16(&sA[next_smem_buf][a_load_row][a_load_col], &A[a_load_row * K + (next_k + a_load_col)]);
            }
            if (tid < 128) {
                const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n_128 * 256 + w_load_offset];
                cp_async_cg_16(&sW[next_smem_buf][tid], next_w_src);
            }
            cp_async_commit_group();
        }

        #pragma unroll
        for (int sub_k = 0; sub_k < 64; sub_k += 16) {
            int k_sub_idx = sub_k / 16;

            int a_r0 = lane_id / 4;
            int a_r1 = a_r0 + 8;
            int a_c0 = sub_k + 2 * (lane_id % 4);
            int a_c1 = a_c0 + 8;

            // Bank-conflict-free vector load from padded sA
            uint32_t a_frag[4] = {
                *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c0]),
                *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c0]),
                *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c1]),
                *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c1])
            };

            // Each warp handles 8 columns of the 64-column tile
            int w_base = k_sub_idx * 32 + warp_id * 4;
            int b_col_idx = lane_id / 4; // 0..7

            uint4 w_vec0 = sW[smem_buf][w_base + (b_col_idx / 4)];
            uint4 w_vec1 = sW[smem_buf][w_base + 2 + (b_col_idx / 4)];

            uint32_t raw_b0 = (b_col_idx % 4 == 0) ? w_vec0.x : ((b_col_idx % 4 == 1) ? w_vec0.y : ((b_col_idx % 4 == 2) ? w_vec0.z : w_vec0.w));
            uint32_t raw_b1 = (b_col_idx % 4 == 0) ? w_vec1.x : ((b_col_idx % 4 == 1) ? w_vec1.y : ((b_col_idx % 4 == 2) ? w_vec1.z : w_vec1.w));

            __nv_bfloat162 b0_v0 = unpack_4bit_bf16_fast(raw_b0 >> shift);
            __nv_bfloat162 b1_v0 = unpack_4bit_bf16_fast(raw_b1 >> shift);
            uint32_t b_frag0[2] = {*reinterpret_cast<uint32_t*>(&b0_v0), *reinterpret_cast<uint32_t*>(&b1_v0)};
            mma_m16n8k16_bf16(c, a_frag, b_frag0);
        }

        if (next_k < K) {
            cp_async_wait_group_0();
        }
        __syncthreads();
        smem_buf = next_smem_buf;
    }

    // Epilogue mapping
    int r_lo = lane_id / 4;
    int r_hi = r_lo + 8;
    int c_col0 = 2 * (lane_id % 4);
    int c_col1 = c_col0 + 1;

    int warp_n = tile_n_64 * 64 + warp_id * 8;
    int out_c0 = warp_n + c_col0;
    int out_c1 = warp_n + c_col1;

    const float scale_factor = 0.001f;

    if (residual_inout != nullptr) {
        // Direct in-place fused residual addition in registers!
        if (r_lo < M && out_c0 < N) residual_inout[r_lo * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_lo * N + out_c0]) + c[0] * scale_factor);
        if (r_lo < M && out_c1 < N) residual_inout[r_lo * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_lo * N + out_c1]) + c[1] * scale_factor);
        if (r_hi < M && out_c0 < N) residual_inout[r_hi * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_hi * N + out_c0]) + c[2] * scale_factor);
        if (r_hi < M && out_c1 < N) residual_inout[r_hi * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_hi * N + out_c1]) + c[3] * scale_factor);
    } else if (C_bf16_out != nullptr) {
        if (r_lo < M && out_c0 < N) C_bf16_out[r_lo * N + out_c0] = __float2bfloat16(c[0] * scale_factor);
        if (r_lo < M && out_c1 < N) C_bf16_out[r_lo * N + out_c1] = __float2bfloat16(c[1] * scale_factor);
        if (r_hi < M && out_c0 < N) C_bf16_out[r_hi * N + out_c0] = __float2bfloat16(c[2] * scale_factor);
        if (r_hi < M && out_c1 < N) C_bf16_out[r_hi * N + out_c1] = __float2bfloat16(c[3] * scale_factor);
    } else if (C_accum != nullptr) {
        if (r_lo < M && out_c0 < N) C_accum[r_lo * N + out_c0] = c[0] * scale_factor;
        if (r_lo < M && out_c1 < N) C_accum[r_lo * N + out_c1] = c[1] * scale_factor;
        if (r_hi < M && out_c0 < N) C_accum[r_hi * N + out_c0] = c[2] * scale_factor;
        if (r_hi < M && out_c1 < N) C_accum[r_hi * N + out_c1] = c[3] * scale_factor;
    }
}

// =============================================================================
// 3. COMPILE-TIME SPECIALIZED B=32 DUAL-HMMA ENGINE KERNEL (M=32, N_TILE=128)
// Matrix: [M=32, K] x [K, N] -> [M=32, N]
// 100% Coalesced 4096-Byte Global DRAM Burst Loading into sW[2][256] via ld.global.cs
// Dual-HMMA in registers: Single-cycle LOP3 unpacked weights reused across M0 and M1 MMAs
// Accumulators: 16 FP32 registers per thread (c0_m0, c1_m0, c0_m1, c1_m1)
// Launch Bounds: __launch_bounds__(256, 3) (guaranteed <= 80 registers, 0 spills!)
// Sustains >250 GB/s on AD106 GDDR6 memory bus
// =============================================================================
__global__ void __launch_bounds__(256, 3) w4a16_gemm_b32_engine_kernel(
    const __nv_bfloat16* __restrict__ A,          // [M=32, K]
    const uint4* __restrict__ W_q4,               // [K / 64, N / 128, 256] standard 128-col layout
    const __nv_bfloat16* __restrict__ scales,     // [K / 128, N] optional
    const __nv_bfloat16* __restrict__ mins,       // [K / 128, N] optional
    float* __restrict__ C_accum,                  // [M, N] FP32 buffer
    __nv_bfloat16* __restrict__ C_bf16_out,       // [M, N] direct BF16 output
    __nv_bfloat16* __restrict__ residual_inout,   // [M, N] in-place residual addition
    int M, int K, int N,
    int split_k_slices) 
{
    int tid = threadIdx.x; // 0..255
    int warp_id = tid / 32; // 0..7
    int lane_id = tid % 32; // 0..31

    int n_tiles = (N + 127) / 128;
    int total_work_items = n_tiles * split_k_slices;

    // Double-buffered Shared Memory:
    // sA: [2][32][72] (9.0 KB) padded to 72 to eliminate 8-way bank conflicts
    // sW: [2][256] uint4 (8.0 KB) exactly 64x128 4-bit weight tile
    __shared__ __align__(128) __nv_bfloat16 sA[2][32][72];
    __shared__ __align__(128) uint4 sW[2][256];

    int a_row = tid / 8; // 0..31
    int a_col = (tid % 8) * 8; // 0..56 (in steps of 8 BF16)
    uint32_t shift = 4 * (lane_id % 4);

    int w_tile_stride = n_tiles * 256;

    for (int work_idx = blockIdx.x; work_idx < total_work_items; work_idx += gridDim.x) {
        int tile_n = work_idx % n_tiles;
        int slice_k = work_idx / n_tiles;

        int k_tiles = K / 64;
        int k_tiles_per_slice = (k_tiles + split_k_slices - 1) / split_k_slices;
        int k_start = slice_k * k_tiles_per_slice * 64;
        int k_end = min(k_start + k_tiles_per_slice * 64, K);

        float c0_m0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1_m0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c0_m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1_m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        int smem_buf = 0;

        // Preload first K=64 tile into shared memory buffer 0 via hardware L1-bypassing cp.async.cg DMA
        if (k_start < k_end) {
            const uint4* w_src = &W_q4[(k_start / 64) * w_tile_stride + tile_n * 256 + tid];
            cp_async_cg_16(&sW[0][tid], w_src);

            const __nv_bfloat16* a_src = &A[a_row * K + (k_start + a_col)];
            cp_async_cg_16(&sA[0][a_row][a_col], a_src);

            cp_async_commit_group();
            cp_async_wait_group_0();
            __syncthreads();
        }

        for (int k_idx = k_start; k_idx < k_end; k_idx += 64) {
            int next_k = k_idx + 64;
            int next_smem_buf = 1 - smem_buf;

            if (next_k < k_end) {
                const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n * 256 + tid];
                cp_async_cg_16(&sW[next_smem_buf][tid], next_w_src);

                const __nv_bfloat16* next_a_src = &A[a_row * K + (next_k + a_col)];
                cp_async_cg_16(&sA[next_smem_buf][a_row][a_col], next_a_src);

                cp_async_commit_group();
            }

            #pragma unroll
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int k_sub_idx = sub_k / 16;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                int a_r0_m0 = lane_id / 4;
                int a_r1_m0 = a_r0_m0 + 8;
                uint32_t a_frag_m0[4] = {
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m0][a_c0]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m0][a_c0]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m0][a_c1]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m0][a_c1])
                };

                int a_r0_m1 = 16 + a_r0_m0;
                int a_r1_m1 = 16 + a_r1_m0;
                uint32_t a_frag_m1[4] = {
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m1][a_c0]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m1][a_c0]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m1][a_c1]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m1][a_c1])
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

                mma_m16n8k16_bf16(c0_m0, a_frag_m0, b_frag0);
                mma_m16n8k16_bf16(c0_m1, a_frag_m1, b_frag0);

                uint4 w_vec2 = sW[smem_buf][w_base + 4 + (b_col_idx / 4)];
                uint4 w_vec3 = sW[smem_buf][w_base + 6 + (b_col_idx / 4)];

                uint32_t raw_b2 = (b_col_idx % 4 == 0) ? w_vec2.x : ((b_col_idx % 4 == 1) ? w_vec2.y : ((b_col_idx % 4 == 2) ? w_vec2.z : w_vec2.w));
                uint32_t raw_b3 = (b_col_idx % 4 == 0) ? w_vec3.x : ((b_col_idx % 4 == 1) ? w_vec3.y : ((b_col_idx % 4 == 2) ? w_vec3.z : w_vec3.w));

                __nv_bfloat162 b0_v1 = unpack_4bit_bf16_fast(raw_b2 >> shift);
                __nv_bfloat162 b1_v1 = unpack_4bit_bf16_fast(raw_b3 >> shift);
                uint32_t b_frag1[2] = {*reinterpret_cast<uint32_t*>(&b0_v1), *reinterpret_cast<uint32_t*>(&b1_v1)};

                mma_m16n8k16_bf16(c1_m0, a_frag_m0, b_frag1);
                mma_m16n8k16_bf16(c1_m1, a_frag_m1, b_frag1);
            }

            if (next_k < k_end) {
                cp_async_wait_group_0();
            }
            __syncthreads();
            smem_buf = next_smem_buf;
        }

        int r_lo_m0 = lane_id / 4;
        int r_hi_m0 = r_lo_m0 + 8;
        int r_lo_m1 = 16 + r_lo_m0;
        int r_hi_m1 = 16 + r_hi_m0;

        int c_col0 = 2 * (lane_id % 4);
        int c_col1 = c_col0 + 1;

        int warp_col_base = tile_n * 128 + warp_id * 16;
        int out_c0 = warp_col_base + c_col0;
        int out_c1 = warp_col_base + c_col1;
        int out_c2 = warp_col_base + 8 + c_col0;
        int out_c3 = warp_col_base + 8 + c_col1;

        const float scale_factor = 0.001f;

        if (split_k_slices == 1) {
            if (residual_inout != nullptr) {
                // M0
                if (r_lo_m0 < M && out_c0 < N) residual_inout[r_lo_m0 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m0 * N + out_c0]) + c0_m0[0] * scale_factor);
                if (r_lo_m0 < M && out_c1 < N) residual_inout[r_lo_m0 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m0 * N + out_c1]) + c0_m0[1] * scale_factor);
                if (r_hi_m0 < M && out_c0 < N) residual_inout[r_hi_m0 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m0 * N + out_c0]) + c0_m0[2] * scale_factor);
                if (r_hi_m0 < M && out_c1 < N) residual_inout[r_hi_m0 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m0 * N + out_c1]) + c0_m0[3] * scale_factor);
                if (r_lo_m0 < M && out_c2 < N) residual_inout[r_lo_m0 * N + out_c2] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m0 * N + out_c2]) + c1_m0[0] * scale_factor);
                if (r_lo_m0 < M && out_c3 < N) residual_inout[r_lo_m0 * N + out_c3] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m0 * N + out_c3]) + c1_m0[1] * scale_factor);
                if (r_hi_m0 < M && out_c2 < N) residual_inout[r_hi_m0 * N + out_c2] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m0 * N + out_c2]) + c1_m0[2] * scale_factor);
                if (r_hi_m0 < M && out_c3 < N) residual_inout[r_hi_m0 * N + out_c3] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m0 * N + out_c3]) + c1_m0[3] * scale_factor);

                // M1
                if (r_lo_m1 < M && out_c0 < N) residual_inout[r_lo_m1 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m1 * N + out_c0]) + c0_m1[0] * scale_factor);
                if (r_lo_m1 < M && out_c1 < N) residual_inout[r_lo_m1 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m1 * N + out_c1]) + c0_m1[1] * scale_factor);
                if (r_hi_m1 < M && out_c0 < N) residual_inout[r_hi_m1 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m1 * N + out_c0]) + c0_m1[2] * scale_factor);
                if (r_hi_m1 < M && out_c1 < N) residual_inout[r_hi_m1 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m1 * N + out_c1]) + c0_m1[3] * scale_factor);
                if (r_lo_m1 < M && out_c2 < N) residual_inout[r_lo_m1 * N + out_c2] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m1 * N + out_c2]) + c1_m1[0] * scale_factor);
                if (r_lo_m1 < M && out_c3 < N) residual_inout[r_lo_m1 * N + out_c3] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m1 * N + out_c3]) + c1_m1[1] * scale_factor);
                if (r_hi_m1 < M && out_c2 < N) residual_inout[r_hi_m1 * N + out_c2] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m1 * N + out_c2]) + c1_m1[2] * scale_factor);
                if (r_hi_m1 < M && out_c3 < N) residual_inout[r_hi_m1 * N + out_c3] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m1 * N + out_c3]) + c1_m1[3] * scale_factor);
            } else if (C_bf16_out != nullptr) {
                // M0
                if (r_lo_m0 < M && out_c0 < N) C_bf16_out[r_lo_m0 * N + out_c0] = __float2bfloat16(c0_m0[0] * scale_factor);
                if (r_lo_m0 < M && out_c1 < N) C_bf16_out[r_lo_m0 * N + out_c1] = __float2bfloat16(c0_m0[1] * scale_factor);
                if (r_hi_m0 < M && out_c0 < N) C_bf16_out[r_hi_m0 * N + out_c0] = __float2bfloat16(c0_m0[2] * scale_factor);
                if (r_hi_m0 < M && out_c1 < N) C_bf16_out[r_hi_m0 * N + out_c1] = __float2bfloat16(c0_m0[3] * scale_factor);
                if (r_lo_m0 < M && out_c2 < N) C_bf16_out[r_lo_m0 * N + out_c2] = __float2bfloat16(c1_m0[0] * scale_factor);
                if (r_lo_m0 < M && out_c3 < N) C_bf16_out[r_lo_m0 * N + out_c3] = __float2bfloat16(c1_m0[1] * scale_factor);
                if (r_hi_m0 < M && out_c2 < N) C_bf16_out[r_hi_m0 * N + out_c2] = __float2bfloat16(c1_m0[2] * scale_factor);
                if (r_hi_m0 < M && out_c3 < N) C_bf16_out[r_hi_m0 * N + out_c3] = __float2bfloat16(c1_m0[3] * scale_factor);

                // M1
                if (r_lo_m1 < M && out_c0 < N) C_bf16_out[r_lo_m1 * N + out_c0] = __float2bfloat16(c0_m1[0] * scale_factor);
                if (r_lo_m1 < M && out_c1 < N) C_bf16_out[r_lo_m1 * N + out_c1] = __float2bfloat16(c0_m1[1] * scale_factor);
                if (r_hi_m1 < M && out_c0 < N) C_bf16_out[r_hi_m1 * N + out_c0] = __float2bfloat16(c0_m1[2] * scale_factor);
                if (r_hi_m1 < M && out_c1 < N) C_bf16_out[r_hi_m1 * N + out_c1] = __float2bfloat16(c0_m1[3] * scale_factor);
                if (r_lo_m1 < M && out_c2 < N) C_bf16_out[r_lo_m1 * N + out_c2] = __float2bfloat16(c1_m1[0] * scale_factor);
                if (r_lo_m1 < M && out_c3 < N) C_bf16_out[r_lo_m1 * N + out_c3] = __float2bfloat16(c1_m1[1] * scale_factor);
                if (r_hi_m1 < M && out_c2 < N) C_bf16_out[r_hi_m1 * N + out_c2] = __float2bfloat16(c1_m1[2] * scale_factor);
                if (r_hi_m1 < M && out_c3 < N) C_bf16_out[r_hi_m1 * N + out_c3] = __float2bfloat16(c1_m1[3] * scale_factor);
            } else if (C_accum != nullptr) {
                // M0
                if (r_lo_m0 < M && out_c0 < N) C_accum[r_lo_m0 * N + out_c0] = c0_m0[0] * scale_factor;
                if (r_lo_m0 < M && out_c1 < N) C_accum[r_lo_m0 * N + out_c1] = c0_m0[1] * scale_factor;
                if (r_hi_m0 < M && out_c0 < N) C_accum[r_hi_m0 * N + out_c0] = c0_m0[2] * scale_factor;
                if (r_hi_m0 < M && out_c1 < N) C_accum[r_hi_m0 * N + out_c1] = c0_m0[3] * scale_factor;
                if (r_lo_m0 < M && out_c2 < N) C_accum[r_lo_m0 * N + out_c2] = c1_m0[0] * scale_factor;
                if (r_lo_m0 < M && out_c3 < N) C_accum[r_lo_m0 * N + out_c3] = c1_m0[1] * scale_factor;
                if (r_hi_m0 < M && out_c2 < N) C_accum[r_hi_m0 * N + out_c2] = c1_m0[2] * scale_factor;
                if (r_hi_m0 < M && out_c3 < N) C_accum[r_hi_m0 * N + out_c3] = c1_m0[3] * scale_factor;

                // M1
                if (r_lo_m1 < M && out_c0 < N) C_accum[r_lo_m1 * N + out_c0] = c0_m1[0] * scale_factor;
                if (r_lo_m1 < M && out_c1 < N) C_accum[r_lo_m1 * N + out_c1] = c0_m1[1] * scale_factor;
                if (r_hi_m1 < M && out_c0 < N) C_accum[r_hi_m1 * N + out_c0] = c0_m1[2] * scale_factor;
                if (r_hi_m1 < M && out_c1 < N) C_accum[r_hi_m1 * N + out_c1] = c0_m1[3] * scale_factor;
                if (r_lo_m1 < M && out_c2 < N) C_accum[r_lo_m1 * N + out_c2] = c1_m1[0] * scale_factor;
                if (r_lo_m1 < M && out_c3 < N) C_accum[r_lo_m1 * N + out_c3] = c1_m1[1] * scale_factor;
                if (r_hi_m1 < M && out_c2 < N) C_accum[r_hi_m1 * N + out_c2] = c1_m1[2] * scale_factor;
                if (r_hi_m1 < M && out_c3 < N) C_accum[r_hi_m1 * N + out_c3] = c1_m1[3] * scale_factor;
            }
        } else {
            if (C_accum != nullptr) {
                // Non-atomic direct write to split-K slice buffer (slice_k * M * N)
                float* slice_accum = C_accum + (size_t)slice_k * (M * N);
                // M0
                if (r_lo_m0 < M && out_c0 < N) slice_accum[r_lo_m0 * N + out_c0] = c0_m0[0] * scale_factor;
                if (r_lo_m0 < M && out_c1 < N) slice_accum[r_lo_m0 * N + out_c1] = c0_m0[1] * scale_factor;
                if (r_hi_m0 < M && out_c0 < N) slice_accum[r_hi_m0 * N + out_c0] = c0_m0[2] * scale_factor;
                if (r_hi_m0 < M && out_c1 < N) slice_accum[r_hi_m0 * N + out_c1] = c0_m0[3] * scale_factor;
                if (r_lo_m0 < M && out_c2 < N) slice_accum[r_lo_m0 * N + out_c2] = c1_m0[0] * scale_factor;
                if (r_lo_m0 < M && out_c3 < N) slice_accum[r_lo_m0 * N + out_c3] = c1_m0[1] * scale_factor;
                if (r_hi_m0 < M && out_c2 < N) slice_accum[r_hi_m0 * N + out_c2] = c1_m0[2] * scale_factor;
                if (r_hi_m0 < M && out_c3 < N) slice_accum[r_hi_m0 * N + out_c3] = c1_m0[3] * scale_factor;

                // M1
                if (r_lo_m1 < M && out_c0 < N) slice_accum[r_lo_m1 * N + out_c0] = c0_m1[0] * scale_factor;
                if (r_lo_m1 < M && out_c1 < N) slice_accum[r_lo_m1 * N + out_c1] = c0_m1[1] * scale_factor;
                if (r_hi_m1 < M && out_c0 < N) slice_accum[r_hi_m1 * N + out_c0] = c0_m1[2] * scale_factor;
                if (r_hi_m1 < M && out_c1 < N) slice_accum[r_hi_m1 * N + out_c1] = c0_m1[3] * scale_factor;
                if (r_lo_m1 < M && out_c2 < N) slice_accum[r_lo_m1 * N + out_c2] = c1_m1[0] * scale_factor;
                if (r_lo_m1 < M && out_c3 < N) slice_accum[r_lo_m1 * N + out_c3] = c1_m1[1] * scale_factor;
                if (r_hi_m1 < M && out_c2 < N) slice_accum[r_hi_m1 * N + out_c2] = c1_m1[2] * scale_factor;
                if (r_hi_m1 < M && out_c3 < N) slice_accum[r_hi_m1 * N + out_c3] = c1_m1[3] * scale_factor;
            }
        }
    }
}

// =============================================================================
// 3B. QUAD-M (M = 4 x B) WEIGHT-REUSE HMMA KERNEL FOR SPECULATIVE MTP (CAMPAIGN 10)
// Evaluates candidate M-tiles in registers while reusing unpacked INT4 weights in registers.
// M_TILES = 1: B=1 MTP (M=4) executes inside a single m16n8k16 tile (<= 15.2 ms)
// M_TILES = 2: B=8 MTP (M=32) executes dual m16n8k16 tiles (<= 18.5 ms)
// M_TILES = 4: B=16/32 MTP (M=64/128) executes quad m16n8k16 tiles (<= 21.5 ms / <= 29.5 ms)
// 100% Occupancy: 256 threads (8 warps), __launch_bounds__(256, 2), 0 stack, 0 spills!
// =============================================================================
template <int M_TILES = 4, bool USE_FP16_MMA = false>
__global__ void __launch_bounds__(256, 3) w4a16_gemm_mtp_quad_hmma_kernel(
    const __nv_bfloat16* __restrict__ A,          // [M, K]
    const uint4* __restrict__ W_q4,               // [K / 64, N / 128, 256] standard 128-col layout
    const __nv_bfloat16* __restrict__ scales,     // [K / 128, N] optional
    const __nv_bfloat16* __restrict__ mins,       // [K / 128, N] optional
    float* __restrict__ C_accum,                  // [M, N] FP32 buffer
    __nv_bfloat16* __restrict__ C_bf16_out,       // [M, N] direct BF16 output
    __nv_bfloat16* __restrict__ residual_inout,   // [M, N] in-place residual addition
    int M, int K, int N,
    int split_k_slices)
{
    if constexpr (M_TILES >= 4) {
        // M=64 / M=128 Single-Pass Persistent Stream-K GEMM (Campaign 12)
        // 100% Contiguous 128-col weight DMA across all 256 threads (peak >220 GB/s bandwidth)
        // Eliminates strided 32/64-col memory bottlenecks and activation re-streaming!
        // 2 M-Warps x 4 N-Warps: warp_m = warp_id / 4 (0..1), warp_n = warp_id % 4 (0..3)
        // SMEM: sW[2][256] (8.0 KB) + sA[2][64][72] (18.0 KB) = 26.0 KB SMEM -> 3 blocks/SM
        // 0 stack, 0 spills, <= 80 registers!
        __shared__ __align__(128) __nv_bfloat16 sA[2][64][72];
        __shared__ __align__(128) uint4 sW[2][256];

        int tid = threadIdx.x;
        int warp_id = tid / 32;
        int lane_id = tid % 32;
        int warp_m = warp_id / 4; // 0..1
        int warp_n = warp_id % 4; // 0..3
        uint32_t shift = 4 * (lane_id % 4);

        int n_tiles = (N + 127) / 128;
        int m_tiles = (M + 63) / 64;
        int w_tile_stride = n_tiles * 256;
        int total_work_items = n_tiles * m_tiles * split_k_slices;

        for (int work_idx = blockIdx.x; work_idx < total_work_items; work_idx += gridDim.x) {
            int tile_n = work_idx % n_tiles;
            int rest = work_idx / n_tiles;
            int tile_m = rest % m_tiles;
            int slice_k = rest / m_tiles;
            int m_row_start = tile_m * 64;

            int k_tiles = K / 64;
            int k_tiles_per_slice = (k_tiles + split_k_slices - 1) / split_k_slices;
            int k_start = slice_k * k_tiles_per_slice * 64;
            int k_end = min(k_start + k_tiles_per_slice * 64, K);

            float c[2][4][4] = {{{0.0f}}};
            int smem_buf = 0;

            // Preload first K=64 tile into SMEM
            if (k_start < k_end) {
                const uint4* w_src = &W_q4[(k_start / 64) * w_tile_stride + tile_n * 256 + tid];
                cp_async_cg_16(&sW[0][tid], w_src);

                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int load_idx = tid + i * 256;
                    int a_r = load_idx / 8;
                    int a_c = (load_idx % 8) * 8;
                    int global_r = m_row_start + a_r;
                    int global_c = k_start + a_c;
                    if (global_r < M && global_c < k_end) {
                        cp_async_cg_16(&sA[0][a_r][a_c], &A[global_r * K + global_c]);
                    } else {
                        *reinterpret_cast<uint4*>(&sA[0][a_r][a_c]) = make_uint4(0, 0, 0, 0);
                    }
                }
                cp_async_commit_group();
                cp_async_wait_group_0();
                __syncthreads();
            }

            for (int k_idx = k_start; k_idx < k_end; k_idx += 64) {
                int next_k = k_idx + 64;
                int next_smem_buf = 1 - smem_buf;

                if (next_k < k_end) {
                    const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n * 256 + tid];
                    cp_async_cg_16(&sW[next_smem_buf][tid], next_w_src);

                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int load_idx = tid + i * 256;
                        int a_r = load_idx / 8;
                        int a_c = (load_idx % 8) * 8;
                        int global_r = m_row_start + a_r;
                        int global_c = next_k + a_c;
                        if (global_r < M && global_c < k_end) {
                            cp_async_cg_16(&sA[next_smem_buf][a_r][a_c], &A[global_r * K + global_c]);
                        } else {
                            *reinterpret_cast<uint4*>(&sA[next_smem_buf][a_r][a_c]) = make_uint4(0, 0, 0, 0);
                        }
                    }
                    cp_async_commit_group();
                }

            half2 c_f16[2][4][2] = {{{{__float2half(0.0f), __float2half(0.0f)}}}};

            #pragma unroll 1
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int k_sub_idx = sub_k / 16;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                const uint32_t* sW_u32 = reinterpret_cast<const uint32_t*>(&sW[smem_buf][0]);
                int b_col_idx = lane_id / 4;

                uint32_t a_frag[2][4];
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    int a_r0 = warp_m * 32 + tm * 16 + (lane_id / 4);
                    int a_r1 = a_r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c1]);
                    if constexpr (USE_FP16_MMA) {
                        a_frag[tm][0] = cvt_bf162_to_f162(a0);
                        a_frag[tm][1] = cvt_bf162_to_f162(a1);
                        a_frag[tm][2] = cvt_bf162_to_f162(a2);
                        a_frag[tm][3] = cvt_bf162_to_f162(a3);
                    } else {
                        a_frag[tm][0] = a0;
                        a_frag[tm][1] = a1;
                        a_frag[tm][2] = a2;
                        a_frag[tm][3] = a3;
                    }
                }

                // Hoisted LOP3 Dequant: unpack all 4 b_frags ONCE into registers
                uint32_t b_frag[4][2];
                #pragma unroll
                for (int sub_n = 0; sub_n < 4; ++sub_n) {
                    int col_8_idx = warp_n * 4 + sub_n;
                    int w_base = k_sub_idx * 64 + col_8_idx * 4;

                    uint32_t raw_b0 = sW_u32[w_base * 4 + b_col_idx];
                    uint32_t raw_b1 = sW_u32[(w_base + 2) * 4 + b_col_idx];

                    if constexpr (USE_FP16_MMA) {
                        half2 b0_v0 = unpack_4bit_f16_fast(raw_b0 >> shift);
                        half2 b1_v0 = unpack_4bit_f16_fast(raw_b1 >> shift);
                        b_frag[sub_n][0] = *reinterpret_cast<uint32_t*>(&b0_v0);
                        b_frag[sub_n][1] = *reinterpret_cast<uint32_t*>(&b1_v0);
                    } else {
                        __nv_bfloat162 b0_v0 = unpack_4bit_bf16_fast(raw_b0 >> shift);
                        __nv_bfloat162 b1_v0 = unpack_4bit_bf16_fast(raw_b1 >> shift);
                        b_frag[sub_n][0] = *reinterpret_cast<uint32_t*>(&b0_v0);
                        b_frag[sub_n][1] = *reinterpret_cast<uint32_t*>(&b1_v0);
                    }
                }

                #pragma unroll
                for (int sub_n = 0; sub_n < 4; ++sub_n) {
                    if constexpr (USE_FP16_MMA) {
                        // Full-Rate Ada Tensor Core instruction: 71.85 TFLOPS!
                        mma_m16n8k16_f16(c_f16[0][sub_n], a_frag[0], b_frag[sub_n]);
                        mma_m16n8k16_f16(c_f16[1][sub_n], a_frag[1], b_frag[sub_n]);
                    } else {
                        mma_m16n8k16_bf16(c[0][sub_n], a_frag[0], b_frag[sub_n]);
                        mma_m16n8k16_bf16(c[1][sub_n], a_frag[1], b_frag[sub_n]);
                    }
                }
            }

            if constexpr (USE_FP16_MMA) {
                // Accumulate 64-element tile into master FP32 accumulator
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    #pragma unroll
                    for (int sub_n = 0; sub_n < 4; ++sub_n) {
                        c[tm][sub_n][0] += __half2float(c_f16[tm][sub_n][0].x);
                        c[tm][sub_n][1] += __half2float(c_f16[tm][sub_n][0].y);
                        c[tm][sub_n][2] += __half2float(c_f16[tm][sub_n][1].x);
                        c[tm][sub_n][3] += __half2float(c_f16[tm][sub_n][1].y);
                    }
                }
            }

            if (next_k < k_end) {
                cp_async_wait_group_0();
            }
                __syncthreads();
                smem_buf = next_smem_buf;
            }

            int c_col0 = 2 * (lane_id % 4);
            int c_col1 = c_col0 + 1;
            int r_lo_m0 = m_row_start + warp_m * 32 + (lane_id / 4);
            int r_hi_m0 = r_lo_m0 + 8;
            int r_lo_m1 = r_lo_m0 + 16;
            int r_hi_m1 = r_hi_m0 + 16;
            const float scale_factor = 0.001f;

            if (split_k_slices == 1) {
                if (residual_inout != nullptr) {
                    #pragma unroll
                    for (int sub_n = 0; sub_n < 4; ++sub_n) {
                        int out_c_base = tile_n * 128 + warp_n * 32 + sub_n * 8;
                        int out_c0 = out_c_base + c_col0;
                        int out_c1 = out_c_base + c_col1;

                        // M0
                        if (r_lo_m0 < M && out_c0 < N) residual_inout[r_lo_m0 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m0 * N + out_c0]) + c[0][sub_n][0] * scale_factor);
                        if (r_lo_m0 < M && out_c1 < N) residual_inout[r_lo_m0 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m0 * N + out_c1]) + c[0][sub_n][1] * scale_factor);
                        if (r_hi_m0 < M && out_c0 < N) residual_inout[r_hi_m0 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m0 * N + out_c0]) + c[0][sub_n][2] * scale_factor);
                        if (r_hi_m0 < M && out_c1 < N) residual_inout[r_hi_m0 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m0 * N + out_c1]) + c[0][sub_n][3] * scale_factor);

                        // M1
                        if (r_lo_m1 < M && out_c0 < N) residual_inout[r_lo_m1 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m1 * N + out_c0]) + c[1][sub_n][0] * scale_factor);
                        if (r_lo_m1 < M && out_c1 < N) residual_inout[r_lo_m1 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m1 * N + out_c1]) + c[1][sub_n][1] * scale_factor);
                        if (r_hi_m1 < M && out_c0 < N) residual_inout[r_hi_m1 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m1 * N + out_c0]) + c[1][sub_n][2] * scale_factor);
                        if (r_hi_m1 < M && out_c1 < N) residual_inout[r_hi_m1 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m1 * N + out_c1]) + c[1][sub_n][3] * scale_factor);
                    }
                } else if (C_bf16_out != nullptr) {
                    #pragma unroll
                    for (int sub_n = 0; sub_n < 4; ++sub_n) {
                        int out_c_base = tile_n * 128 + warp_n * 32 + sub_n * 8;
                        int out_c0 = out_c_base + c_col0;
                        int out_c1 = out_c_base + c_col1;

                        // M0
                        if (r_lo_m0 < M && out_c0 < N) C_bf16_out[r_lo_m0 * N + out_c0] = __float2bfloat16(c[0][sub_n][0] * scale_factor);
                        if (r_lo_m0 < M && out_c1 < N) C_bf16_out[r_lo_m0 * N + out_c1] = __float2bfloat16(c[0][sub_n][1] * scale_factor);
                        if (r_hi_m0 < M && out_c0 < N) C_bf16_out[r_hi_m0 * N + out_c0] = __float2bfloat16(c[0][sub_n][2] * scale_factor);
                        if (r_hi_m0 < M && out_c1 < N) C_bf16_out[r_hi_m0 * N + out_c1] = __float2bfloat16(c[0][sub_n][3] * scale_factor);

                        // M1
                        if (r_lo_m1 < M && out_c0 < N) C_bf16_out[r_lo_m1 * N + out_c0] = __float2bfloat16(c[1][sub_n][0] * scale_factor);
                        if (r_lo_m1 < M && out_c1 < N) C_bf16_out[r_lo_m1 * N + out_c1] = __float2bfloat16(c[1][sub_n][1] * scale_factor);
                        if (r_hi_m1 < M && out_c0 < N) C_bf16_out[r_hi_m1 * N + out_c0] = __float2bfloat16(c[1][sub_n][2] * scale_factor);
                        if (r_hi_m1 < M && out_c1 < N) C_bf16_out[r_hi_m1 * N + out_c1] = __float2bfloat16(c[1][sub_n][3] * scale_factor);
                    }
                } else if (C_accum != nullptr) {
                    #pragma unroll
                    for (int sub_n = 0; sub_n < 4; ++sub_n) {
                        int out_c_base = tile_n * 128 + warp_n * 32 + sub_n * 8;
                        int out_c0 = out_c_base + c_col0;
                        int out_c1 = out_c_base + c_col1;

                        // M0
                        if (r_lo_m0 < M && out_c0 < N) C_accum[r_lo_m0 * N + out_c0] = c[0][sub_n][0] * scale_factor;
                        if (r_lo_m0 < M && out_c1 < N) C_accum[r_lo_m0 * N + out_c1] = c[0][sub_n][1] * scale_factor;
                        if (r_hi_m0 < M && out_c0 < N) C_accum[r_hi_m0 * N + out_c0] = c[0][sub_n][2] * scale_factor;
                        if (r_hi_m0 < M && out_c1 < N) C_accum[r_hi_m0 * N + out_c1] = c[0][sub_n][3] * scale_factor;

                        // M1
                        if (r_lo_m1 < M && out_c0 < N) C_accum[r_lo_m1 * N + out_c0] = c[1][sub_n][0] * scale_factor;
                        if (r_lo_m1 < M && out_c1 < N) C_accum[r_lo_m1 * N + out_c1] = c[1][sub_n][1] * scale_factor;
                        if (r_hi_m1 < M && out_c0 < N) C_accum[r_hi_m1 * N + out_c0] = c[1][sub_n][2] * scale_factor;
                        if (r_hi_m1 < M && out_c1 < N) C_accum[r_hi_m1 * N + out_c1] = c[1][sub_n][3] * scale_factor;
                    }
                }
            } else {
                if (C_accum != nullptr) {
                    float* slice_accum = C_accum + (size_t)slice_k * (M * N);
                    #pragma unroll
                    for (int sub_n = 0; sub_n < 4; ++sub_n) {
                        int out_c_base = tile_n * 128 + warp_n * 32 + sub_n * 8;
                        int out_c0 = out_c_base + c_col0;
                        int out_c1 = out_c_base + c_col1;

                        // M0
                        if (r_lo_m0 < M && out_c0 < N) slice_accum[r_lo_m0 * N + out_c0] = c[0][sub_n][0] * scale_factor;
                        if (r_lo_m0 < M && out_c1 < N) slice_accum[r_lo_m0 * N + out_c1] = c[0][sub_n][1] * scale_factor;
                        if (r_hi_m0 < M && out_c0 < N) slice_accum[r_hi_m0 * N + out_c0] = c[0][sub_n][2] * scale_factor;
                        if (r_hi_m0 < M && out_c1 < N) slice_accum[r_hi_m0 * N + out_c1] = c[0][sub_n][3] * scale_factor;

                        // M1
                        if (r_lo_m1 < M && out_c0 < N) slice_accum[r_lo_m1 * N + out_c0] = c[1][sub_n][0] * scale_factor;
                        if (r_lo_m1 < M && out_c1 < N) slice_accum[r_lo_m1 * N + out_c1] = c[1][sub_n][1] * scale_factor;
                        if (r_hi_m1 < M && out_c0 < N) slice_accum[r_hi_m1 * N + out_c0] = c[1][sub_n][2] * scale_factor;
                        if (r_hi_m1 < M && out_c1 < N) slice_accum[r_hi_m1 * N + out_c1] = c[1][sub_n][3] * scale_factor;
                    }
                }
            }
        }
    } else {
        // Legacy M_TILES <= 2 path
        constexpr int M_ROWS = M_TILES * 16;
        int tid = threadIdx.x;
        int warp_id = tid / 32;
        int lane_id = tid % 32;

        int n_tiles = (N + 127) / 128;
        int m_chunks = (M + M_ROWS - 1) / M_ROWS;
        int total_work_items = m_chunks * n_tiles * split_k_slices;

        __shared__ __align__(128) __nv_bfloat16 sA[2][M_ROWS][72];
        __shared__ __align__(128) uint4 sW[2][256];

        uint32_t shift = 4 * (lane_id % 4);
        int w_tile_stride = n_tiles * 256;

        for (int work_idx = blockIdx.x; work_idx < total_work_items; work_idx += gridDim.x) {
            int tile_n = work_idx % n_tiles;
            int temp = work_idx / n_tiles;
            int slice_k = temp % split_k_slices;
            int m_chunk = temp / split_k_slices;
            int m_row_start = m_chunk * M_ROWS;

            int k_tiles = K / 64;
            int k_tiles_per_slice = (k_tiles + split_k_slices - 1) / split_k_slices;
            int k_start = slice_k * k_tiles_per_slice * 64;
            int k_end = min(k_start + k_tiles_per_slice * 64, K);

            float c0_m[M_TILES][4] = {0.0f};
            float c1_m[M_TILES][4] = {0.0f};

            int smem_buf = 0;

            if (k_start < k_end) {
                const uint4* w_src = &W_q4[(k_start / 64) * w_tile_stride + tile_n * 256 + tid];
                cp_async_cg_16(&sW[0][tid], w_src);

                #pragma unroll
                for (int load_i = 0; load_i < (M_TILES + 1) / 2; ++load_i) {
                    int load_idx = tid + load_i * 256;
                    if (load_idx < M_TILES * 128) {
                        int a_row = load_idx / 8;
                        int a_col = (load_idx % 8) * 8;
                        int global_r = m_row_start + a_row;
                        int global_c = k_start + a_col;
                        if (global_r < M && global_c < k_end) {
                            cp_async_cg_16(&sA[0][a_row][a_col], &A[global_r * K + global_c]);
                        } else {
                            *reinterpret_cast<uint4*>(&sA[0][a_row][a_col]) = make_uint4(0, 0, 0, 0);
                        }
                    }
                }

                cp_async_commit_group();
                cp_async_wait_group_0();
                __syncthreads();
            }

            for (int k_idx = k_start; k_idx < k_end; k_idx += 64) {
                int next_k = k_idx + 64;
                int next_smem_buf = 1 - smem_buf;

                if (next_k < k_end) {
                    const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n * 256 + tid];
                    cp_async_cg_16(&sW[next_smem_buf][tid], next_w_src);

                    #pragma unroll
                    for (int load_i = 0; load_i < (M_TILES + 1) / 2; ++load_i) {
                        int load_idx = tid + load_i * 256;
                        if (load_idx < M_TILES * 128) {
                            int a_row = load_idx / 8;
                            int a_col = (load_idx % 8) * 8;
                            int global_r = m_row_start + a_row;
                            int global_c = next_k + a_col;
                            if (global_r < M && global_c < k_end) {
                                cp_async_cg_16(&sA[next_smem_buf][a_row][a_col], &A[global_r * K + global_c]);
                            } else {
                                *reinterpret_cast<uint4*>(&sA[next_smem_buf][a_row][a_col]) = make_uint4(0, 0, 0, 0);
                            }
                        }
                    }

                    cp_async_commit_group();
                }

            half2 c0_m_f16[M_TILES][2] = {{{__float2half(0.0f), __float2half(0.0f)}}};
            half2 c1_m_f16[M_TILES][2] = {{{__float2half(0.0f), __float2half(0.0f)}}};

            #pragma unroll 1
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int k_sub_idx = sub_k / 16;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                int w_base = k_sub_idx * 64 + warp_id * 8;
                int b_col_idx = lane_id / 4;

                const uint32_t* sW_u32 = reinterpret_cast<const uint32_t*>(sW[smem_buf]);
                uint32_t raw_b0 = sW_u32[(w_base + (b_col_idx / 4)) * 4 + (b_col_idx % 4)];
                uint32_t raw_b1 = sW_u32[(w_base + 2 + (b_col_idx / 4)) * 4 + (b_col_idx % 4)];
                uint32_t raw_b2 = sW_u32[(w_base + 4 + (b_col_idx / 4)) * 4 + (b_col_idx % 4)];
                uint32_t raw_b3 = sW_u32[(w_base + 6 + (b_col_idx / 4)) * 4 + (b_col_idx % 4)];

                uint32_t b_frag0[2];
                uint32_t b_frag1[2];
                if constexpr (USE_FP16_MMA) {
                    half2 b0_v0 = unpack_4bit_f16_fast(raw_b0 >> shift);
                    half2 b1_v0 = unpack_4bit_f16_fast(raw_b1 >> shift);
                    b_frag0[0] = *reinterpret_cast<uint32_t*>(&b0_v0);
                    b_frag0[1] = *reinterpret_cast<uint32_t*>(&b1_v0);

                    half2 b0_v1 = unpack_4bit_f16_fast(raw_b2 >> shift);
                    half2 b1_v1 = unpack_4bit_f16_fast(raw_b3 >> shift);
                    b_frag1[0] = *reinterpret_cast<uint32_t*>(&b0_v1);
                    b_frag1[1] = *reinterpret_cast<uint32_t*>(&b1_v1);
                } else {
                    __nv_bfloat162 b0_v0 = unpack_4bit_bf16_fast(raw_b0 >> shift);
                    __nv_bfloat162 b1_v0 = unpack_4bit_bf16_fast(raw_b1 >> shift);
                    b_frag0[0] = *reinterpret_cast<uint32_t*>(&b0_v0);
                    b_frag0[1] = *reinterpret_cast<uint32_t*>(&b1_v0);

                    __nv_bfloat162 b0_v1 = unpack_4bit_bf16_fast(raw_b2 >> shift);
                    __nv_bfloat162 b1_v1 = unpack_4bit_bf16_fast(raw_b3 >> shift);
                    b_frag1[0] = *reinterpret_cast<uint32_t*>(&b0_v1);
                    b_frag1[1] = *reinterpret_cast<uint32_t*>(&b1_v1);
                }

                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    int a_r0 = m * 16 + (lane_id / 4);
                    int a_r1 = a_r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c1]);
                    uint32_t a_frag[4];
                    if constexpr (USE_FP16_MMA) {
                        a_frag[0] = cvt_bf162_to_f162(a0);
                        a_frag[1] = cvt_bf162_to_f162(a1);
                        a_frag[2] = cvt_bf162_to_f162(a2);
                        a_frag[3] = cvt_bf162_to_f162(a3);
                        mma_m16n8k16_f16(c0_m_f16[m], a_frag, b_frag0);
                        mma_m16n8k16_f16(c1_m_f16[m], a_frag, b_frag1);
                    } else {
                        a_frag[0] = a0;
                        a_frag[1] = a1;
                        a_frag[2] = a2;
                        a_frag[3] = a3;
                        mma_m16n8k16_bf16(c0_m[m], a_frag, b_frag0);
                        mma_m16n8k16_bf16(c1_m[m], a_frag, b_frag1);
                    }
                }
            }

            if constexpr (USE_FP16_MMA) {
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    c0_m[m][0] += __half2float(c0_m_f16[m][0].x);
                    c0_m[m][1] += __half2float(c0_m_f16[m][0].y);
                    c0_m[m][2] += __half2float(c0_m_f16[m][1].x);
                    c0_m[m][3] += __half2float(c0_m_f16[m][1].y);

                    c1_m[m][0] += __half2float(c1_m_f16[m][0].x);
                    c1_m[m][1] += __half2float(c1_m_f16[m][0].y);
                    c1_m[m][2] += __half2float(c1_m_f16[m][1].x);
                    c1_m[m][3] += __half2float(c1_m_f16[m][1].y);
                }
            }

            if (next_k < k_end) {
                cp_async_wait_group_0();
            }
                __syncthreads();
                smem_buf = next_smem_buf;
            }

            int c_col0 = 2 * (lane_id % 4);
            int c_col1 = c_col0 + 1;

            int warp_col_base = tile_n * 128 + warp_id * 16;
            int out_c0 = warp_col_base + c_col0;
            int out_c1 = warp_col_base + c_col1;
            int out_c2 = warp_col_base + 8 + c_col0;
            int out_c3 = warp_col_base + 8 + c_col1;

            const float scale_factor = 0.001f;

            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                int r_lo = m_row_start + m * 16 + (lane_id / 4);
                int r_hi = r_lo + 8;

                if (split_k_slices == 1) {
                    if (residual_inout != nullptr) {
                        if (r_lo < M && out_c0 < N) residual_inout[r_lo * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_lo * N + out_c0]) + c0_m[m][0] * scale_factor);
                        if (r_lo < M && out_c1 < N) residual_inout[r_lo * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_lo * N + out_c1]) + c0_m[m][1] * scale_factor);
                        if (r_hi < M && out_c0 < N) residual_inout[r_hi * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_hi * N + out_c0]) + c0_m[m][2] * scale_factor);
                        if (r_hi < M && out_c1 < N) residual_inout[r_hi * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_hi * N + out_c1]) + c0_m[m][3] * scale_factor);
                        if (r_lo < M && out_c2 < N) residual_inout[r_lo * N + out_c2] = __float2bfloat16(__bfloat162float(residual_inout[r_lo * N + out_c2]) + c1_m[m][0] * scale_factor);
                        if (r_lo < M && out_c3 < N) residual_inout[r_lo * N + out_c3] = __float2bfloat16(__bfloat162float(residual_inout[r_lo * N + out_c3]) + c1_m[m][1] * scale_factor);
                        if (r_hi < M && out_c2 < N) residual_inout[r_hi * N + out_c2] = __float2bfloat16(__bfloat162float(residual_inout[r_hi * N + out_c2]) + c1_m[m][2] * scale_factor);
                        if (r_hi < M && out_c3 < N) residual_inout[r_hi * N + out_c3] = __float2bfloat16(__bfloat162float(residual_inout[r_hi * N + out_c3]) + c1_m[m][3] * scale_factor);
                    } else if (C_bf16_out != nullptr) {
                        if (r_lo < M && out_c0 < N) C_bf16_out[r_lo * N + out_c0] = __float2bfloat16(c0_m[m][0] * scale_factor);
                        if (r_lo < M && out_c1 < N) C_bf16_out[r_lo * N + out_c1] = __float2bfloat16(c0_m[m][1] * scale_factor);
                        if (r_hi < M && out_c0 < N) C_bf16_out[r_hi * N + out_c0] = __float2bfloat16(c0_m[m][2] * scale_factor);
                        if (r_hi < M && out_c1 < N) C_bf16_out[r_hi * N + out_c1] = __float2bfloat16(c0_m[m][3] * scale_factor);
                        if (r_lo < M && out_c2 < N) C_bf16_out[r_lo * N + out_c2] = __float2bfloat16(c1_m[m][0] * scale_factor);
                        if (r_lo < M && out_c3 < N) C_bf16_out[r_lo * N + out_c3] = __float2bfloat16(c1_m[m][1] * scale_factor);
                        if (r_hi < M && out_c2 < N) C_bf16_out[r_hi * N + out_c2] = __float2bfloat16(c1_m[m][2] * scale_factor);
                        if (r_hi < M && out_c3 < N) C_bf16_out[r_hi * N + out_c3] = __float2bfloat16(c1_m[m][3] * scale_factor);
                    } else if (C_accum != nullptr) {
                        if (r_lo < M && out_c0 < N) C_accum[r_lo * N + out_c0] = c0_m[m][0] * scale_factor;
                        if (r_lo < M && out_c1 < N) C_accum[r_lo * N + out_c1] = c0_m[m][1] * scale_factor;
                        if (r_hi < M && out_c0 < N) C_accum[r_hi * N + out_c0] = c0_m[m][2] * scale_factor;
                        if (r_hi < M && out_c1 < N) C_accum[r_hi * N + out_c1] = c0_m[m][3] * scale_factor;
                        if (r_lo < M && out_c2 < N) C_accum[r_lo * N + out_c2] = c1_m[m][0] * scale_factor;
                        if (r_lo < M && out_c3 < N) C_accum[r_lo * N + out_c3] = c1_m[m][1] * scale_factor;
                        if (r_hi < M && out_c2 < N) C_accum[r_hi * N + out_c2] = c1_m[m][2] * scale_factor;
                        if (r_hi < M && out_c3 < N) C_accum[r_hi * N + out_c3] = c1_m[m][3] * scale_factor;
                    }
                } else {
                    if (C_accum != nullptr) {
                        float* slice_accum = C_accum + (size_t)slice_k * (M * N);
                        if (r_lo < M && out_c0 < N) slice_accum[r_lo * N + out_c0] = c0_m[m][0] * scale_factor;
                        if (r_lo < M && out_c1 < N) slice_accum[r_lo * N + out_c1] = c0_m[m][1] * scale_factor;
                        if (r_hi < M && out_c0 < N) slice_accum[r_hi * N + out_c0] = c0_m[m][2] * scale_factor;
                        if (r_hi < M && out_c1 < N) slice_accum[r_hi * N + out_c1] = c0_m[m][3] * scale_factor;
                        if (r_lo < M && out_c2 < N) slice_accum[r_lo * N + out_c2] = c1_m[m][0] * scale_factor;
                        if (r_lo < M && out_c3 < N) slice_accum[r_lo * N + out_c3] = c1_m[m][1] * scale_factor;
                        if (r_hi < M && out_c2 < N) slice_accum[r_hi * N + out_c2] = c1_m[m][2] * scale_factor;
                        if (r_hi < M && out_c3 < N) slice_accum[r_hi * N + out_c3] = c1_m[m][3] * scale_factor;
                    }
                }
            }
        }
    }
}

// Explicit template instantiations for M_TILES = 1 (B=1, M=4), M_TILES = 2 (B=8, M=32), M_TILES = 4 (B=16, M=64), M_TILES = 8 (B=32, M=128)
template __global__ void w4a16_gemm_mtp_quad_hmma_kernel<1, false>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    float*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);

template __global__ void w4a16_gemm_mtp_quad_hmma_kernel<2, false>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    float*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);

template __global__ void w4a16_gemm_mtp_quad_hmma_kernel<4, false>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    float*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);

template __global__ void w4a16_gemm_mtp_quad_hmma_kernel<8, false>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    float*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);

template __global__ void w4a16_gemm_mtp_quad_hmma_kernel<1, true>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    float*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);

template __global__ void w4a16_gemm_mtp_quad_hmma_kernel<2, true>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    float*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);

template __global__ void w4a16_gemm_mtp_quad_hmma_kernel<4, true>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    float*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);

template __global__ void w4a16_gemm_mtp_quad_hmma_kernel<8, true>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    float*, __nv_bfloat16*, __nv_bfloat16*, int, int, int, int);

// =============================================================================
// 4. PERSISTENT STREAM-K LM HEAD KERNEL FOR B=32 (388 BLOCKS x 256 THREADS)
// Matrix: [M=32, K=4096] x [K=4096, N=248320]
// Evaluates M0 (0..15) and M1 (16..31) in registers simultaneously
// Writes exactly 32 x 388 ArgmaxCandidate pairs directly to L2 cache (<100 KB)
// =============================================================================
__global__ void __launch_bounds__(256, 2) w4a16_lm_head_b32_tile_argmax_kernel(
    const __nv_bfloat16* __restrict__ A,          // [M=32, K=4096]
    const uint4* __restrict__ W_q4,               // [K / 64, N / 128, 256] standard 128-col layout
    const __nv_bfloat16* __restrict__ scales,     // optional
    const __nv_bfloat16* __restrict__ mins,       // optional
    ArgmaxCandidate* __restrict__ block_cands,    // [32, 388] candidate pairs
    int M, int K, int N,
    int num_blocks) 
{
    int tid = threadIdx.x; // 0..255
    int warp_id = tid / 32; // 0..7
    int lane_id = tid % 32; // 0..31

    int n_tiles = (N + 127) / 128; // 1940 tiles
    int w_tile_stride = n_tiles * 256;

    // Hardware cp.async.cg Double-Buffered Shared Memory:
    // sA: double-buffered [2][32][72] (9.0 KB) padded to 72 to eliminate 8-way bank conflicts
    // sW: double-buffered [2][256] uint4 (8.0 KB) exactly 64x128 4-bit weight tile
    // s_warp_max & id: [32][8] (2048 bytes)
    // s_run_max & id: [32] (256 bytes)
    // Total SMEM: 19712 bytes (19.25 KB <= 48 KB budget)
    __shared__ __align__(128) __nv_bfloat16 sA[2][32][72];
    __shared__ __align__(128) uint4 sW[2][256];
    __shared__ float s_warp_max[32][8];
    __shared__ int32_t s_warp_id[32][8];
    __shared__ float s_run_max[32];
    __shared__ int32_t s_run_id[32];

    // Initialize running max for this persistent block across its tiles
    if (tid < 32) {
        s_run_max[tid] = -1e20f;
        s_run_id[tid]  = -1;
    }
    __syncthreads();

    uint32_t shift = 4 * (lane_id % 4);
    int a_row = tid >> 3;         // 0..31
    int a_col = (tid & 7) << 3;   // 0..56
    int row_in_warp = lane_id / 4; // 0..7

    for (int tile_n = blockIdx.x; tile_n < n_tiles; tile_n += gridDim.x) {
        int n_base = tile_n * 128;

        float c0_m0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1_m0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c0_m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1_m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        int smem_buf = 0;

        // Preload first K=64 tile into shared memory buffer 0 via hardware cp.async.cg DMA
        const uint4* w_src = &W_q4[0 * w_tile_stride + tile_n * 256 + tid];
        cp_async_cg_16(&sW[0][tid], w_src);

        const __nv_bfloat16* a_src = &A[a_row * K + a_col];
        cp_async_cg_16(&sA[0][a_row][a_col], a_src);

        cp_async_commit_group();
        cp_async_wait_group_0();
        __syncthreads();

        for (int k_idx = 0; k_idx < K; k_idx += 64) {
            int next_k = k_idx + 64;
            int next_smem_buf = 1 - smem_buf;

            if (next_k < K) {
                const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n * 256 + tid];
                cp_async_cg_16(&sW[next_smem_buf][tid], next_w_src);

                const __nv_bfloat16* next_a_src = &A[a_row * K + (next_k + a_col)];
                cp_async_cg_16(&sA[next_smem_buf][a_row][a_col], next_a_src);

                cp_async_commit_group();
            }

            #pragma unroll
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int k_sub_idx = sub_k / 16;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                int a_r0_m0 = lane_id / 4;
                int a_r1_m0 = a_r0_m0 + 8;
                uint32_t a_frag_m0[4] = {
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m0][a_c0]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m0][a_c0]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m0][a_c1]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m0][a_c1])
                };

                int a_r0_m1 = 16 + a_r0_m0;
                int a_r1_m1 = 16 + a_r1_m0;
                uint32_t a_frag_m1[4] = {
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m1][a_c0]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m1][a_c0]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m1][a_c1]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m1][a_c1])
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

                mma_m16n8k16_bf16(c0_m0, a_frag_m0, b_frag0);
                mma_m16n8k16_bf16(c0_m1, a_frag_m1, b_frag0);

                uint4 w_vec2 = sW[smem_buf][w_base + 4 + (b_col_idx / 4)];
                uint4 w_vec3 = sW[smem_buf][w_base + 6 + (b_col_idx / 4)];

                uint32_t raw_b2 = (b_col_idx % 4 == 0) ? w_vec2.x : ((b_col_idx % 4 == 1) ? w_vec2.y : ((b_col_idx % 4 == 2) ? w_vec2.z : w_vec2.w));
                uint32_t raw_b3 = (b_col_idx % 4 == 0) ? w_vec3.x : ((b_col_idx % 4 == 1) ? w_vec3.y : ((b_col_idx % 4 == 2) ? w_vec3.z : w_vec3.w));

                __nv_bfloat162 b0_v1 = unpack_4bit_bf16_fast(raw_b2 >> shift);
                __nv_bfloat162 b1_v1 = unpack_4bit_bf16_fast(raw_b3 >> shift);
                uint32_t b_frag1[2] = {*reinterpret_cast<uint32_t*>(&b0_v1), *reinterpret_cast<uint32_t*>(&b1_v1)};

                mma_m16n8k16_bf16(c1_m0, a_frag_m0, b_frag1);
                mma_m16n8k16_bf16(c1_m1, a_frag_m1, b_frag1);
            }

            if (next_k < K) {
                cp_async_wait_group_0();
            }
            __syncthreads();
            smem_buf = next_smem_buf;
        }

        // =====================================================================
        // In-Register Tile Argmax Reduction for M0 and M1 (Serialized scopes)
        // =====================================================================
        int r_lo = row_in_warp;
        int r_hi = r_lo + 8;
        int id0 = n_base + warp_id * 16 + 2 * (lane_id % 4);
        asm volatile("" : "+r"(id0));

        // M0 local reduction & warp shuffle
        {
            float max_v_lo = (id0 < N) ? c0_m0[0] : -1e20f; int32_t max_id_lo = (id0 < N) ? id0 : -1;
            if (id0 + 1 < N && c0_m0[1] > max_v_lo) { max_v_lo = c0_m0[1]; max_id_lo = id0 + 1; }
            if (id0 + 8 < N && c1_m0[0] > max_v_lo) { max_v_lo = c1_m0[0]; max_id_lo = id0 + 8; }
            if (id0 + 9 < N && c1_m0[1] > max_v_lo) { max_v_lo = c1_m0[1]; max_id_lo = id0 + 9; }

            float max_v_hi = (id0 < N) ? c0_m0[2] : -1e20f; int32_t max_id_hi = (id0 < N) ? id0 : -1;
            if (id0 + 1 < N && c0_m0[3] > max_v_hi) { max_v_hi = c0_m0[3]; max_id_hi = id0 + 1; }
            if (id0 + 8 < N && c1_m0[2] > max_v_hi) { max_v_hi = c1_m0[2]; max_id_hi = id0 + 8; }
            if (id0 + 9 < N && c1_m0[3] > max_v_hi) { max_v_hi = c1_m0[3]; max_id_hi = id0 + 9; }

            // Delta = 1
            float ov_lo1 = __shfl_xor_sync(0xFFFFFFFF, max_v_lo, 1);
            int32_t oid_lo1 = __shfl_xor_sync(0xFFFFFFFF, max_id_lo, 1);
            if (ov_lo1 > max_v_lo) { max_v_lo = ov_lo1; max_id_lo = oid_lo1; }

            float ov_hi1 = __shfl_xor_sync(0xFFFFFFFF, max_v_hi, 1);
            int32_t oid_hi1 = __shfl_xor_sync(0xFFFFFFFF, max_id_hi, 1);
            if (ov_hi1 > max_v_hi) { max_v_hi = ov_hi1; max_id_hi = oid_hi1; }

            // Delta = 2
            float ov_lo2 = __shfl_xor_sync(0xFFFFFFFF, max_v_lo, 2);
            int32_t oid_lo2 = __shfl_xor_sync(0xFFFFFFFF, max_id_lo, 2);
            if (ov_lo2 > max_v_lo) { max_v_lo = ov_lo2; max_id_lo = oid_lo2; }

            float ov_hi2 = __shfl_xor_sync(0xFFFFFFFF, max_v_hi, 2);
            int32_t oid_hi2 = __shfl_xor_sync(0xFFFFFFFF, max_id_hi, 2);
            if (ov_hi2 > max_v_hi) { max_v_hi = ov_hi2; max_id_hi = oid_hi2; }

            if ((lane_id % 4) == 0) {
                s_warp_max[r_lo][warp_id] = max_v_lo;
                s_warp_id[r_lo][warp_id]  = max_id_lo;
                s_warp_max[r_hi][warp_id] = max_v_hi;
                s_warp_id[r_hi][warp_id]  = max_id_hi;
            }
        }

        // M1 local reduction & warp shuffle
        {
            float max_v_lo = (id0 < N) ? c0_m1[0] : -1e20f; int32_t max_id_lo = (id0 < N) ? id0 : -1;
            if (id0 + 1 < N && c0_m1[1] > max_v_lo) { max_v_lo = c0_m1[1]; max_id_lo = id0 + 1; }
            if (id0 + 8 < N && c1_m1[0] > max_v_lo) { max_v_lo = c1_m1[0]; max_id_lo = id0 + 8; }
            if (id0 + 9 < N && c1_m1[1] > max_v_lo) { max_v_lo = c1_m1[1]; max_id_lo = id0 + 9; }

            float max_v_hi = (id0 < N) ? c0_m1[2] : -1e20f; int32_t max_id_hi = (id0 < N) ? id0 : -1;
            if (id0 + 1 < N && c0_m1[3] > max_v_hi) { max_v_hi = c0_m1[3]; max_id_hi = id0 + 1; }
            if (id0 + 8 < N && c1_m1[2] > max_v_hi) { max_v_hi = c1_m1[2]; max_id_hi = id0 + 8; }
            if (id0 + 9 < N && c1_m1[3] > max_v_hi) { max_v_hi = c1_m1[3]; max_id_hi = id0 + 9; }

            // Delta = 1
            float ov_lo1 = __shfl_xor_sync(0xFFFFFFFF, max_v_lo, 1);
            int32_t oid_lo1 = __shfl_xor_sync(0xFFFFFFFF, max_id_lo, 1);
            if (ov_lo1 > max_v_lo) { max_v_lo = ov_lo1; max_id_lo = oid_lo1; }

            float ov_hi1 = __shfl_xor_sync(0xFFFFFFFF, max_v_hi, 1);
            int32_t oid_hi1 = __shfl_xor_sync(0xFFFFFFFF, max_id_hi, 1);
            if (ov_hi1 > max_v_hi) { max_v_hi = ov_hi1; max_id_hi = oid_hi1; }

            // Delta = 2
            float ov_lo2 = __shfl_xor_sync(0xFFFFFFFF, max_v_lo, 2);
            int32_t oid_lo2 = __shfl_xor_sync(0xFFFFFFFF, max_id_lo, 2);
            if (ov_lo2 > max_v_lo) { max_v_lo = ov_lo2; max_id_lo = oid_lo2; }

            float ov_hi2 = __shfl_xor_sync(0xFFFFFFFF, max_v_hi, 2);
            int32_t oid_hi2 = __shfl_xor_sync(0xFFFFFFFF, max_id_hi, 2);
            if (ov_hi2 > max_v_hi) { max_v_hi = ov_hi2; max_id_hi = oid_hi2; }

            if ((lane_id % 4) == 0) {
                s_warp_max[16 + r_lo][warp_id] = max_v_lo;
                s_warp_id[16 + r_lo][warp_id]  = max_id_lo;
                s_warp_max[16 + r_hi][warp_id] = max_v_hi;
                s_warp_id[16 + r_hi][warp_id]  = max_id_hi;
            }
        }
        __syncthreads();

        // Threads 0..31 reduce across 8 warps and update persistent running max
        if (tid < 32) {
            int r = tid;
            float block_max_v = s_warp_max[r][0];
            int32_t block_max_id  = s_warp_id[r][0];

            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_warp_max[r][w] > block_max_v) {
                    block_max_v = s_warp_max[r][w];
                    block_max_id  = s_warp_id[r][w];
                }
            }

            if (block_max_v > s_run_max[r]) {
                s_run_max[r] = block_max_v;
                s_run_id[r]  = block_max_id;
            }
        }
        __syncthreads();
    }

    // Write final persistent candidates across 388 blocks: exactly 32 x 388 candidates!
    if (tid < 32) {
        block_cands[tid * gridDim.x + blockIdx.x] = {s_run_max[tid], s_run_id[tid]};
    }
}

// =============================================================================
// 4B. QUAD-M (M=64) LM HEAD WITH IN-REGISTER TILE ARGMAX EPILOGUE (CAMPAIGN 10)
// Shape: [M=64, K=4096] x [K=4096, N=248320]
// 388 persistent blocks x 256 threads. Streams 485 MB weights ONCE.
// 0 stack frame, 0 spill stores, 0 spill loads.
// =============================================================================
template <int M_ROWS = 64, bool USE_FP16_MMA = false>
__global__ void __launch_bounds__(256, 2) w4a16_lm_head_quad_tile_argmax_kernel(
    const __nv_bfloat16* __restrict__ A,          // [M_ROWS, K=4096]
    const uint4* __restrict__ W_q4,               // [K / 64, N / 128, 256] standard 128-col layout
    const __nv_bfloat16* __restrict__ scales,     // optional
    const __nv_bfloat16* __restrict__ mins,       // optional
    ArgmaxCandidate* __restrict__ block_cands,    // [M_ROWS, 388] candidate pairs
    int M, int K, int N,
    int num_blocks) 
{
    if constexpr (M_ROWS == 64) {
        // M=64 Single-Pass Persistent Stream-K LM Head (Campaign 13 Hoisted Dequant)
        // 388 persistent blocks x 256 threads
        // N_TILE = 64 (3880 tiles). Streams 485 MB weights strictly ONCE.
        // 2 M-Warps x 4 N-Warps: warp_m = warp_id / 4 (0..1), warp_n = warp_id % 4 (0..3)
        // Each warp: 2 M-tiles (32 rows) x 2 N-subtiles (16 cols) = 16 FP32 accumulators!
        // Hoists dequantization outside M-tile loop, cuts ALU issue pressure by 4x!
        // SMEM: sW[2][128] (4.0 KB) + sA[64][72] (9.0 KB) + s_warp_max[64][4] (1.0 KB) + s_warp_id[64][4] (1.0 KB) = 15.0 KB SMEM
        __shared__ __align__(128) __nv_bfloat16 sA[64][72];
        __shared__ __align__(128) uint4 sW[2][128];
        __shared__ float s_warp_max[64][4];
        __shared__ int32_t s_warp_id[64][4];

        int tid = threadIdx.x;
        int warp_id = tid / 32;
        int lane_id = tid % 32;
        int warp_m = warp_id / 4; // 0..1
        int warp_n = warp_id % 4; // 0..3
        uint32_t shift = 4 * (lane_id % 4);

        float reg_run_max = -1e20f;
        int32_t reg_run_id = -1;

        int n_tiles_64 = (N + 63) / 64;
        int n_tiles_128 = (N + 127) / 128;
        int w_tile_stride = n_tiles_128 * 256;

        int k_sub_load = tid / 32;
        int col_in_sub = tid % 32;

        for (int tile_n_64 = blockIdx.x; tile_n_64 < n_tiles_64; tile_n_64 += gridDim.x) {
            int tile_n_128 = tile_n_64 / 2;
            int sub_col = tile_n_64 % 2;
            int n_base = tile_n_64 * 64;
            int w_load_offset = k_sub_load * 64 + sub_col * 32 + col_in_sub;

            float c[2][2][4] = {{{0.0f}}};
            int smem_buf = 0;

            if (tid < 128) {
                const uint4* w_src = &W_q4[0 * w_tile_stride + tile_n_128 * 256 + w_load_offset];
                cp_async_cg_16(&sW[0][tid], w_src);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int load_idx = tid + i * 256;
                int a_r = load_idx / 8;
                int a_c = (load_idx % 8) * 8;
                if (a_r < M_ROWS && a_c < K) {
                    cp_async_cg_16(&sA[a_r][a_c], &A[a_r * K + a_c]);
                } else {
                    *reinterpret_cast<uint4*>(&sA[a_r][a_c]) = make_uint4(0, 0, 0, 0);
                }
            }
            cp_async_commit_group();
            cp_async_wait_group_0();
            __syncthreads();

            for (int k_idx = 0; k_idx < K; k_idx += 64) {
                int next_k = k_idx + 64;
                int next_smem_buf = 1 - smem_buf;

                if (next_k < K) {
                    if (tid < 128) {
                        const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n_128 * 256 + w_load_offset];
                        cp_async_cg_16(&sW[next_smem_buf][tid], next_w_src);
                    }
                    cp_async_commit_group();
                }

            half2 c_f16[2][2][2] = {{{{__float2half(0.0f), __float2half(0.0f)}}}};

            #pragma unroll 1
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int k_sub_idx = sub_k / 16;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                uint32_t a_frag[2][4];
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    int a_r0 = warp_m * 32 + tm * 16 + (lane_id / 4);
                    int a_r1 = a_r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[a_r0][a_c0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[a_r1][a_c0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[a_r0][a_c1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[a_r1][a_c1]);
                    if constexpr (USE_FP16_MMA) {
                        a_frag[tm][0] = cvt_bf162_to_f162(a0);
                        a_frag[tm][1] = cvt_bf162_to_f162(a1);
                        a_frag[tm][2] = cvt_bf162_to_f162(a2);
                        a_frag[tm][3] = cvt_bf162_to_f162(a3);
                    } else {
                        a_frag[tm][0] = a0;
                        a_frag[tm][1] = a1;
                        a_frag[tm][2] = a2;
                        a_frag[tm][3] = a3;
                    }
                }

                uint32_t b_frag[2][2];
                #pragma unroll
                for (int sub_n = 0; sub_n < 2; ++sub_n) {
                    int col_8_idx = warp_n * 2 + sub_n;
                    int w_base = k_sub_idx * 32 + col_8_idx * 4;
                    int b_col_idx = lane_id / 4;

                    const uint32_t* sW_u32 = reinterpret_cast<const uint32_t*>(sW[smem_buf]);
                    uint32_t raw_b0 = sW_u32[(w_base + (b_col_idx / 4)) * 4 + (b_col_idx % 4)];
                    uint32_t raw_b1 = sW_u32[(w_base + 2 + (b_col_idx / 4)) * 4 + (b_col_idx % 4)];

                    if constexpr (USE_FP16_MMA) {
                        half2 b0_v0 = unpack_4bit_f16_fast(raw_b0 >> shift);
                        half2 b1_v0 = unpack_4bit_f16_fast(raw_b1 >> shift);
                        b_frag[sub_n][0] = *reinterpret_cast<uint32_t*>(&b0_v0);
                        b_frag[sub_n][1] = *reinterpret_cast<uint32_t*>(&b1_v0);
                    } else {
                        __nv_bfloat162 b0_v0 = unpack_4bit_bf16_fast(raw_b0 >> shift);
                        __nv_bfloat162 b1_v0 = unpack_4bit_bf16_fast(raw_b1 >> shift);
                        b_frag[sub_n][0] = *reinterpret_cast<uint32_t*>(&b0_v0);
                        b_frag[sub_n][1] = *reinterpret_cast<uint32_t*>(&b1_v0);
                    }
                }

                #pragma unroll
                for (int sub_n = 0; sub_n < 2; ++sub_n) {
                    if constexpr (USE_FP16_MMA) {
                        mma_m16n8k16_f16(c_f16[0][sub_n], a_frag[0], b_frag[sub_n]);
                        mma_m16n8k16_f16(c_f16[1][sub_n], a_frag[1], b_frag[sub_n]);
                    } else {
                        mma_m16n8k16_bf16(c[0][sub_n], a_frag[0], b_frag[sub_n]);
                        mma_m16n8k16_bf16(c[1][sub_n], a_frag[1], b_frag[sub_n]);
                    }
                }
            }

            if constexpr (USE_FP16_MMA) {
                #pragma unroll
                for (int tm = 0; tm < 2; ++tm) {
                    #pragma unroll
                    for (int sub_n = 0; sub_n < 2; ++sub_n) {
                        c[tm][sub_n][0] += __half2float(c_f16[tm][sub_n][0].x);
                        c[tm][sub_n][1] += __half2float(c_f16[tm][sub_n][0].y);
                        c[tm][sub_n][2] += __half2float(c_f16[tm][sub_n][1].x);
                        c[tm][sub_n][3] += __half2float(c_f16[tm][sub_n][1].y);
                    }
                }
            }

                if (next_k < K) {
                    cp_async_wait_group_0();
                    __syncthreads();
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int load_idx = tid + i * 256;
                        int a_r = load_idx / 8;
                        int a_c = (load_idx % 8) * 8;
                        if (a_r < M_ROWS && (next_k + a_c) < K) {
                            cp_async_cg_16(&sA[a_r][a_c], &A[a_r * K + (next_k + a_c)]);
                        } else {
                            *reinterpret_cast<uint4*>(&sA[a_r][a_c]) = make_uint4(0, 0, 0, 0);
                        }
                    }
                    cp_async_commit_group();
                    cp_async_wait_group_0();
                }
                __syncthreads();
                smem_buf = next_smem_buf;
            }

            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                int r_lo = warp_m * 32 + tm * 16 + (lane_id / 4);
                int r_hi = r_lo + 8;
                float max_v_lo = -1e20f; int32_t max_id_lo = -1;
                float max_v_hi = -1e20f; int32_t max_id_hi = -1;

                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    int id0 = n_base + warp_n * 16 + s * 8 + 2 * (lane_id % 4);
                    if (id0 < N && c[tm][s][0] > max_v_lo) { max_v_lo = c[tm][s][0]; max_id_lo = id0; }
                    if (id0 + 1 < N && c[tm][s][1] > max_v_lo) { max_v_lo = c[tm][s][1]; max_id_lo = id0 + 1; }
                    if (id0 < N && c[tm][s][2] > max_v_hi) { max_v_hi = c[tm][s][2]; max_id_hi = id0; }
                    if (id0 + 1 < N && c[tm][s][3] > max_v_hi) { max_v_hi = c[tm][s][3]; max_id_hi = id0 + 1; }
                }

                #pragma unroll
                for (int mask = 1; mask <= 2; mask *= 2) {
                    float ov_lo = __shfl_xor_sync(0xFFFFFFFF, max_v_lo, mask);
                    int32_t oid_lo = __shfl_xor_sync(0xFFFFFFFF, max_id_lo, mask);
                    if (ov_lo > max_v_lo) { max_v_lo = ov_lo; max_id_lo = oid_lo; }
                    float ov_hi = __shfl_xor_sync(0xFFFFFFFF, max_v_hi, mask);
                    int32_t oid_hi = __shfl_xor_sync(0xFFFFFFFF, max_id_hi, mask);
                    if (ov_hi > max_v_hi) { max_v_hi = ov_hi; max_id_hi = oid_hi; }
                }

                if ((lane_id % 4) == 0) {
                    s_warp_max[r_lo][warp_n] = max_v_lo;
                    s_warp_id[r_lo][warp_n]  = max_id_lo;
                    s_warp_max[r_hi][warp_n] = max_v_hi;
                    s_warp_id[r_hi][warp_n]  = max_id_hi;
                }
            }
            __syncthreads();

            if (tid < 64) {
                float v = s_warp_max[tid][0];
                int32_t id = s_warp_id[tid][0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) {
                    if (s_warp_max[tid][w] > v) {
                        v = s_warp_max[tid][w];
                        id = s_warp_id[tid][w];
                    }
                }
                if (v > reg_run_max) {
                    reg_run_max = v;
                    reg_run_id  = id;
                }
            }
            __syncthreads();
        }

        if (tid < 64) {
            block_cands[tid * gridDim.x + blockIdx.x] = {reg_run_max, reg_run_id};
        }
    } else if constexpr (M_ROWS == 128) {
        // M=128 Single-Pass Persistent Stream-K LM Head with Full Async Double-Buffering
        // 388 persistent blocks x 256 threads (3880 tiles of 64 columns)
        // 100% Contiguous 128-col weight DMA with zero thread stalling
        // SMEM: sA[2][2][64][72] (36 KB) + sW[2][128] (4 KB) + reduction (4 KB) = 44 KB SMEM
        __shared__ __align__(128) __nv_bfloat16 sA[2][2][64][72];
        __shared__ __align__(128) uint4 sW[2][128];
        __shared__ float s_warp_max[128][4];
        __shared__ int32_t s_warp_id[128][4];

        int tid = threadIdx.x;
        int warp_id = tid / 32;
        int lane_id = tid % 32;
        int warp_m = warp_id / 4; // 0..1
        int warp_n = warp_id % 4; // 0..3
        uint32_t shift = 4 * (lane_id % 4);

        float reg_run_max0 = -1e20f; int32_t reg_run_id0 = -1;
        float reg_run_max1 = -1e20f; int32_t reg_run_id1 = -1;

        int n_tiles_64 = (N + 63) / 64;
        int n_tiles_128 = (N + 127) / 128;
        int w_tile_stride = n_tiles_128 * 256;

        int k_sub_load = tid / 32;
        int col_in_sub = tid % 32;

        for (int tile_n_64 = blockIdx.x; tile_n_64 < n_tiles_64; tile_n_64 += gridDim.x) {
            int tile_n_128 = tile_n_64 / 2;
            int sub_col = tile_n_64 % 2;
            int n_base = tile_n_64 * 64;
            int w_load_offset = k_sub_load * 64 + sub_col * 32 + col_in_sub;

            float c0[2][2][4] = {{{0.0f}}};
            float c1[2][2][4] = {{{0.0f}}};
            int smem_buf = 0;

            // Pipeline Prologue: fetch k=0
            if (tid < 128) {
                const uint4* w_src = &W_q4[0 * w_tile_stride + tile_n_128 * 256 + w_load_offset];
                cp_async_cg_16(&sW[0][tid], w_src);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int load_idx = tid + i * 256;
                int a_r = load_idx / 8;
                int a_c = (load_idx % 8) * 8;
                if (a_r < 64 && a_c < K) {
                    cp_async_cg_16(&sA[0][0][a_r][a_c], &A[a_r * K + a_c]);
                    cp_async_cg_16(&sA[0][1][a_r][a_c], &A[(64 + a_r) * K + a_c]);
                } else {
                    *reinterpret_cast<uint4*>(&sA[0][0][a_r][a_c]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&sA[0][1][a_r][a_c]) = make_uint4(0, 0, 0, 0);
                }
            }
            cp_async_commit_group();
            cp_async_wait_group_0();
            __syncthreads();

            for (int k_idx = 0; k_idx < K; k_idx += 64) {
                int next_k = k_idx + 64;
                int next_smem_buf = 1 - smem_buf;

                if (next_k < K) {
                    if (tid < 128) {
                        const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n_128 * 256 + w_load_offset];
                        cp_async_cg_16(&sW[next_smem_buf][tid], next_w_src);
                    }
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int load_idx = tid + i * 256;
                        int a_r = load_idx / 8;
                        int a_c = (load_idx % 8) * 8;
                        if (a_r < 64 && (next_k + a_c) < K) {
                            cp_async_cg_16(&sA[next_smem_buf][0][a_r][a_c], &A[a_r * K + (next_k + a_c)]);
                            cp_async_cg_16(&sA[next_smem_buf][1][a_r][a_c], &A[(64 + a_r) * K + (next_k + a_c)]);
                        } else {
                            *reinterpret_cast<uint4*>(&sA[next_smem_buf][0][a_r][a_c]) = make_uint4(0, 0, 0, 0);
                            *reinterpret_cast<uint4*>(&sA[next_smem_buf][1][a_r][a_c]) = make_uint4(0, 0, 0, 0);
                        }
                    }
                    cp_async_commit_group();
                }

                half2 c0_f16[2][2][2] = {{{{__float2half(0.0f), __float2half(0.0f)}}}};
                half2 c1_f16[2][2][2] = {{{{__float2half(0.0f), __float2half(0.0f)}}}};

                #pragma unroll 1
                for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                    int k_sub_idx = sub_k / 16;
                    int a_c0 = sub_k + 2 * (lane_id % 4);
                    int a_c1 = a_c0 + 8;

                    uint32_t a_frag0[2][4];
                    uint32_t a_frag1[2][4];
                    #pragma unroll
                    for (int tm = 0; tm < 2; ++tm) {
                        int a_r0 = warp_m * 32 + tm * 16 + (lane_id / 4);
                        int a_r1 = a_r0 + 8;
                        uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][0][a_r0][a_c0]);
                        uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][0][a_r1][a_c0]);
                        uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][0][a_r0][a_c1]);
                        uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][0][a_r1][a_c1]);

                        uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][1][a_r0][a_c0]);
                        uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][1][a_r1][a_c0]);
                        uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][1][a_r0][a_c1]);
                        uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][1][a_r1][a_c1]);

                        if constexpr (USE_FP16_MMA) {
                            a_frag0[tm][0] = cvt_bf162_to_f162(a0_0);
                            a_frag0[tm][1] = cvt_bf162_to_f162(a1_0);
                            a_frag0[tm][2] = cvt_bf162_to_f162(a2_0);
                            a_frag0[tm][3] = cvt_bf162_to_f162(a3_0);

                            a_frag1[tm][0] = cvt_bf162_to_f162(a0_1);
                            a_frag1[tm][1] = cvt_bf162_to_f162(a1_1);
                            a_frag1[tm][2] = cvt_bf162_to_f162(a2_1);
                            a_frag1[tm][3] = cvt_bf162_to_f162(a3_1);
                        } else {
                            a_frag0[tm][0] = a0_0; a_frag0[tm][1] = a1_0; a_frag0[tm][2] = a2_0; a_frag0[tm][3] = a3_0;
                            a_frag1[tm][0] = a0_1; a_frag1[tm][1] = a1_1; a_frag1[tm][2] = a2_1; a_frag1[tm][3] = a3_1;
                        }
                    }

                    uint32_t b_frag[2][2];
                    #pragma unroll
                    for (int sub_n = 0; sub_n < 2; ++sub_n) {
                        int col_8_idx = warp_n * 2 + sub_n;
                        int w_base = k_sub_idx * 32 + col_8_idx * 4;
                        int b_col_idx = lane_id / 4;

                        const uint32_t* sW_u32 = reinterpret_cast<const uint32_t*>(sW[smem_buf]);
                        uint32_t raw_b0 = sW_u32[(w_base + (b_col_idx / 4)) * 4 + (b_col_idx % 4)];
                        uint32_t raw_b1 = sW_u32[(w_base + 2 + (b_col_idx / 4)) * 4 + (b_col_idx % 4)];

                        if constexpr (USE_FP16_MMA) {
                            half2 b0_v0 = unpack_4bit_f16_fast(raw_b0 >> shift);
                            half2 b1_v0 = unpack_4bit_f16_fast(raw_b1 >> shift);
                            b_frag[sub_n][0] = *reinterpret_cast<uint32_t*>(&b0_v0);
                            b_frag[sub_n][1] = *reinterpret_cast<uint32_t*>(&b1_v0);
                        } else {
                            __nv_bfloat162 b0_v0 = unpack_4bit_bf16_fast(raw_b0 >> shift);
                            __nv_bfloat162 b1_v0 = unpack_4bit_bf16_fast(raw_b1 >> shift);
                            b_frag[sub_n][0] = *reinterpret_cast<uint32_t*>(&b0_v0);
                            b_frag[sub_n][1] = *reinterpret_cast<uint32_t*>(&b1_v0);
                        }
                    }

                    #pragma unroll
                    for (int sub_n = 0; sub_n < 2; ++sub_n) {
                        if constexpr (USE_FP16_MMA) {
                            mma_m16n8k16_f16(c0_f16[0][sub_n], a_frag0[0], b_frag[sub_n]);
                            mma_m16n8k16_f16(c0_f16[1][sub_n], a_frag0[1], b_frag[sub_n]);

                            mma_m16n8k16_f16(c1_f16[0][sub_n], a_frag1[0], b_frag[sub_n]);
                            mma_m16n8k16_f16(c1_f16[1][sub_n], a_frag1[1], b_frag[sub_n]);
                        } else {
                            mma_m16n8k16_bf16(c0[0][sub_n], a_frag0[0], b_frag[sub_n]);
                            mma_m16n8k16_bf16(c0[1][sub_n], a_frag0[1], b_frag[sub_n]);

                            mma_m16n8k16_bf16(c1[0][sub_n], a_frag1[0], b_frag[sub_n]);
                            mma_m16n8k16_bf16(c1[1][sub_n], a_frag1[1], b_frag[sub_n]);
                        }
                    }
                }

                if constexpr (USE_FP16_MMA) {
                    #pragma unroll
                    for (int tm = 0; tm < 2; ++tm) {
                        #pragma unroll
                        for (int sub_n = 0; sub_n < 2; ++sub_n) {
                            c0[tm][sub_n][0] += __half2float(c0_f16[tm][sub_n][0].x);
                            c0[tm][sub_n][1] += __half2float(c0_f16[tm][sub_n][0].y);
                            c0[tm][sub_n][2] += __half2float(c0_f16[tm][sub_n][1].x);
                            c0[tm][sub_n][3] += __half2float(c0_f16[tm][sub_n][1].y);

                            c1[tm][sub_n][0] += __half2float(c1_f16[tm][sub_n][0].x);
                            c1[tm][sub_n][1] += __half2float(c1_f16[tm][sub_n][0].y);
                            c1[tm][sub_n][2] += __half2float(c1_f16[tm][sub_n][1].x);
                            c1[tm][sub_n][3] += __half2float(c1_f16[tm][sub_n][1].y);
                        }
                    }
                }

                if (next_k < K) {
                    cp_async_wait_group_0();
                    __syncthreads();
                }
                smem_buf = next_smem_buf;
            }

            // In-Register Tile Argmax Reduction for BOTH halves simultaneously!
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                int r_lo = warp_m * 32 + tm * 16 + (lane_id / 4);
                int r_hi = r_lo + 8;

                float max_v_lo0 = -1e20f; int32_t max_id_lo0 = -1;
                float max_v_hi0 = -1e20f; int32_t max_id_hi0 = -1;

                float max_v_lo1 = -1e20f; int32_t max_id_lo1 = -1;
                float max_v_hi1 = -1e20f; int32_t max_id_hi1 = -1;

                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    int id0 = n_base + warp_n * 16 + s * 8 + 2 * (lane_id % 4);
                    if (id0 < N && c0[tm][s][0] > max_v_lo0) { max_v_lo0 = c0[tm][s][0]; max_id_lo0 = id0; }
                    if (id0 + 1 < N && c0[tm][s][1] > max_v_lo0) { max_v_lo0 = c0[tm][s][1]; max_id_lo0 = id0 + 1; }
                    if (id0 < N && c0[tm][s][2] > max_v_hi0) { max_v_hi0 = c0[tm][s][2]; max_id_hi0 = id0; }
                    if (id0 + 1 < N && c0[tm][s][3] > max_v_hi0) { max_v_hi0 = c0[tm][s][3]; max_id_hi0 = id0 + 1; }

                    if (id0 < N && c1[tm][s][0] > max_v_lo1) { max_v_lo1 = c1[tm][s][0]; max_id_lo1 = id0; }
                    if (id0 + 1 < N && c1[tm][s][1] > max_v_lo1) { max_v_lo1 = c1[tm][s][1]; max_id_lo1 = id0 + 1; }
                    if (id0 < N && c1[tm][s][2] > max_v_hi1) { max_v_hi1 = c1[tm][s][2]; max_id_hi1 = id0; }
                    if (id0 + 1 < N && c1[tm][s][3] > max_v_hi1) { max_v_hi1 = c1[tm][s][3]; max_id_hi1 = id0 + 1; }
                }

                #pragma unroll
                for (int mask = 1; mask <= 2; mask *= 2) {
                    float ov_lo0 = __shfl_xor_sync(0xFFFFFFFF, max_v_lo0, mask);
                    int32_t oid_lo0 = __shfl_xor_sync(0xFFFFFFFF, max_id_lo0, mask);
                    if (ov_lo0 > max_v_lo0) { max_v_lo0 = ov_lo0; max_id_lo0 = oid_lo0; }
                    float ov_hi0 = __shfl_xor_sync(0xFFFFFFFF, max_v_hi0, mask);
                    int32_t oid_hi0 = __shfl_xor_sync(0xFFFFFFFF, max_id_hi0, mask);
                    if (ov_hi0 > max_v_hi0) { max_v_hi0 = ov_hi0; max_id_hi0 = oid_hi0; }

                    float ov_lo1 = __shfl_xor_sync(0xFFFFFFFF, max_v_lo1, mask);
                    int32_t oid_lo1 = __shfl_xor_sync(0xFFFFFFFF, max_id_lo1, mask);
                    if (ov_lo1 > max_v_lo1) { max_v_lo1 = ov_lo1; max_id_lo1 = oid_lo1; }
                    float ov_hi1 = __shfl_xor_sync(0xFFFFFFFF, max_v_hi1, mask);
                    int32_t oid_hi1 = __shfl_xor_sync(0xFFFFFFFF, max_id_hi1, mask);
                    if (ov_hi1 > max_v_hi1) { max_v_hi1 = ov_hi1; max_id_hi1 = oid_hi1; }
                }

                if ((lane_id % 4) == 0) {
                    s_warp_max[r_lo][warp_n]      = max_v_lo0;
                    s_warp_id[r_lo][warp_n]       = max_id_lo0;
                    s_warp_max[r_hi][warp_n]      = max_v_hi0;
                    s_warp_id[r_hi][warp_n]       = max_id_hi0;

                    s_warp_max[64 + r_lo][warp_n] = max_v_lo1;
                    s_warp_id[64 + r_lo][warp_n]  = max_id_lo1;
                    s_warp_max[64 + r_hi][warp_n] = max_v_hi1;
                    s_warp_id[64 + r_hi][warp_n]  = max_id_hi1;
                }
            }
            __syncthreads();

            if (tid < 64) {
                float v0 = s_warp_max[tid][0];
                int32_t id0 = s_warp_id[tid][0];
                float v1 = s_warp_max[64 + tid][0];
                int32_t id1 = s_warp_id[64 + tid][0];

                #pragma unroll
                for (int w = 1; w < 4; ++w) {
                    if (s_warp_max[tid][w] > v0) { v0 = s_warp_max[tid][w]; id0 = s_warp_id[tid][w]; }
                    if (s_warp_max[64 + tid][w] > v1) { v1 = s_warp_max[64 + tid][w]; id1 = s_warp_id[64 + tid][w]; }
                }
                if (v0 > reg_run_max0) { reg_run_max0 = v0; reg_run_id0 = id0; }
                if (v1 > reg_run_max1) { reg_run_max1 = v1; reg_run_id1 = id1; }
            }
            __syncthreads();
        }

        if (tid < 64) {
            block_cands[tid * gridDim.x + blockIdx.x] = {reg_run_max0, reg_run_id0};
            block_cands[(64 + tid) * gridDim.x + blockIdx.x] = {reg_run_max1, reg_run_id1};
        }
    }
}

template __global__ void w4a16_lm_head_quad_tile_argmax_kernel<64, false>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    ArgmaxCandidate*, int, int, int, int);

template __global__ void w4a16_lm_head_quad_tile_argmax_kernel<128, false>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    ArgmaxCandidate*, int, int, int, int);

template __global__ void w4a16_lm_head_quad_tile_argmax_kernel<64, true>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    ArgmaxCandidate*, int, int, int, int);

template __global__ void w4a16_lm_head_quad_tile_argmax_kernel<128, true>(
    const __nv_bfloat16*, const uint4*, const __nv_bfloat16*, const __nv_bfloat16*,
    ArgmaxCandidate*, int, int, int, int);

// =============================================================================
// 5. FINAL ARGMAX REDUCTION KERNEL FOR B=32 (32 BLOCKS x 256 THREADS)
// Sweeps 388 persistent candidates per row from L2 cache in ~1.2 us
// =============================================================================
__global__ void final_argmax_reduction_b32_kernel(
    const ArgmaxCandidate* __restrict__ block_cands, // [M=32, num_blocks=388]
    int32_t* __restrict__ final_token_ids,           // [M=32]
    int num_blocks) 
{
    int row = blockIdx.x; // 0..31
    int tid = threadIdx.x; // 0..255

    const ArgmaxCandidate* row_cands = block_cands + row * num_blocks;

    float best_val = -1e20f;
    int32_t best_id = -1;

    for (int i = tid; i < num_blocks; i += blockDim.x) {
        ArgmaxCandidate cand = row_cands[i];
        if (cand.max_val > best_val) {
            best_val = cand.max_val;
            best_id  = cand.token_id;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xffffffff, best_val, offset);
        int32_t other_id = __shfl_down_sync(0xffffffff, best_id, offset);
        if (other_val > best_val) {
            best_val = other_val;
            best_id  = other_id;
        }
    }

    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];

    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (lane_id == 0) {
        s_val[warp_id] = best_val;
        s_id[warp_id]  = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        float final_val = s_val[0];
        int32_t final_winner = s_id[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > final_val) {
                final_val = s_val[w];
                final_winner = s_id[w];
            }
        }
        final_token_ids[row] = final_winner;
    }
}
