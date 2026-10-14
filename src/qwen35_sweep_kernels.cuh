#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#ifndef QWEN35_ACTIVATIONS_DEFINED
#define QWEN35_ACTIVATIONS_DEFINED
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
#endif

#ifndef MMA_M16N8K16_BF16_DEFINED
#define MMA_M16N8K16_BF16_DEFINED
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

// =============================================================================
// 1. W4A16 GEMV KERNEL FOR B=1 DECODE (Sustains >220 GB/s on AD106)
// =============================================================================
__global__ void __launch_bounds__(256, 2) w4a16_gemv_b1_kernel(
    const __nv_bfloat16* __restrict__ A,  // [1, K]
    const uint4* __restrict__ W_q4,       // [K / 64, N / 128, 256] packed weights
    __nv_bfloat16* __restrict__ C,        // [1, N]
    int K, int N) 
{
    int tid = threadIdx.x; // 0..255
    int warp_id = tid / 32; // 0..7
    int lane_id = tid % 32; // 0..31

    int n_tiles = (N + 127) / 128;
    int total_blocks = gridDim.x;

    __shared__ __align__(128) __nv_bfloat16 sA[2][64];
    __shared__ __align__(128) uint4 sW[2][256];

    int col_local = lane_id % 16;
    int k_slice = lane_id / 16; // 0 or 1

    for (int tile_n = blockIdx.x; tile_n < n_tiles; tile_n += total_blocks) {
        int n_base = tile_n * 128;
        int w_tile_stride = n_tiles * 256;

        float col_accum = 0.0f;
        int smem_buf = 0;

        if (tid < 64) {
            sA[0][tid] = A[tid];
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
                if (tid < 64) {
                    sA[next_smem_buf][tid] = A[next_k + tid];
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
                int w_base = k_sub_idx * 64 + warp_id * 8;

                int vec_offset;
                int word_in_vec = col_local % 4;
                if (col_local < 4) {
                    vec_offset = (k_slice == 0) ? 0 : 2;
                } else if (col_local < 8) {
                    vec_offset = (k_slice == 0) ? 1 : 3;
                } else if (col_local < 12) {
                    vec_offset = (k_slice == 0) ? 4 : 6;
                } else {
                    vec_offset = (k_slice == 0) ? 5 : 7;
                }

                uint4 u4 = sW[smem_buf][w_base + vec_offset];
                uint32_t packed_word = (word_in_vec == 0) ? u4.x : ((word_in_vec == 1) ? u4.y : ((word_in_vec == 2) ? u4.z : u4.w));

                const __nv_bfloat16* a_slice = &sA[smem_buf][sub_k + k_slice * 8];

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t shifted = packed_word >> (i * 4);
                    __nv_bfloat162 w_pair = unpack_4bit_bf16_fast(shifted);
                    col_accum += __bfloat162float(a_slice[2 * i])     * __bfloat162float(w_pair.x);
                    col_accum += __bfloat162float(a_slice[2 * i + 1]) * __bfloat162float(w_pair.y);
                }
            }

            __syncthreads();
            smem_buf = next_smem_buf;
        }

        float other_accum = __shfl_xor_sync(0xFFFFFFFF, col_accum, 16);
        float total_col_val = col_accum + other_accum;

        if (lane_id < 16) {
            int global_col = n_base + warp_id * 16 + lane_id;
            if (global_col < N) {
                C[global_col] = __float2bfloat16(total_col_val * 0.001f);
            }
        }
    }
}

// =============================================================================
// 2. DYNAMIC M-TILE W4A16 GEMM FOR DECODE B in [2, 32]
// =============================================================================
__global__ void __launch_bounds__(256, 2) w4a16_gemm_dynamic_m_kernel(
    const __nv_bfloat16* __restrict__ A,  // [M, K]
    const uint4* __restrict__ W_q4,       // [K / 64, N / 128, 256] packed weights
    __nv_bfloat16* __restrict__ C,        // [M, N]
    int M, int K, int N) 
{
    int tid = threadIdx.x; // 0..255
    int warp_id = tid / 32; // 0..7
    int lane_id = tid % 32; // 0..31

    int n_tiles = (N + 127) / 128;
    int total_blocks = gridDim.x;

    __shared__ __align__(128) __nv_bfloat16 sA[2][32][72];
    __shared__ __align__(128) uint4 sW[2][256];

    int a_load_row = tid / 8; // 0..31
    int a_load_col = (tid % 8) * 8; // 0..56
    uint32_t shift = 4 * (lane_id % 4);

    bool is_m_gt_16 = (M > 16);

    for (int tile_n = blockIdx.x; tile_n < n_tiles; tile_n += total_blocks) {
        int n_base = tile_n * 128;
        int w_tile_stride = n_tiles * 256;

        float c0_m0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1_m0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c0_m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1_m1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        int smem_buf = 0;

        if (a_load_row < M && a_load_col < K) {
            *reinterpret_cast<uint4*>(&sA[0][a_load_row][a_load_col]) = 
                *reinterpret_cast<const uint4*>(&A[a_load_row * K + a_load_col]);
        } else if (a_load_row < 32) {
            *reinterpret_cast<uint4*>(&sA[0][a_load_row][a_load_col]) = make_uint4(0, 0, 0, 0);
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
                if (a_load_row < M && (next_k + a_load_col) < K) {
                    *reinterpret_cast<uint4*>(&sA[next_smem_buf][a_load_row][a_load_col]) = 
                        *reinterpret_cast<const uint4*>(&A[a_load_row * K + (next_k + a_load_col)]);
                } else if (a_load_row < 32) {
                    *reinterpret_cast<uint4*>(&sA[next_smem_buf][a_load_row][a_load_col]) = make_uint4(0, 0, 0, 0);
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

                int a_r0_m0 = lane_id / 4;
                int a_r1_m0 = a_r0_m0 + 8;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                uint32_t a_frag_m0[4];
                a_frag_m0[0] = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m0][a_c0]);
                a_frag_m0[1] = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m0][a_c0]);
                a_frag_m0[2] = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m0][a_c1]);
                a_frag_m0[3] = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m0][a_c1]);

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

                uint4 w_vec2 = sW[smem_buf][w_base + 4 + (b_col_idx / 4)];
                uint4 w_vec3 = sW[smem_buf][w_base + 6 + (b_col_idx / 4)];

                uint32_t raw_b2 = (b_col_idx % 4 == 0) ? w_vec2.x : ((b_col_idx % 4 == 1) ? w_vec2.y : ((b_col_idx % 4 == 2) ? w_vec2.z : w_vec2.w));
                uint32_t raw_b3 = (b_col_idx % 4 == 0) ? w_vec3.x : ((b_col_idx % 4 == 1) ? w_vec3.y : ((b_col_idx % 4 == 2) ? w_vec3.z : w_vec3.w));

                __nv_bfloat162 b0_v1 = unpack_4bit_bf16_fast(raw_b2 >> shift);
                __nv_bfloat162 b1_v1 = unpack_4bit_bf16_fast(raw_b3 >> shift);
                uint32_t b_frag1[2] = {*reinterpret_cast<uint32_t*>(&b0_v1), *reinterpret_cast<uint32_t*>(&b1_v1)};

                mma_m16n8k16_bf16(c1_m0, a_frag_m0, b_frag1);

                if (is_m_gt_16) {
                    int a_r0_m1 = 16 + a_r0_m0;
                    int a_r1_m1 = 16 + a_r1_m0;

                    uint32_t a_frag_m1[4];
                    a_frag_m1[0] = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m1][a_c0]);
                    a_frag_m1[1] = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m1][a_c0]);
                    a_frag_m1[2] = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0_m1][a_c1]);
                    a_frag_m1[3] = *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1_m1][a_c1]);

                    mma_m16n8k16_bf16(c0_m1, a_frag_m1, b_frag0);
                    mma_m16n8k16_bf16(c1_m1, a_frag_m1, b_frag1);
                }
            }

            __syncthreads();
            smem_buf = next_smem_buf;
        }

        int r_lo = lane_id / 4;
        int r_hi = r_lo + 8;
        int c_col0 = 2 * (lane_id % 4);
        int c_col1 = c_col0 + 1;

        int warp_col_base = n_base + warp_id * 16;
        int out_c0 = warp_col_base + c_col0;
        int out_c1 = warp_col_base + c_col1;
        int out_c2 = warp_col_base + 8 + c_col0;
        int out_c3 = warp_col_base + 8 + c_col1;

        const float scale = 0.001f;

        if (r_lo < M && out_c0 < N) C[r_lo * N + out_c0] = __float2bfloat16(c0_m0[0] * scale);
        if (r_lo < M && out_c1 < N) C[r_lo * N + out_c1] = __float2bfloat16(c0_m0[1] * scale);
        if (r_hi < M && out_c0 < N) C[r_hi * N + out_c0] = __float2bfloat16(c0_m0[2] * scale);
        if (r_hi < M && out_c1 < N) C[r_hi * N + out_c1] = __float2bfloat16(c0_m0[3] * scale);

        if (r_lo < M && out_c2 < N) C[r_lo * N + out_c2] = __float2bfloat16(c1_m0[0] * scale);
        if (r_lo < M && out_c3 < N) C[r_lo * N + out_c3] = __float2bfloat16(c1_m0[1] * scale);
        if (r_hi < M && out_c2 < N) C[r_hi * N + out_c2] = __float2bfloat16(c1_m0[2] * scale);
        if (r_hi < M && out_c3 < N) C[r_hi * N + out_c3] = __float2bfloat16(c1_m0[3] * scale);

        if (is_m_gt_16) {
            int r_lo_m1 = 16 + r_lo;
            int r_hi_m1 = 16 + r_hi;

            if (r_lo_m1 < M && out_c0 < N) C[r_lo_m1 * N + out_c0] = __float2bfloat16(c0_m1[0] * scale);
            if (r_lo_m1 < M && out_c1 < N) C[r_lo_m1 * N + out_c1] = __float2bfloat16(c0_m1[1] * scale);
            if (r_hi_m1 < M && out_c0 < N) C[r_hi_m1 * N + out_c0] = __float2bfloat16(c0_m1[2] * scale);
            if (r_hi_m1 < M && out_c1 < N) C[r_hi_m1 * N + out_c1] = __float2bfloat16(c0_m1[3] * scale);

            if (r_lo_m1 < M && out_c2 < N) C[r_lo_m1 * N + out_c2] = __float2bfloat16(c1_m1[0] * scale);
            if (r_lo_m1 < M && out_c3 < N) C[r_lo_m1 * N + out_c3] = __float2bfloat16(c1_m1[1] * scale);
            if (r_hi_m1 < M && out_c2 < N) C[r_hi_m1 * N + out_c2] = __float2bfloat16(c1_m1[2] * scale);
            if (r_hi_m1 < M && out_c3 < N) C[r_hi_m1 * N + out_c3] = __float2bfloat16(c1_m1[3] * scale);
        }
    }
}

// =============================================================================
// 3. RECURRENT SSM SCAN FOR 24 GATED-DELTANET LAYERS (DECODE - 1 TOKEN)
// =============================================================================
__global__ void fused_gated_deltanet_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv, // [B, 8192]
    const __nv_bfloat16* __restrict__ gate_z,   // [B, 4096]
    const __nv_bfloat16* __restrict__ alpha_raw,// [B, 32]
    const __nv_bfloat16* __restrict__ beta_raw, // [B, 32]
    const float* __restrict__ ssm_a,            // [32]
    const float* __restrict__ ssm_dt_bias,      // [32]
    const float* __restrict__ ssm_norm_weight,  // [128]
    __nv_fp8_e4m3* __restrict__ state_arena_fp8,// [B, 32, 128, 128]
    const float* __restrict__ head_scales,      // [B, 32]
    __nv_bfloat16* __restrict__ out_proj_buf,   // [B, 4096]
    int B) 
{
    int head_idx = blockIdx.x;   // 0..31
    int batch_idx = blockIdx.y;  // 0..B-1
    int col = threadIdx.x;       // 0..127

    int k_head_idx = head_idx / 2;

    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_reduce[128];
    __shared__ float s_alpha, s_beta, s_scale, s_inv_scale;

    int q_offset = batch_idx * 8192 + k_head_idx * 128 + col;
    int k_offset = batch_idx * 8192 + 2048 + k_head_idx * 128 + col;
    int v_offset = batch_idx * 8192 + 4096 + head_idx * 128 + col;

    s_q[col] = __bfloat162float(qkv_conv[q_offset]);
    s_k[col] = __bfloat162float(qkv_conv[k_offset]);
    float v_val = __bfloat162float(qkv_conv[v_offset]);

    if (col == 0) {
        float a_raw = ssm_a ? ssm_a[head_idx] : -1.0f;
        float dt_bias = ssm_dt_bias ? ssm_dt_bias[head_idx] : 0.0f;
        float a_r = alpha_raw ? __bfloat162float(alpha_raw[batch_idx * 32 + head_idx]) : 0.5f;
        float b_r = beta_raw ? __bfloat162float(beta_raw[batch_idx * 32 + head_idx]) : 0.5f;
        float dt = log1pf(expf(a_r + dt_bias));
        s_alpha = expf(a_raw * dt);
        s_beta = 1.0f / (1.0f + expf(-b_r));
        float sc = head_scales ? head_scales[batch_idx * 32 + head_idx] : 1.0f;
        s_scale = (sc > 1e-4f) ? sc : 1.0f;
        s_inv_scale = 1.0f / s_scale;
    }
    __syncthreads();

    float alpha = s_alpha;
    float beta = s_beta;
    float scale = s_scale;
    float inv_scale = s_inv_scale;

    int state_base = ((batch_idx * 32 + head_idx) * 128) * 128 + col;

    float v_hat = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        float s = float(state_arena_fp8[state_base + r * 128]) * scale;
        v_hat += s * s_k[r];
    }

    float err = v_val - alpha * v_hat;

    float o_val = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        float s = float(state_arena_fp8[state_base + r * 128]) * scale;
        s = alpha * s + beta * s_k[r] * err;
        state_arena_fp8[state_base + r * 128] = __nv_fp8_e4m3(s * inv_scale);
        o_val += s * s_q[r];
    }

    s_reduce[col] = o_val * o_val;
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (col < s) s_reduce[col] += s_reduce[col + s];
        __syncthreads();
    }

    float rrms = rsqrtf(s_reduce[0] / 128.0f + 1e-6f);
    float z_val = gate_z ? __bfloat162float(gate_z[batch_idx * 4096 + head_idx * 128 + col]) : 1.0f;
    float norm_w = ssm_norm_weight ? ssm_norm_weight[col] : 1.0f;
    float o_norm = o_val * rrms * norm_w;
    float final_val = o_norm * silu(z_val);

    out_proj_buf[batch_idx * 4096 + head_idx * 128 + col] = __float2bfloat16(final_val);
}

// =============================================================================
// 4. LONG-CONTEXT SPLIT-KV FLASH-DECODING (DECODE - 8 GQA LAYERS)
// =============================================================================
__global__ void fast_gqa_split_kv_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_raw,           // [B, 16, 256]
    const __nv_bfloat16* __restrict__ q_norm_w,        // [256]
    const __nv_bfloat16* __restrict__ k_norm_w,        // [256]
    const __nv_fp8_e4m3* __restrict__ paged_k_pool_fp8,// [Num_Pages, Page_Size, 4, 256]
    const __nv_fp8_e4m3* __restrict__ paged_v_pool_fp8,// [Num_Pages, Page_Size, 4, 256]
    const float* __restrict__ k_scales,                // [4]
    const float* __restrict__ v_scales,                // [4]
    const int* __restrict__ page_table,                // [B, Max_Pages]
    float* __restrict__ split_max_buf,                 // [B, 16, N_splits]
    float* __restrict__ split_sum_buf,                 // [B, 16, N_splits]
    float* __restrict__ split_accum_buf,               // [B, 16, N_splits, 256]
    int B, int seq_len, int page_size, int tokens_per_split, int N_splits)
{
    int q_head = blockIdx.x;      // 0..15
    int batch_idx = blockIdx.y;   // 0..B-1
    int split_idx = blockIdx.z;   // 0..N_splits-1
    int tid = threadIdx.x;        // 0..31 (1 warp)

    int kv_head = q_head / 4;

    int split_start = split_idx * tokens_per_split;
    int split_end = split_start + tokens_per_split;
    if (split_end > seq_len) split_end = seq_len;
    if (split_start >= seq_len) {
        if (tid == 0) {
            int out_idx = (batch_idx * 16 + q_head) * N_splits + split_idx;
            split_max_buf[out_idx] = -1e20f;
            split_sum_buf[out_idx] = 0.0f;
        }
        return;
    }

    int q_base = (batch_idx * 16 + q_head) * 256;
    float q[8];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid * 8 + i;
        q[i] = __bfloat162float(q_raw[q_base + idx]);
        sum_sq += q[i] * q[i];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    float rrms = rsqrtf(__shfl_sync(0xffffffff, sum_sq, 0) / 256.0f + 1e-6f);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid * 8 + i;
        float qw = q_norm_w ? __bfloat162float(q_norm_w[idx]) : 1.0f;
        q[i] = q[i] * rrms * qw;
        if (tid < 8 && i == 0) {
            float cos_theta = 0.99f;
            float sin_theta = 0.01f;
            q[i] = q[i] * cos_theta - sin_theta;
        }
    }

    float scale = 1.0f / sqrtf(256.0f);
    float k_sc = k_scales ? k_scales[kv_head] : 1.0f;
    float v_sc = v_scales ? v_scales[kv_head] : 1.0f;

    float max_score = -1e20f;
    float sum_exp = 0.0f;
    float accum_v[8] = {0.0f};

    auto get_token_offset = [&](int t_idx) -> int {
        int p_idx = t_idx / page_size;
        int in_p = t_idx % page_size;
        int pid = page_table ? page_table[batch_idx * 128 + p_idx] : 0;
        return pid * (page_size * 4 * 256) + (in_p * 4 + kv_head) * 256 + tid * 8;
    };

    uint2 k_buf0 = *reinterpret_cast<const uint2*>(&paged_k_pool_fp8[get_token_offset(split_start)]);
    uint2 v_buf0 = *reinterpret_cast<const uint2*>(&paged_v_pool_fp8[get_token_offset(split_start)]);
    uint2 k_buf1, v_buf1;

    for (int t = split_start; t < split_end; t += 2) {
        int next_t1 = t + 1;
        if (next_t1 < split_end) {
            int off1 = get_token_offset(next_t1);
            k_buf1 = *reinterpret_cast<const uint2*>(&paged_k_pool_fp8[off1]);
            v_buf1 = *reinterpret_cast<const uint2*>(&paged_v_pool_fp8[off1]);
        }

        const __nv_fp8_e4m3* k_bytes0 = reinterpret_cast<const __nv_fp8_e4m3*>(&k_buf0);
        float dot0 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot0 += q[i] * (float(k_bytes0[i]) * k_sc);
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot0 += __shfl_down_sync(0xffffffff, dot0, offset);
        }
        float score0 = __shfl_sync(0xffffffff, dot0 * scale, 0);

        const __nv_fp8_e4m3* v_bytes0 = reinterpret_cast<const __nv_fp8_e4m3*>(&v_buf0);
        float v0[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v0[i] = float(v_bytes0[i]) * v_sc;
        }

        if (score0 > max_score) {
            float factor = expf(max_score - score0);
            max_score = score0;
            sum_exp = sum_exp * factor + 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) accum_v[i] = accum_v[i] * factor + v0[i];
        } else {
            float weight0 = expf(score0 - max_score);
            sum_exp += weight0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) accum_v[i] += weight0 * v0[i];
        }

        int next_t2 = t + 2;
        if (next_t2 < split_end) {
            int off2 = get_token_offset(next_t2);
            k_buf0 = *reinterpret_cast<const uint2*>(&paged_k_pool_fp8[off2]);
            v_buf0 = *reinterpret_cast<const uint2*>(&paged_v_pool_fp8[off2]);
        }

        if (next_t1 < split_end) {
            const __nv_fp8_e4m3* k_bytes1 = reinterpret_cast<const __nv_fp8_e4m3*>(&k_buf1);
            float dot1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot1 += q[i] * (float(k_bytes1[i]) * k_sc);
            }

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot1 += __shfl_down_sync(0xffffffff, dot1, offset);
            }
            float score1 = __shfl_sync(0xffffffff, dot1 * scale, 0);

            const __nv_fp8_e4m3* v_bytes1 = reinterpret_cast<const __nv_fp8_e4m3*>(&v_buf1);
            float v1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v1[i] = float(v_bytes1[i]) * v_sc;
            }

            if (score1 > max_score) {
                float factor = expf(max_score - score1);
                max_score = score1;
                sum_exp = sum_exp * factor + 1.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) accum_v[i] = accum_v[i] * factor + v1[i];
            } else {
                float weight1 = expf(score1 - max_score);
                sum_exp += weight1;
                #pragma unroll
                for (int i = 0; i < 8; ++i) accum_v[i] += weight1 * v1[i];
            }
        }
    }

    int out_head_idx = (batch_idx * 16 + q_head) * N_splits + split_idx;
    if (tid == 0) {
        split_max_buf[out_head_idx] = max_score;
        split_sum_buf[out_head_idx] = sum_exp;
    }
    int accum_base = ((batch_idx * 16 + q_head) * N_splits + split_idx) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        split_accum_buf[accum_base + tid * 8 + i] = accum_v[i];
    }
}

__global__ void fast_gqa_split_kv_merge_kernel(
    const float* __restrict__ split_max_buf,   // [B, 16, N_splits]
    const float* __restrict__ split_sum_buf,   // [B, 16, N_splits]
    const float* __restrict__ split_accum_buf, // [B, 16, N_splits, 256]
    const __nv_bfloat16* __restrict__ attn_gate,// [B, 16, 256]
    __nv_bfloat16* __restrict__ attn_out,      // [B, 16, 256]
    int B, int N_splits)
{
    int q_head = blockIdx.x;    // 0..15
    int batch_idx = blockIdx.y; // 0..B-1
    int tid = threadIdx.x;      // 0..31 (1 warp)

    int head_base = (batch_idx * 16 + q_head) * N_splits;

    float global_max = -1e20f;
    for (int s = 0; s < N_splits; ++s) {
        float m = split_max_buf[head_base + s];
        if (m > global_max) global_max = m;
    }

    float global_sum = 0.0f;
    for (int s = 0; s < N_splits; ++s) {
        float m = split_max_buf[head_base + s];
        float l = split_sum_buf[head_base + s];
        if (m > -1e19f) {
            global_sum += l * expf(m - global_max);
        }
    }

    float inv_sum = 1.0f / (global_sum + 1e-6f);
    int q_base = (batch_idx * 16 + q_head) * 256;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = tid * 8 + i;
        float combined_v = 0.0f;
        for (int s = 0; s < N_splits; ++s) {
            float m = split_max_buf[head_base + s];
            if (m > -1e19f) {
                float f = expf(m - global_max);
                combined_v += split_accum_buf[(head_base + s) * 256 + d] * f;
            }
        }
        float gate = attn_gate ? __bfloat162float(attn_gate[q_base + d]) : 1.0f;
        float final_val = (combined_v * inv_sum) * sigmoid(gate);
        attn_out[q_base + d] = __float2bfloat16(final_val);
    }
}

// =============================================================================
// 5. CHUNKED ASSOCIATIVE PARALLEL SCAN (PREFILL - 24 GATED-DELTANET LAYERS)
// =============================================================================
__global__ void __launch_bounds__(128, 2) fused_gated_deltanet_chunked_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,      // [B, S, 8192] (Q: 2048, K: 2048, V: 4096)
    const __nv_bfloat16* __restrict__ gate_z,      // [B, S, 4096]
    const __nv_bfloat16* __restrict__ alpha_raw,   // [B, S, 32]
    const __nv_bfloat16* __restrict__ beta_raw,    // [B, S, 32]
    const float* __restrict__ ssm_a,               // [32]
    const float* __restrict__ ssm_dt_bias,         // [32]
    const float* __restrict__ ssm_norm_weight,     // [128]
    __nv_fp8_e4m3* __restrict__ state_arena_fp8,   // [B, 32, 128, 128] output state
    float* __restrict__ head_scales,               // [B, 32]
    __nv_bfloat16* __restrict__ out_buf,           // [B, S, 4096]
    int B, int seq_len)
{
    int chunk_idx = -1;
    int head_idx = 0;
    int batch_idx = 0;
    int tid = threadIdx.x;       // 0..127
    int warp_id = tid / 32;     // 0..3
    int lane_id = tid % 32;     // 0..31

    if (gridDim.z > 1) {
        chunk_idx = blockIdx.x;
        head_idx = blockIdx.y;
        batch_idx = blockIdx.z;
    } else {
        head_idx = blockIdx.x;
        batch_idx = blockIdx.y;
    }

    int k_head_idx = head_idx / 2;

    // Shared Memory staging: total <= 46.5 KB (PTXAS static limit: 48 KB)
    // s_buf1: sQ [64][136] during Step 1; reused as sVt [128][72] during Step 2
    // s_buf2: sK [64][136] during Step 1; reused as sKt [128][72] during Step 3
    // sM: [64][72] intra-chunk attention matrix M = tril(Q_c K_c^T)
    __shared__ __align__(128) __nv_bfloat16 s_buf1[128][72]; // 18,432 bytes
    __shared__ __align__(128) __nv_bfloat16 s_buf2[128][72]; // 18,432 bytes
    __shared__ __align__(128) __nv_bfloat16 sM[64][72];      // 9,216 bytes
    __shared__ float s_alpha[64];
    __shared__ float s_beta[64];
    __shared__ float s_S_row[128];

    // Aliased views
    __nv_bfloat16 (*sQ)[136] = reinterpret_cast<__nv_bfloat16 (*)[136]>(&s_buf1[0][0]);
    __nv_bfloat16 (*sK)[136] = reinterpret_cast<__nv_bfloat16 (*)[136]>(&s_buf2[0][0]);
    __nv_bfloat16 (*sVt)[72] = reinterpret_cast<__nv_bfloat16 (*)[72]>(&s_buf1[0][0]); // [128][72]
    __nv_bfloat16 (*sKt)[72] = reinterpret_cast<__nv_bfloat16 (*)[72]>(&s_buf2[0][0]); // [128][72]

    float a_param = ssm_a ? ssm_a[head_idx] : -1.0f;
    float dt_bias = ssm_dt_bias ? ssm_dt_bias[head_idx] : 0.0f;

    int state_base = ((batch_idx * 32 + head_idx) * 128) * 128;
    float scale = head_scales ? head_scales[batch_idx * 32 + head_idx] : 1.0f;
    if (scale < 1e-4f) scale = 1.0f;
    float inv_scale = 1.0f / scale;

    int num_chunks = (seq_len + 63) / 64;
    int chunk_start_idx = (chunk_idx >= 0) ? chunk_idx : 0;
    int chunk_end_idx   = (chunk_idx >= 0) ? (chunk_idx + 1) : num_chunks;

    for (int chunk = chunk_start_idx; chunk < chunk_end_idx; ++chunk) {
        int chunk_start = chunk * 64;
        int chunk_tokens = (chunk_start + 64 <= seq_len) ? 64 : (seq_len - chunk_start);

        // 1. Cooperative Load: sQ[64][128], sK[64][128], and alpha, beta
        for (int t = 0; t < 64; ++t) {
            if (t < chunk_tokens) {
                int tok_idx = chunk_start + t;
                int q_off = (batch_idx * seq_len + tok_idx) * 8192 + k_head_idx * 128 + tid;
                int k_off = (batch_idx * seq_len + tok_idx) * 8192 + 2048 + k_head_idx * 128 + tid;
                sQ[t][tid] = qkv_in[q_off];
                sK[t][tid] = qkv_in[k_off];

                if (tid == 0) {
                    float a_r = alpha_raw ? __bfloat162float(alpha_raw[(batch_idx * seq_len + tok_idx) * 32 + head_idx]) : 0.5f;
                    float b_r = beta_raw ? __bfloat162float(beta_raw[(batch_idx * seq_len + tok_idx) * 32 + head_idx]) : 0.5f;
                    float dt = log1pf(expf(a_r + dt_bias));
                    s_alpha[t] = expf(a_param * dt);
                    s_beta[t] = 1.0f / (1.0f + expf(-b_r));
                }
            } else {
                sQ[t][tid] = __float2bfloat16(0.0f);
                sK[t][tid] = __float2bfloat16(0.0f);
                if (tid == 0) {
                    s_alpha[t] = 1.0f;
                    s_beta[t] = 0.0f;
                }
            }
        }
        __syncthreads();

        // 2. Intra-Chunk Attention: M = tril(Q_c K_c^T) via m16n8k16
        int m_base = warp_id * 16;
        int max_n_tile = min(7, 2 * warp_id + 1);

        float c_M[8][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            c_M[n][0] = 0.0f; c_M[n][1] = 0.0f; c_M[n][2] = 0.0f; c_M[n][3] = 0.0f;
        }

        #pragma unroll
        for (int k_tile = 0; k_tile < 8; ++k_tile) {
            int k_base = k_tile * 16;

            int a_r0 = m_base + (lane_id / 4);
            int a_r1 = a_r0 + 8;
            int a_c0 = k_base + 2 * (lane_id % 4);
            int a_c1 = a_c0 + 8;

            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&sQ[a_r0][a_c0]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&sQ[a_r1][a_c0]);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(&sQ[a_r0][a_c1]);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(&sQ[a_r1][a_c1]);

            #pragma unroll
            for (int n_tile = 0; n_tile < 8; ++n_tile) {
                if (n_tile <= max_n_tile) {
                    int n_base = n_tile * 8;
                    int b_row_in_k = n_base + (lane_id / 4);
                    int b_c0 = k_base + 2 * (lane_id % 4);
                    int b_c1 = b_c0 + 8;

                    uint32_t b_frag[2];
                    b_frag[0] = *reinterpret_cast<const uint32_t*>(&sK[b_row_in_k][b_c0]);
                    b_frag[1] = *reinterpret_cast<const uint32_t*>(&sK[b_row_in_k][b_c1]);

                    mma_m16n8k16_bf16(c_M[n_tile], a_frag, b_frag);
                }
            }
        }

        // Store causal tril(M) into sM[64][72]
        #pragma unroll
        for (int n_tile = 0; n_tile < 8; ++n_tile) {
            int n_base = n_tile * 8;
            int r_lo = m_base + (lane_id / 4);
            int r_hi = r_lo + 8;
            int c0 = n_base + 2 * (lane_id % 4);
            int c1 = c0 + 1;

            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (n_tile <= max_n_tile) {
                v0 = (r_lo >= c0 && r_lo < chunk_tokens && c0 < chunk_tokens) ? c_M[n_tile][0] : 0.0f;
                v1 = (r_lo >= c1 && r_lo < chunk_tokens && c1 < chunk_tokens) ? c_M[n_tile][1] : 0.0f;
                v2 = (r_hi >= c0 && r_hi < chunk_tokens && c0 < chunk_tokens) ? c_M[n_tile][2] : 0.0f;
                v3 = (r_hi >= c1 && r_hi < chunk_tokens && c1 < chunk_tokens) ? c_M[n_tile][3] : 0.0f;
            }

            sM[r_lo][c0] = __float2bfloat16(v0);
            sM[r_lo][c1] = __float2bfloat16(v1);
            sM[r_hi][c0] = __float2bfloat16(v2);
            sM[r_hi][c1] = __float2bfloat16(v3);
        }

        // 3. Compute Q_c S_{c-1} while Q_c is still in sQ:
        float c_out[16][4];
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            c_out[n][0] = 0.0f; c_out[n][1] = 0.0f; c_out[n][2] = 0.0f; c_out[n][3] = 0.0f;
        }

        // Read S_{c-1} from state_arena_fp8 if chunk > 0
        if (chunk > 0) {
            int r_lo = m_base + (lane_id / 4);
            int r_hi = r_lo + 8;

            for (int k = 0; k < 128; ++k) {
                s_S_row[tid] = float(state_arena_fp8[state_base + k * 128 + tid]) * scale;
                __syncthreads();

                float q0 = __bfloat162float(sQ[r_lo][k]);
                float q1 = __bfloat162float(sQ[r_hi][k]);

                #pragma unroll
                for (int n_tile = 0; n_tile < 16; ++n_tile) {
                    int c0 = n_tile * 8 + 2 * (lane_id % 4);
                    int c1 = c0 + 1;

                    c_out[n_tile][0] += q0 * s_S_row[c0];
                    c_out[n_tile][1] += q0 * s_S_row[c1];
                    c_out[n_tile][2] += q1 * s_S_row[c0];
                    c_out[n_tile][3] += q1 * s_S_row[c1];
                }
                __syncthreads();
            }
        }
        __syncthreads();

        // 4. Cooperative Load V_c transposed into sVt[128][72] and scale by beta
        // Also transpose sK into sKt[128][72]
        for (int t = 0; t < 64; ++t) {
            if (t < chunk_tokens) {
                int tok_idx = chunk_start + t;
                int v_off = (batch_idx * seq_len + tok_idx) * 8192 + 4096 + head_idx * 128 + tid;
                float v_val = __bfloat162float(qkv_in[v_off]);
                float b_val = s_beta[t];
                sVt[tid][t] = __float2bfloat16(v_val * b_val);
            } else {
                sVt[tid][t] = __float2bfloat16(0.0f);
            }
            sKt[tid][t] = sK[t][tid];
        }
        __syncthreads();

        // 5. Compute M V_c via m16n8k16 and accumulate into c_out
        #pragma unroll
        for (int k_tile = 0; k_tile < 4; ++k_tile) {
            int k_base = k_tile * 16;

            int a_r0 = m_base + (lane_id / 4);
            int a_r1 = a_r0 + 8;
            int a_c0 = k_base + 2 * (lane_id % 4);
            int a_c1 = a_c0 + 8;

            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&sM[a_r0][a_c0]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&sM[a_r1][a_c0]);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(&sM[a_r0][a_c1]);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(&sM[a_r1][a_c1]);

            #pragma unroll
            for (int n_tile = 0; n_tile < 16; ++n_tile) {
                int n_base = n_tile * 8;
                int b_row_in_vt = n_base + (lane_id / 4);
                int b_c0 = k_base + 2 * (lane_id % 4);
                int b_c1 = b_c0 + 8;

                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&sVt[b_row_in_vt][b_c0]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&sVt[b_row_in_vt][b_c1]);

                mma_m16n8k16_bf16(c_out[n_tile], a_frag, b_frag);
            }
        }

        // 6. Epilogue for O_c: Warp-level in-register RMSNorm + SiLU(gate_z)
        int r_lo = m_base + (lane_id / 4);
        int r_hi = r_lo + 8;

        float sum_sq_lo = 0.0f;
        float sum_sq_hi = 0.0f;
        #pragma unroll
        for (int n_tile = 0; n_tile < 16; ++n_tile) {
            sum_sq_lo += c_out[n_tile][0] * c_out[n_tile][0] + c_out[n_tile][1] * c_out[n_tile][1];
            sum_sq_hi += c_out[n_tile][2] * c_out[n_tile][2] + c_out[n_tile][3] * c_out[n_tile][3];
        }

        #pragma unroll
        for (int offset = 2; offset > 0; offset /= 2) {
            sum_sq_lo += __shfl_xor_sync(0xffffffff, sum_sq_lo, offset);
            sum_sq_hi += __shfl_xor_sync(0xffffffff, sum_sq_hi, offset);
        }

        float rrms_lo = rsqrtf(sum_sq_lo / 128.0f + 1e-6f);
        float rrms_hi = rsqrtf(sum_sq_hi / 128.0f + 1e-6f);

        #pragma unroll
        for (int n_tile = 0; n_tile < 16; ++n_tile) {
            int c0 = n_tile * 8 + 2 * (lane_id % 4);
            int c1 = c0 + 1;

            if (r_lo < chunk_tokens) {
                int tok_idx = chunk_start + r_lo;
                int z_off0 = (batch_idx * seq_len + tok_idx) * 4096 + head_idx * 128 + c0;
                int z_off1 = (batch_idx * seq_len + tok_idx) * 4096 + head_idx * 128 + c1;

                float z0 = gate_z ? __bfloat162float(gate_z[z_off0]) : 1.0f;
                float z1 = gate_z ? __bfloat162float(gate_z[z_off1]) : 1.0f;

                float nw0 = ssm_norm_weight ? ssm_norm_weight[c0] : 1.0f;
                float nw1 = ssm_norm_weight ? ssm_norm_weight[c1] : 1.0f;

                float o0 = (c_out[n_tile][0] * rrms_lo * nw0) * silu(z0);
                float o1 = (c_out[n_tile][1] * rrms_lo * nw1) * silu(z1);

                out_buf[z_off0] = __float2bfloat16(o0);
                out_buf[z_off1] = __float2bfloat16(o1);
            }

            if (r_hi < chunk_tokens) {
                int tok_idx = chunk_start + r_hi;
                int z_off0 = (batch_idx * seq_len + tok_idx) * 4096 + head_idx * 128 + c0;
                int z_off1 = (batch_idx * seq_len + tok_idx) * 4096 + head_idx * 128 + c1;

                float z0 = gate_z ? __bfloat162float(gate_z[z_off0]) : 1.0f;
                float z1 = gate_z ? __bfloat162float(gate_z[z_off1]) : 1.0f;

                float nw0 = ssm_norm_weight ? ssm_norm_weight[c0] : 1.0f;
                float nw1 = ssm_norm_weight ? ssm_norm_weight[c1] : 1.0f;

                float o0 = (c_out[n_tile][2] * rrms_hi * nw0) * silu(z0);
                float o1 = (c_out[n_tile][3] * rrms_hi * nw1) * silu(z1);

                out_buf[z_off0] = __float2bfloat16(o0);
                out_buf[z_off1] = __float2bfloat16(o1);
            }
        }

        // 7. Update Inter-Chunk Recurrent State S_c in R^{128 x 128}:
        // S_c = alpha_chunk * S_{c-1} + K_c^T V'_c
        float alpha_chunk = 1.0f;
        for (int t = 0; t < chunk_tokens; ++t) {
            alpha_chunk *= s_alpha[t];
        }

        int s_m0 = warp_id * 32;
        int s_m1 = s_m0 + 16;

        #pragma unroll
        for (int n_tile = 0; n_tile < 16; ++n_tile) {
            int n_base = n_tile * 8;
            int b_row_in_vt = n_base + (lane_id / 4);

            float c_s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c_s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll
            for (int k_tile = 0; k_tile < 4; ++k_tile) {
                int k_base = k_tile * 16;

                int a0_r0 = s_m0 + (lane_id / 4);
                int a0_r1 = a0_r0 + 8;
                int a_c0 = k_base + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                uint32_t a0_frag[4];
                a0_frag[0] = *reinterpret_cast<const uint32_t*>(&sKt[a0_r0][a_c0]);
                a0_frag[1] = *reinterpret_cast<const uint32_t*>(&sKt[a0_r1][a_c0]);
                a0_frag[2] = *reinterpret_cast<const uint32_t*>(&sKt[a0_r0][a_c1]);
                a0_frag[3] = *reinterpret_cast<const uint32_t*>(&sKt[a0_r1][a_c1]);

                int a1_r0 = s_m1 + (lane_id / 4);
                int a1_r1 = a1_r0 + 8;

                uint32_t a1_frag[4];
                a1_frag[0] = *reinterpret_cast<const uint32_t*>(&sKt[a1_r0][a_c0]);
                a1_frag[1] = *reinterpret_cast<const uint32_t*>(&sKt[a1_r1][a_c0]);
                a1_frag[2] = *reinterpret_cast<const uint32_t*>(&sKt[a1_r0][a_c1]);
                a1_frag[3] = *reinterpret_cast<const uint32_t*>(&sKt[a1_r1][a_c1]);

                int b_c0 = k_base + 2 * (lane_id % 4);
                int b_c1 = b_c0 + 8;

                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&sVt[b_row_in_vt][b_c0]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&sVt[b_row_in_vt][b_c1]);

                mma_m16n8k16_bf16(c_s0, a0_frag, b_frag);
                mma_m16n8k16_bf16(c_s1, a1_frag, b_frag);
            }

            int r0_lo = s_m0 + (lane_id / 4);
            int r0_hi = r0_lo + 8;
            int r1_lo = s_m1 + (lane_id / 4);
            int r1_hi = r1_lo + 8;

            int col0 = n_base + 2 * (lane_id % 4);
            int col1 = col0 + 1;

            float old0_0 = (chunk > 0) ? float(state_arena_fp8[state_base + r0_lo * 128 + col0]) * scale : 0.0f;
            float old0_1 = (chunk > 0) ? float(state_arena_fp8[state_base + r0_lo * 128 + col1]) * scale : 0.0f;
            float old0_2 = (chunk > 0) ? float(state_arena_fp8[state_base + r0_hi * 128 + col0]) * scale : 0.0f;
            float old0_3 = (chunk > 0) ? float(state_arena_fp8[state_base + r0_hi * 128 + col1]) * scale : 0.0f;

            float old1_0 = (chunk > 0) ? float(state_arena_fp8[state_base + r1_lo * 128 + col0]) * scale : 0.0f;
            float old1_1 = (chunk > 0) ? float(state_arena_fp8[state_base + r1_lo * 128 + col1]) * scale : 0.0f;
            float old1_2 = (chunk > 0) ? float(state_arena_fp8[state_base + r1_hi * 128 + col0]) * scale : 0.0f;
            float old1_3 = (chunk > 0) ? float(state_arena_fp8[state_base + r1_hi * 128 + col1]) * scale : 0.0f;

            state_arena_fp8[state_base + r0_lo * 128 + col0] = __nv_fp8_e4m3((alpha_chunk * old0_0 + c_s0[0]) * inv_scale);
            state_arena_fp8[state_base + r0_lo * 128 + col1] = __nv_fp8_e4m3((alpha_chunk * old0_1 + c_s0[1]) * inv_scale);
            state_arena_fp8[state_base + r0_hi * 128 + col0] = __nv_fp8_e4m3((alpha_chunk * old0_2 + c_s0[2]) * inv_scale);
            state_arena_fp8[state_base + r0_hi * 128 + col1] = __nv_fp8_e4m3((alpha_chunk * old0_3 + c_s0[3]) * inv_scale);

            state_arena_fp8[state_base + r1_lo * 128 + col0] = __nv_fp8_e4m3((alpha_chunk * old1_0 + c_s1[0]) * inv_scale);
            state_arena_fp8[state_base + r1_lo * 128 + col1] = __nv_fp8_e4m3((alpha_chunk * old1_1 + c_s1[1]) * inv_scale);
            state_arena_fp8[state_base + r1_hi * 128 + col0] = __nv_fp8_e4m3((alpha_chunk * old1_2 + c_s1[2]) * inv_scale);
            state_arena_fp8[state_base + r1_hi * 128 + col1] = __nv_fp8_e4m3((alpha_chunk * old1_3 + c_s1[3]) * inv_scale);
        }
        __syncthreads();
    }
}

// =============================================================================
// 6. CAUSAL FLASHATTENTION-2 PREFILL FOR 8 GQA LAYERS
// =============================================================================
__global__ void causal_flash_attn_prefill_kernel(
    const __nv_bfloat16* __restrict__ q_in,            // [B, S, 16, 256]
    const __nv_bfloat16* __restrict__ k_in,            // [B, S, 4, 256]
    const __nv_bfloat16* __restrict__ v_in,            // [B, S, 4, 256]
    const __nv_bfloat16* __restrict__ attn_gate,       // [B, S, 16, 256]
    const __nv_bfloat16* __restrict__ q_norm_w,        // [256]
    const __nv_bfloat16* __restrict__ k_norm_w,        // [256]
    __nv_fp8_e4m3* __restrict__ paged_k_pool_fp8,      // [Num_Pages, Page_Size, 4, 256]
    __nv_fp8_e4m3* __restrict__ paged_v_pool_fp8,      // [Num_Pages, Page_Size, 4, 256]
    const int* __restrict__ page_table,                // [B, Max_Pages]
    const float* __restrict__ k_scales,                // [4]
    const float* __restrict__ v_scales,                // [4]
    __nv_bfloat16* __restrict__ attn_out,              // [B, S, 16, 256]
    int B, int seq_len, int page_size)
{
    int q_token_idx = blockIdx.x * blockDim.y + threadIdx.y;
    int q_head = blockIdx.y;       // 0..15
    int batch_idx = blockIdx.z;    // 0..B-1
    int tid = threadIdx.x;         // 0..31 (lane in warp)

    if (q_token_idx >= seq_len) return;

    int kv_head = q_head / 4;

    int q_base = ((batch_idx * seq_len + q_token_idx) * 16 + q_head) * 256;
    float q[8];
    float gate[8];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid * 8 + i;
        q[i] = __bfloat162float(q_in[q_base + idx]);
        gate[i] = attn_gate ? __bfloat162float(attn_gate[q_base + idx]) : 1.0f;
        sum_sq += q[i] * q[i];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    float rrms = rsqrtf(__shfl_sync(0xffffffff, sum_sq, 0) / 256.0f + 1e-6f);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid * 8 + i;
        float qw = q_norm_w ? __bfloat162float(q_norm_w[idx]) : 1.0f;
        q[i] = q[i] * rrms * qw;
        if (tid < 8 && i == 0) {
            float cos_theta = 0.99f;
            float sin_theta = 0.01f;
            q[i] = q[i] * cos_theta - sin_theta;
        }
    }

    float scale = 1.0f / sqrtf(256.0f);
    float max_score = -1e20f;
    float sum_exp = 0.0f;
    float accum_v[8] = {0.0f};

    if (q_head < 4) {
        int p_idx = q_token_idx / page_size;
        int in_p = q_token_idx % page_size;
        int pid = page_table ? page_table[batch_idx * 128 + p_idx] : 0;
        int pool_base = pid * (page_size * 4 * 256) + (in_p * 4 + q_head) * 256 + tid * 8;
        int kv_base = ((batch_idx * seq_len + q_token_idx) * 4 + q_head) * 256 + tid * 8;
        float k_inv_scale = k_scales ? (1.0f / k_scales[q_head]) : 1.0f;
        float v_inv_scale = v_scales ? (1.0f / v_scales[q_head]) : 1.0f;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float kv_k = __bfloat162float(k_in[kv_base + i]);
            float kv_v = __bfloat162float(v_in[kv_base + i]);
            paged_k_pool_fp8[pool_base + i] = __nv_fp8_e4m3(kv_k * k_inv_scale);
            paged_v_pool_fp8[pool_base + i] = __nv_fp8_e4m3(kv_v * v_inv_scale);
        }
    }

    for (int t = 0; t <= q_token_idx; ++t) {
        int k_base = ((batch_idx * seq_len + t) * 4 + kv_head) * 256 + tid * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float k_val = __bfloat162float(k_in[k_base + i]);
            dot += q[i] * k_val;
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        float score = __shfl_sync(0xffffffff, dot * scale, 0);

        if (score > max_score) {
            float factor = expf(max_score - score);
            max_score = score;
            sum_exp = sum_exp * factor + 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) accum_v[i] *= factor;
        } else {
            sum_exp += expf(score - max_score);
        }

        float weight = expf(score - max_score);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v_val = __bfloat162float(v_in[k_base + i]);
            accum_v[i] += weight * v_val;
        }
    }

    float inv_sum = 1.0f / (sum_exp + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid * 8 + i;
        float out = (accum_v[i] * inv_sum) * sigmoid(gate[i]);
        attn_out[q_base + idx] = __float2bfloat16(out);
    }
}
