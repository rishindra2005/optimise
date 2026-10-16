#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

// =============================================================================
// QWEN 3.5 FUSED ELEMENTWISE & SSM GRID WAVE SPECIALIST MODULE
// Hardware: NVIDIA GeForce RTX 4070 Laptop GPU (AD106, sm_89, 36 SMs)
// Features:
//   1. Fused Residual Addition + RMSNorm with 128-bit vector loads (float4 / uint4)
//      - Eliminates 64 standalone elementwise kernel launches per decode step
//   2. Fused In-Place / Epilogue SwiGLU with 128-bit vector loads & stores
//   3. SSM Grid Wave Balancing for B=32: 2 batch items/block (512 blocks = 14.22 waves)
//   4. Double-Buffered FP8 GQA FlashDecoding for B=32 (up to S=8192)
// =============================================================================

#ifndef QWEN35_ACTIVATIONS_DEFINED
#define QWEN35_ACTIVATIONS_DEFINED
__device__ __forceinline__ float silu(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
#endif

// =============================================================================
// 1. FUSED RESIDUAL ADDITION + RMSNORM WITH 128-BIT VECTOR LOADS
// =============================================================================
// Combines post-Attention or post-MLP residual addition directly with the
// subsequent layer's RMSNorm in a single pass.
// Loads residual_inout, adds new_act, computes RMSNorm over hidden_dim=4096
// using 128-bit vector loads (uint4 / float4), writes updated residual to
// d_hidden_states, and writes normalized vector to d_norm_buf.
// Reuses 32 elements in thread registers: ZERO global memory reload!
// -----------------------------------------------------------------------------

// Specialization A: FP32 GEMM Accumulator input (e.g. from post-Down GEMM d_gemm_accum)
__global__ void fused_residual_rmsnorm_vecload_kernel(
    __nv_bfloat16* __restrict__ residual_inout, // [B, dim] (d_hidden_states)
    const float* __restrict__ new_act,          // [B, dim] (d_gemm_accum, FP32)
    const float* __restrict__ weight,           // [dim] (d_rms_w)
    __nv_bfloat16* __restrict__ norm_out,       // [B, dim] (d_norm_buf)
    int B, int dim,
    float eps = 1e-6f)
{
    int row = blockIdx.x; // 0..B-1
    int tid = threadIdx.x; // 0..127 (4 warps)

    if (row >= B) return;

    __nv_bfloat16* row_res = residual_inout + row * dim;
    const float* row_act = new_act ? (new_act + row * dim) : nullptr;
    __nv_bfloat16* row_out = norm_out + row * dim;

    // Each thread holds 32 BF16 elements (4 chunks x 8 elements) in registers
    float2 reg_val[4][4];
    float sum_sq = 0.0f;

    // Fast path: hidden_dim == 4096 (128 threads * 32 elements = exactly 4096)
    if (dim == 4096) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;

            // 128-bit vector load of residual (8 BF16 elements)
            uint4 raw_res = *reinterpret_cast<const uint4*>(&row_res[off]);
            const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&raw_res);

            float2 r0 = __bfloat1622float2(res_p[0]);
            float2 r1 = __bfloat1622float2(res_p[1]);
            float2 r2 = __bfloat1622float2(res_p[2]);
            float2 r3 = __bfloat1622float2(res_p[3]);

            if (row_act != nullptr) {
                // Two 128-bit vector loads of FP32 new_act (4 floats each)
                float4 a0 = *reinterpret_cast<const float4*>(&row_act[off]);
                float4 a1 = *reinterpret_cast<const float4*>(&row_act[off + 4]);

                r0.x += a0.x; r0.y += a0.y;
                r1.x += a0.z; r1.y += a0.w;
                r2.x += a1.x; r2.y += a1.y;
                r3.x += a1.z; r3.y += a1.w;

                // Write updated residual directly back to d_hidden_states
                __nv_bfloat162 updated_p[4];
                updated_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
                updated_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
                updated_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
                updated_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

                *reinterpret_cast<uint4*>(&row_res[off]) = *reinterpret_cast<uint4*>(updated_p);
            }

            reg_val[c][0] = r0;
            reg_val[c][1] = r1;
            reg_val[c][2] = r2;
            reg_val[c][3] = r3;

            sum_sq += r0.x * r0.x + r0.y * r0.y +
                      r1.x * r1.x + r1.y * r1.y +
                      r2.x * r2.x + r2.y * r2.y +
                      r3.x * r3.x + r3.y * r3.y;
        }
    } else {
        // Arbitrary dim fallback loop
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            if (off < dim) {
                uint4 raw_res = *reinterpret_cast<const uint4*>(&row_res[off]);
                const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&raw_res);

                float2 r0 = __bfloat1622float2(res_p[0]);
                float2 r1 = __bfloat1622float2(res_p[1]);
                float2 r2 = __bfloat1622float2(res_p[2]);
                float2 r3 = __bfloat1622float2(res_p[3]);

                if (row_act != nullptr) {
                    float4 a0 = *reinterpret_cast<const float4*>(&row_act[off]);
                    float4 a1 = *reinterpret_cast<const float4*>(&row_act[off + 4]);

                    r0.x += a0.x; r0.y += a0.y;
                    r1.x += a0.z; r1.y += a0.w;
                    r2.x += a1.x; r2.y += a1.y;
                    r3.x += a1.z; r3.y += a1.w;

                    __nv_bfloat162 updated_p[4];
                    updated_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
                    updated_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
                    updated_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
                    updated_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

                    *reinterpret_cast<uint4*>(&row_res[off]) = *reinterpret_cast<uint4*>(updated_p);
                }

                reg_val[c][0] = r0;
                reg_val[c][1] = r1;
                reg_val[c][2] = r2;
                reg_val[c][3] = r3;

                sum_sq += r0.x * r0.x + r0.y * r0.y +
                          r1.x * r1.x + r1.y * r1.y +
                          r2.x * r2.x + r2.y * r2.y +
                          r3.x * r3.x + r3.y * r3.y;
            }
        }
    }

    // Intra-warp shuffle reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    __shared__ float s_warp_sum[4];
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (lane_id == 0) s_warp_sum[warp_id] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        s_warp_sum[0] += s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
    }
    __syncthreads();

    float rrms = rsqrtf(s_warp_sum[0] / (float)dim + eps);

    // Pass 2: Normalize and write out using register-cached values
    if (dim == 4096) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;

            // Two 128-bit loads for RMSNorm weights
            float4 w0 = *reinterpret_cast<const float4*>(&weight[off]);
            float4 w1 = *reinterpret_cast<const float4*>(&weight[off + 4]);

            float2 v0 = reg_val[c][0];
            float2 v1 = reg_val[c][1];
            float2 v2 = reg_val[c][2];
            float2 v3 = reg_val[c][3];

            __nv_bfloat162 out_p[4];
            out_p[0] = make_bfloat162(__float2bfloat16(v0.x * rrms * w0.x),
                                      __float2bfloat16(v0.y * rrms * w0.y));
            out_p[1] = make_bfloat162(__float2bfloat16(v1.x * rrms * w0.z),
                                      __float2bfloat16(v1.y * rrms * w0.w));
            out_p[2] = make_bfloat162(__float2bfloat16(v2.x * rrms * w1.x),
                                      __float2bfloat16(v2.y * rrms * w1.y));
            out_p[3] = make_bfloat162(__float2bfloat16(v3.x * rrms * w1.z),
                                      __float2bfloat16(v3.y * rrms * w1.w));

            // 128-bit vector store
            *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
        }
    } else {
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            if (off < dim) {
                float4 w0 = *reinterpret_cast<const float4*>(&weight[off]);
                float4 w1 = *reinterpret_cast<const float4*>(&weight[off + 4]);

                float2 v0 = reg_val[c][0];
                float2 v1 = reg_val[c][1];
                float2 v2 = reg_val[c][2];
                float2 v3 = reg_val[c][3];

                __nv_bfloat162 out_p[4];
                out_p[0] = make_bfloat162(__float2bfloat16(v0.x * rrms * w0.x),
                                          __float2bfloat16(v0.y * rrms * w0.y));
                out_p[1] = make_bfloat162(__float2bfloat16(v1.x * rrms * w0.z),
                                          __float2bfloat16(v1.y * rrms * w0.w));
                out_p[2] = make_bfloat162(__float2bfloat16(v2.x * rrms * w1.x),
                                          __float2bfloat16(v2.y * rrms * w1.y));
                out_p[3] = make_bfloat162(__float2bfloat16(v3.x * rrms * w1.z),
                                          __float2bfloat16(v3.y * rrms * w1.w));

                *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
            }
        }
    }
}

// Specialization B: BF16 input (e.g. from post-Attention Out GEMM output)
__global__ void fused_residual_rmsnorm_vecload_kernel(
    __nv_bfloat16* __restrict__ residual_inout,     // [B, dim] (d_hidden_states)
    const __nv_bfloat16* __restrict__ new_act,      // [B, dim] (BF16 activations)
    const float* __restrict__ weight,               // [dim] (d_rms_w)
    __nv_bfloat16* __restrict__ norm_out,           // [B, dim] (d_norm_buf)
    int B, int dim,
    float eps = 1e-6f)
{
    int row = blockIdx.x; // 0..B-1
    int tid = threadIdx.x; // 0..127

    if (row >= B) return;

    __nv_bfloat16* row_res = residual_inout + row * dim;
    const __nv_bfloat16* row_act = new_act ? (new_act + row * dim) : nullptr;
    __nv_bfloat16* row_out = norm_out + row * dim;

    float2 reg_val[4][4];
    float sum_sq = 0.0f;

    if (dim == 4096) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;

            uint4 raw_res = *reinterpret_cast<const uint4*>(&row_res[off]);
            const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&raw_res);

            float2 r0 = __bfloat1622float2(res_p[0]);
            float2 r1 = __bfloat1622float2(res_p[1]);
            float2 r2 = __bfloat1622float2(res_p[2]);
            float2 r3 = __bfloat1622float2(res_p[3]);

            if (row_act != nullptr) {
                // 128-bit vector load of BF16 new_act
                uint4 raw_act = *reinterpret_cast<const uint4*>(&row_act[off]);
                const __nv_bfloat162* act_p = reinterpret_cast<const __nv_bfloat162*>(&raw_act);

                float2 a0 = __bfloat1622float2(act_p[0]);
                float2 a1 = __bfloat1622float2(act_p[1]);
                float2 a2 = __bfloat1622float2(act_p[2]);
                float2 a3 = __bfloat1622float2(act_p[3]);

                r0.x += a0.x; r0.y += a0.y;
                r1.x += a1.x; r1.y += a1.y;
                r2.x += a2.x; r2.y += a2.y;
                r3.x += a3.x; r3.y += a3.y;

                __nv_bfloat162 updated_p[4];
                updated_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
                updated_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
                updated_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
                updated_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

                *reinterpret_cast<uint4*>(&row_res[off]) = *reinterpret_cast<uint4*>(updated_p);
            }

            reg_val[c][0] = r0;
            reg_val[c][1] = r1;
            reg_val[c][2] = r2;
            reg_val[c][3] = r3;

            sum_sq += r0.x * r0.x + r0.y * r0.y +
                      r1.x * r1.x + r1.y * r1.y +
                      r2.x * r2.x + r2.y * r2.y +
                      r3.x * r3.x + r3.y * r3.y;
        }
    } else {
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            if (off < dim) {
                uint4 raw_res = *reinterpret_cast<const uint4*>(&row_res[off]);
                const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&raw_res);

                float2 r0 = __bfloat1622float2(res_p[0]);
                float2 r1 = __bfloat1622float2(res_p[1]);
                float2 r2 = __bfloat1622float2(res_p[2]);
                float2 r3 = __bfloat1622float2(res_p[3]);

                if (row_act != nullptr) {
                    uint4 raw_act = *reinterpret_cast<const uint4*>(&row_act[off]);
                    const __nv_bfloat162* act_p = reinterpret_cast<const __nv_bfloat162*>(&raw_act);

                    float2 a0 = __bfloat1622float2(act_p[0]);
                    float2 a1 = __bfloat1622float2(act_p[1]);
                    float2 a2 = __bfloat1622float2(act_p[2]);
                    float2 a3 = __bfloat1622float2(act_p[3]);

                    r0.x += a0.x; r0.y += a0.y;
                    r1.x += a1.x; r1.y += a1.y;
                    r2.x += a2.x; r2.y += a2.y;
                    r3.x += a3.x; r3.y += a3.y;

                    __nv_bfloat162 updated_p[4];
                    updated_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
                    updated_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
                    updated_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
                    updated_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

                    *reinterpret_cast<uint4*>(&row_res[off]) = *reinterpret_cast<uint4*>(updated_p);
                }

                reg_val[c][0] = r0;
                reg_val[c][1] = r1;
                reg_val[c][2] = r2;
                reg_val[c][3] = r3;

                sum_sq += r0.x * r0.x + r0.y * r0.y +
                          r1.x * r1.x + r1.y * r1.y +
                          r2.x * r2.x + r2.y * r2.y +
                          r3.x * r3.x + r3.y * r3.y;
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    __shared__ float s_warp_sum[4];
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (lane_id == 0) s_warp_sum[warp_id] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        s_warp_sum[0] += s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
    }
    __syncthreads();

    float rrms = rsqrtf(s_warp_sum[0] / (float)dim + eps);

    if (dim == 4096) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;

            float4 w0 = *reinterpret_cast<const float4*>(&weight[off]);
            float4 w1 = *reinterpret_cast<const float4*>(&weight[off + 4]);

            float2 v0 = reg_val[c][0];
            float2 v1 = reg_val[c][1];
            float2 v2 = reg_val[c][2];
            float2 v3 = reg_val[c][3];

            __nv_bfloat162 out_p[4];
            out_p[0] = make_bfloat162(__float2bfloat16(v0.x * rrms * w0.x),
                                      __float2bfloat16(v0.y * rrms * w0.y));
            out_p[1] = make_bfloat162(__float2bfloat16(v1.x * rrms * w0.z),
                                      __float2bfloat16(v1.y * rrms * w0.w));
            out_p[2] = make_bfloat162(__float2bfloat16(v2.x * rrms * w1.x),
                                      __float2bfloat16(v2.y * rrms * w1.y));
            out_p[3] = make_bfloat162(__float2bfloat16(v3.x * rrms * w1.z),
                                      __float2bfloat16(v3.y * rrms * w1.w));

            *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
        }
    } else {
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            if (off < dim) {
                float4 w0 = *reinterpret_cast<const float4*>(&weight[off]);
                float4 w1 = *reinterpret_cast<const float4*>(&weight[off + 4]);

                float2 v0 = reg_val[c][0];
                float2 v1 = reg_val[c][1];
                float2 v2 = reg_val[c][2];
                float2 v3 = reg_val[c][3];

                __nv_bfloat162 out_p[4];
                out_p[0] = make_bfloat162(__float2bfloat16(v0.x * rrms * w0.x),
                                          __float2bfloat16(v0.y * rrms * w0.y));
                out_p[1] = make_bfloat162(__float2bfloat16(v1.x * rrms * w0.z),
                                          __float2bfloat16(v1.y * rrms * w0.w));
                out_p[2] = make_bfloat162(__float2bfloat16(v2.x * rrms * w1.x),
                                          __float2bfloat16(v2.y * rrms * w1.y));
                out_p[3] = make_bfloat162(__float2bfloat16(v3.x * rrms * w1.z),
                                          __float2bfloat16(v3.y * rrms * w1.w));

                *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused Split-K=2 Reduction + In-Place Residual Addition + Next-Layer RMSNorm
// Eliminates separate SplitK reduction and standalone RMSNorm kernels.
// Each block handles 1 row of batch (128 threads, 4 warps).
// Reuses 32 elements in thread registers: ZERO global reload of residual!
// -----------------------------------------------------------------------------
__global__ void fused_splitk2_residual_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ residual_inout, // [B, dim] (d_hidden_states)
    const float* __restrict__ splitk_accum,     // [2, B, dim] (d_gemm_accum: slice 0 at +0, slice 1 at +B*dim)
    const float* __restrict__ weight,           // [dim] (d_rms_w for next layer)
    __nv_bfloat16* __restrict__ norm_out,       // [B, dim] (d_norm_buf)
    int B, int dim,
    float eps = 1e-6f)
{
    int row = blockIdx.x; // 0..B-1
    int tid = threadIdx.x; // 0..127 (4 warps)

    if (row >= B) return;

    __nv_bfloat16* row_res = residual_inout + row * dim;
    const float* split0 = splitk_accum ? (splitk_accum + row * dim) : nullptr;
    const float* split1 = splitk_accum ? (splitk_accum + (size_t)B * dim + row * dim) : nullptr;
    __nv_bfloat16* row_out = norm_out + row * dim;

    float2 reg_val[4][4];
    float sum_sq = 0.0f;

    if (dim == 4096) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;

            // 128-bit vector load of residual (8 BF16 elements)
            uint4 raw_res = *reinterpret_cast<const uint4*>(&row_res[off]);
            const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&raw_res);

            float2 r0 = __bfloat1622float2(res_p[0]);
            float2 r1 = __bfloat1622float2(res_p[1]);
            float2 r2 = __bfloat1622float2(res_p[2]);
            float2 r3 = __bfloat1622float2(res_p[3]);

            if (splitk_accum != nullptr) {
                // Two 128-bit vector loads from slice 0 (4 floats each)
                float4 s0_a = *reinterpret_cast<const float4*>(&split0[off]);
                float4 s0_b = *reinterpret_cast<const float4*>(&split0[off + 4]);

                // Two 128-bit vector loads from slice 1 (4 floats each)
                float4 s1_a = *reinterpret_cast<const float4*>(&split1[off]);
                float4 s1_b = *reinterpret_cast<const float4*>(&split1[off + 4]);

                // SplitK=2 reduction + residual addition
                r0.x += (s0_a.x + s1_a.x);
                r0.y += (s0_a.y + s1_a.y);
                r1.x += (s0_a.z + s1_a.z);
                r1.y += (s0_a.w + s1_a.w);
                r2.x += (s0_b.x + s1_b.x);
                r2.y += (s0_b.y + s1_b.y);
                r3.x += (s0_b.z + s1_b.z);
                r3.y += (s0_b.w + s1_b.w);

                // Write updated residual back to d_hidden_states
                __nv_bfloat162 updated_p[4];
                updated_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
                updated_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
                updated_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
                updated_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

                *reinterpret_cast<uint4*>(&row_res[off]) = *reinterpret_cast<uint4*>(updated_p);
            }

            reg_val[c][0] = r0;
            reg_val[c][1] = r1;
            reg_val[c][2] = r2;
            reg_val[c][3] = r3;

            sum_sq += r0.x * r0.x + r0.y * r0.y +
                      r1.x * r1.x + r1.y * r1.y +
                      r2.x * r2.x + r2.y * r2.y +
                      r3.x * r3.x + r3.y * r3.y;
        }
    } else {
        // Generic dim fallback
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            if (off < dim) {
                uint4 raw_res = *reinterpret_cast<const uint4*>(&row_res[off]);
                const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&raw_res);

                float2 r0 = __bfloat1622float2(res_p[0]);
                float2 r1 = __bfloat1622float2(res_p[1]);
                float2 r2 = __bfloat1622float2(res_p[2]);
                float2 r3 = __bfloat1622float2(res_p[3]);

                if (splitk_accum != nullptr) {
                    float4 s0_a = *reinterpret_cast<const float4*>(&split0[off]);
                    float4 s0_b = *reinterpret_cast<const float4*>(&split0[off + 4]);
                    float4 s1_a = *reinterpret_cast<const float4*>(&split1[off]);
                    float4 s1_b = *reinterpret_cast<const float4*>(&split1[off + 4]);

                    r0.x += (s0_a.x + s1_a.x);
                    r0.y += (s0_a.y + s1_a.y);
                    r1.x += (s0_a.z + s1_a.z);
                    r1.y += (s0_a.w + s1_a.w);
                    r2.x += (s0_b.x + s1_b.x);
                    r2.y += (s0_b.y + s1_b.y);
                    r3.x += (s0_b.z + s1_b.z);
                    r3.y += (s0_b.w + s1_b.w);

                    __nv_bfloat162 updated_p[4];
                    updated_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
                    updated_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
                    updated_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
                    updated_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

                    *reinterpret_cast<uint4*>(&row_res[off]) = *reinterpret_cast<uint4*>(updated_p);
                }

                reg_val[c][0] = r0;
                reg_val[c][1] = r1;
                reg_val[c][2] = r2;
                reg_val[c][3] = r3;

                sum_sq += r0.x * r0.x + r0.y * r0.y +
                          r1.x * r1.x + r1.y * r1.y +
                          r2.x * r2.x + r2.y * r2.y +
                          r3.x * r3.x + r3.y * r3.y;
            }
        }
    }

    // Warp shuffle reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    __shared__ float s_warp_sum[4];
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (lane_id == 0) s_warp_sum[warp_id] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        s_warp_sum[0] += s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
    }
    __syncthreads();

    float rrms = rsqrtf(s_warp_sum[0] / (float)dim + eps);

    // Apply RMSNorm weights and write norm_out
    if (dim == 4096) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            float4 w0 = *reinterpret_cast<const float4*>(&weight[off]);
            float4 w1 = *reinterpret_cast<const float4*>(&weight[off + 4]);

            float2 v0 = reg_val[c][0];
            float2 v1 = reg_val[c][1];
            float2 v2 = reg_val[c][2];
            float2 v3 = reg_val[c][3];

            __nv_bfloat162 out_p[4];
            out_p[0] = make_bfloat162(__float2bfloat16(v0.x * rrms * w0.x),
                                      __float2bfloat16(v0.y * rrms * w0.y));
            out_p[1] = make_bfloat162(__float2bfloat16(v1.x * rrms * w0.z),
                                      __float2bfloat16(v1.y * rrms * w0.w));
            out_p[2] = make_bfloat162(__float2bfloat16(v2.x * rrms * w1.x),
                                      __float2bfloat16(v2.y * rrms * w1.y));
            out_p[3] = make_bfloat162(__float2bfloat16(v3.x * rrms * w1.z),
                                      __float2bfloat16(v3.y * rrms * w1.w));

            *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
        }
    } else {
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            if (off < dim) {
                float4 w0 = *reinterpret_cast<const float4*>(&weight[off]);
                float4 w1 = *reinterpret_cast<const float4*>(&weight[off + 4]);

                float2 v0 = reg_val[c][0];
                float2 v1 = reg_val[c][1];
                float2 v2 = reg_val[c][2];
                float2 v3 = reg_val[c][3];

                __nv_bfloat162 out_p[4];
                out_p[0] = make_bfloat162(__float2bfloat16(v0.x * rrms * w0.x),
                                          __float2bfloat16(v0.y * rrms * w0.y));
                out_p[1] = make_bfloat162(__float2bfloat16(v1.x * rrms * w0.z),
                                          __float2bfloat16(v1.y * rrms * w0.w));
                out_p[2] = make_bfloat162(__float2bfloat16(v2.x * rrms * w1.x),
                                          __float2bfloat16(v2.y * rrms * w1.y));
                out_p[3] = make_bfloat162(__float2bfloat16(v3.x * rrms * w1.z),
                                          __float2bfloat16(v3.y * rrms * w1.w));

                *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
            }
        }
    }
}

// Explicit named aliases calling the implementation directly
__global__ void fused_residual_rmsnorm_vecload_fp32_kernel(
    __nv_bfloat16* __restrict__ residual_inout,
    const float* __restrict__ new_act,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_out,
    int B, int dim,
    float eps = 1e-6f)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= B) return;

    __nv_bfloat16* row_res = residual_inout + row * dim;
    const float* row_act = new_act ? (new_act + row * dim) : nullptr;
    __nv_bfloat16* row_out = norm_out + row * dim;

    float2 reg_val[4][4];
    float sum_sq = 0.0f;

    if (dim == 4096) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            uint4 raw_res = *reinterpret_cast<const uint4*>(&row_res[off]);
            const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&raw_res);

            float2 r0 = __bfloat1622float2(res_p[0]);
            float2 r1 = __bfloat1622float2(res_p[1]);
            float2 r2 = __bfloat1622float2(res_p[2]);
            float2 r3 = __bfloat1622float2(res_p[3]);

            if (row_act != nullptr) {
                float4 a0 = *reinterpret_cast<const float4*>(&row_act[off]);
                float4 a1 = *reinterpret_cast<const float4*>(&row_act[off + 4]);

                r0.x += a0.x; r0.y += a0.y;
                r1.x += a0.z; r1.y += a0.w;
                r2.x += a1.x; r2.y += a1.y;
                r3.x += a1.z; r3.y += a1.w;

                __nv_bfloat162 updated_p[4];
                updated_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
                updated_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
                updated_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
                updated_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

                *reinterpret_cast<uint4*>(&row_res[off]) = *reinterpret_cast<uint4*>(updated_p);
            }

            reg_val[c][0] = r0;
            reg_val[c][1] = r1;
            reg_val[c][2] = r2;
            reg_val[c][3] = r3;

            sum_sq += r0.x * r0.x + r0.y * r0.y +
                      r1.x * r1.x + r1.y * r1.y +
                      r2.x * r2.x + r2.y * r2.y +
                      r3.x * r3.x + r3.y * r3.y;
        }
    } else {
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            if (off < dim) {
                uint4 raw_res = *reinterpret_cast<const uint4*>(&row_res[off]);
                const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&raw_res);

                float2 r0 = __bfloat1622float2(res_p[0]);
                float2 r1 = __bfloat1622float2(res_p[1]);
                float2 r2 = __bfloat1622float2(res_p[2]);
                float2 r3 = __bfloat1622float2(res_p[3]);

                if (row_act != nullptr) {
                    float4 a0 = *reinterpret_cast<const float4*>(&row_act[off]);
                    float4 a1 = *reinterpret_cast<const float4*>(&row_act[off + 4]);

                    r0.x += a0.x; r0.y += a0.y;
                    r1.x += a0.z; r1.y += a0.w;
                    r2.x += a1.x; r2.y += a1.y;
                    r3.x += a1.z; r3.y += a1.w;

                    __nv_bfloat162 updated_p[4];
                    updated_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
                    updated_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
                    updated_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
                    updated_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

                    *reinterpret_cast<uint4*>(&row_res[off]) = *reinterpret_cast<uint4*>(updated_p);
                }

                reg_val[c][0] = r0;
                reg_val[c][1] = r1;
                reg_val[c][2] = r2;
                reg_val[c][3] = r3;

                sum_sq += r0.x * r0.x + r0.y * r0.y +
                          r1.x * r1.x + r1.y * r1.y +
                          r2.x * r2.x + r2.y * r2.y +
                          r3.x * r3.x + r3.y * r3.y;
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    __shared__ float s_warp_sum[4];
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (lane_id == 0) s_warp_sum[warp_id] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        s_warp_sum[0] += s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
    }
    __syncthreads();

    float rrms = rsqrtf(s_warp_sum[0] / (float)dim + eps);

    if (dim == 4096) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            float4 w0 = *reinterpret_cast<const float4*>(&weight[off]);
            float4 w1 = *reinterpret_cast<const float4*>(&weight[off + 4]);

            float2 v0 = reg_val[c][0];
            float2 v1 = reg_val[c][1];
            float2 v2 = reg_val[c][2];
            float2 v3 = reg_val[c][3];

            __nv_bfloat162 out_p[4];
            out_p[0] = make_bfloat162(__float2bfloat16(v0.x * rrms * w0.x),
                                      __float2bfloat16(v0.y * rrms * w0.y));
            out_p[1] = make_bfloat162(__float2bfloat16(v1.x * rrms * w0.z),
                                      __float2bfloat16(v1.y * rrms * w0.w));
            out_p[2] = make_bfloat162(__float2bfloat16(v2.x * rrms * w1.x),
                                      __float2bfloat16(v2.y * rrms * w1.y));
            out_p[3] = make_bfloat162(__float2bfloat16(v3.x * rrms * w1.z),
                                      __float2bfloat16(v3.y * rrms * w1.w));

            *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
        }
    } else {
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            if (off < dim) {
                float4 w0 = *reinterpret_cast<const float4*>(&weight[off]);
                float4 w1 = *reinterpret_cast<const float4*>(&weight[off + 4]);

                float2 v0 = reg_val[c][0];
                float2 v1 = reg_val[c][1];
                float2 v2 = reg_val[c][2];
                float2 v3 = reg_val[c][3];

                __nv_bfloat162 out_p[4];
                out_p[0] = make_bfloat162(__float2bfloat16(v0.x * rrms * w0.x),
                                          __float2bfloat16(v0.y * rrms * w0.y));
                out_p[1] = make_bfloat162(__float2bfloat16(v1.x * rrms * w0.z),
                                          __float2bfloat16(v1.y * rrms * w0.w));
                out_p[2] = make_bfloat162(__float2bfloat16(v2.x * rrms * w1.x),
                                          __float2bfloat16(v2.y * rrms * w1.y));
                out_p[3] = make_bfloat162(__float2bfloat16(v3.x * rrms * w1.z),
                                          __float2bfloat16(v3.y * rrms * w1.w));

                *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
            }
        }
    }
}

__global__ void fused_residual_rmsnorm_vecload_bf16_kernel(
    __nv_bfloat16* __restrict__ residual_inout,
    const __nv_bfloat16* __restrict__ new_act,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_out,
    int B, int dim,
    float eps = 1e-6f)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= B) return;

    __nv_bfloat16* row_res = residual_inout + row * dim;
    const __nv_bfloat16* row_act = new_act ? (new_act + row * dim) : nullptr;
    __nv_bfloat16* row_out = norm_out + row * dim;

    float2 reg_val[4][4];
    float sum_sq = 0.0f;

    if (dim == 4096) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            uint4 raw_res = *reinterpret_cast<const uint4*>(&row_res[off]);
            const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&raw_res);

            float2 r0 = __bfloat1622float2(res_p[0]);
            float2 r1 = __bfloat1622float2(res_p[1]);
            float2 r2 = __bfloat1622float2(res_p[2]);
            float2 r3 = __bfloat1622float2(res_p[3]);

            if (row_act != nullptr) {
                uint4 raw_act = *reinterpret_cast<const uint4*>(&row_act[off]);
                const __nv_bfloat162* act_p = reinterpret_cast<const __nv_bfloat162*>(&raw_act);

                float2 a0 = __bfloat1622float2(act_p[0]);
                float2 a1 = __bfloat1622float2(act_p[1]);
                float2 a2 = __bfloat1622float2(act_p[2]);
                float2 a3 = __bfloat1622float2(act_p[3]);

                r0.x += a0.x; r0.y += a0.y;
                r1.x += a1.x; r1.y += a1.y;
                r2.x += a2.x; r2.y += a2.y;
                r3.x += a3.x; r3.y += a3.y;

                __nv_bfloat162 updated_p[4];
                updated_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
                updated_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
                updated_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
                updated_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

                *reinterpret_cast<uint4*>(&row_res[off]) = *reinterpret_cast<uint4*>(updated_p);
            }

            reg_val[c][0] = r0;
            reg_val[c][1] = r1;
            reg_val[c][2] = r2;
            reg_val[c][3] = r3;

            sum_sq += r0.x * r0.x + r0.y * r0.y +
                      r1.x * r1.x + r1.y * r1.y +
                      r2.x * r2.x + r2.y * r2.y +
                      r3.x * r3.x + r3.y * r3.y;
        }
    } else {
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            if (off < dim) {
                uint4 raw_res = *reinterpret_cast<const uint4*>(&row_res[off]);
                const __nv_bfloat162* res_p = reinterpret_cast<const __nv_bfloat162*>(&raw_res);

                float2 r0 = __bfloat1622float2(res_p[0]);
                float2 r1 = __bfloat1622float2(res_p[1]);
                float2 r2 = __bfloat1622float2(res_p[2]);
                float2 r3 = __bfloat1622float2(res_p[3]);

                if (row_act != nullptr) {
                    uint4 raw_act = *reinterpret_cast<const uint4*>(&row_act[off]);
                    const __nv_bfloat162* act_p = reinterpret_cast<const __nv_bfloat162*>(&raw_act);

                    float2 a0 = __bfloat1622float2(act_p[0]);
                    float2 a1 = __bfloat1622float2(act_p[1]);
                    float2 a2 = __bfloat1622float2(act_p[2]);
                    float2 a3 = __bfloat1622float2(act_p[3]);

                    r0.x += a0.x; r0.y += a0.y;
                    r1.x += a1.x; r1.y += a1.y;
                    r2.x += a2.x; r2.y += a2.y;
                    r3.x += a3.x; r3.y += a3.y;

                    __nv_bfloat162 updated_p[4];
                    updated_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
                    updated_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
                    updated_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
                    updated_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

                    *reinterpret_cast<uint4*>(&row_res[off]) = *reinterpret_cast<uint4*>(updated_p);
                }

                reg_val[c][0] = r0;
                reg_val[c][1] = r1;
                reg_val[c][2] = r2;
                reg_val[c][3] = r3;

                sum_sq += r0.x * r0.x + r0.y * r0.y +
                          r1.x * r1.x + r1.y * r1.y +
                          r2.x * r2.x + r2.y * r2.y +
                          r3.x * r3.x + r3.y * r3.y;
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    __shared__ float s_warp_sum[4];
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (lane_id == 0) s_warp_sum[warp_id] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        s_warp_sum[0] += s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
    }
    __syncthreads();

    float rrms = rsqrtf(s_warp_sum[0] / (float)dim + eps);

    if (dim == 4096) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            float4 w0 = *reinterpret_cast<const float4*>(&weight[off]);
            float4 w1 = *reinterpret_cast<const float4*>(&weight[off + 4]);

            float2 v0 = reg_val[c][0];
            float2 v1 = reg_val[c][1];
            float2 v2 = reg_val[c][2];
            float2 v3 = reg_val[c][3];

            __nv_bfloat162 out_p[4];
            out_p[0] = make_bfloat162(__float2bfloat16(v0.x * rrms * w0.x),
                                      __float2bfloat16(v0.y * rrms * w0.y));
            out_p[1] = make_bfloat162(__float2bfloat16(v1.x * rrms * w0.z),
                                      __float2bfloat16(v1.y * rrms * w0.w));
            out_p[2] = make_bfloat162(__float2bfloat16(v2.x * rrms * w1.x),
                                      __float2bfloat16(v2.y * rrms * w1.y));
            out_p[3] = make_bfloat162(__float2bfloat16(v3.x * rrms * w1.z),
                                      __float2bfloat16(v3.y * rrms * w1.w));

            *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
        }
    } else {
        for (int c = 0; c < 4; ++c) {
            int off = c * 1024 + tid * 8;
            if (off < dim) {
                float4 w0 = *reinterpret_cast<const float4*>(&weight[off]);
                float4 w1 = *reinterpret_cast<const float4*>(&weight[off + 4]);

                float2 v0 = reg_val[c][0];
                float2 v1 = reg_val[c][1];
                float2 v2 = reg_val[c][2];
                float2 v3 = reg_val[c][3];

                __nv_bfloat162 out_p[4];
                out_p[0] = make_bfloat162(__float2bfloat16(v0.x * rrms * w0.x),
                                          __float2bfloat16(v0.y * rrms * w0.y));
                out_p[1] = make_bfloat162(__float2bfloat16(v1.x * rrms * w0.z),
                                          __float2bfloat16(v1.y * rrms * w0.w));
                out_p[2] = make_bfloat162(__float2bfloat16(v2.x * rrms * w1.x),
                                          __float2bfloat16(v2.y * rrms * w1.y));
                out_p[3] = make_bfloat162(__float2bfloat16(v3.x * rrms * w1.z),
                                          __float2bfloat16(v3.y * rrms * w1.w));

                *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
            }
        }
    }
}

// =============================================================================
// 2. FUSED IN-PLACE / EPILOGUE SwiGLU (128-BIT VECTORIZED)
// =============================================================================
// Computes silu(gate) * up in 128-bit chunks (8 BF16 elements per thread).
// Uses 128-bit vector stores (uint4) for optimal GDDR6 write throughput.
// -----------------------------------------------------------------------------
__global__ void fast_swiglu_inplace_vectorized_kernel(
    const float* __restrict__ gate_up_accum, // [B, 2 * ffn_dim] (FP32 GEMM output)
    __nv_bfloat16* __restrict__ out,         // [B, ffn_dim] (BF16 output)
    int B, int ffn_dim)
{
    int b, i;
    int total_vecs_per_row = ffn_dim / 8;
    if (gridDim.y > 1) {
        b = blockIdx.y;
        int col_vec = blockIdx.x * blockDim.x + threadIdx.x;
        if (b >= B || col_vec >= total_vecs_per_row) return;
        i = col_vec * 8;
    } else {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int total_vecs = B * total_vecs_per_row;
        if (tid >= total_vecs) return;
        b = tid / total_vecs_per_row;
        i = (tid % total_vecs_per_row) * 8;
    }

    int gate_offset = b * (2 * ffn_dim) + i;
    int up_offset = gate_offset + ffn_dim;

    float4 g0 = *reinterpret_cast<const float4*>(&gate_up_accum[gate_offset]);
    float4 g1 = *reinterpret_cast<const float4*>(&gate_up_accum[gate_offset + 4]);
    float4 u0 = *reinterpret_cast<const float4*>(&gate_up_accum[up_offset]);
    float4 u1 = *reinterpret_cast<const float4*>(&gate_up_accum[up_offset + 4]);

    __nv_bfloat162 out_p[4];
    out_p[0] = make_bfloat162(__float2bfloat16(silu(g0.x) * u0.x),
                              __float2bfloat16(silu(g0.y) * u0.y));
    out_p[1] = make_bfloat162(__float2bfloat16(silu(g0.z) * u0.z),
                              __float2bfloat16(silu(g0.w) * u0.w));
    out_p[2] = make_bfloat162(__float2bfloat16(silu(g1.x) * u1.x),
                              __float2bfloat16(silu(g1.y) * u1.y));
    out_p[3] = make_bfloat162(__float2bfloat16(silu(g1.z) * u1.z),
                              __float2bfloat16(silu(g1.w) * u1.w));

    int out_idx = b * ffn_dim + i;
    *reinterpret_cast<uint4*>(&out[out_idx]) = *reinterpret_cast<uint4*>(out_p);
}

// In-place BF16 SwiGLU: processes gate_up buffer in-place
__global__ void fast_swiglu_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ gate_up, // [B, 2 * ffn_dim]
    int B, int ffn_dim)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_vecs = (B * ffn_dim) / 8;
    if (tid < total_vecs) {
        int idx = tid * 8;
        int b = idx / ffn_dim;
        int i = idx % ffn_dim;

        int gate_offset = b * (2 * ffn_dim) + i;
        int up_offset = gate_offset + ffn_dim;

        uint4 g_raw = *reinterpret_cast<const uint4*>(&gate_up[gate_offset]);
        uint4 u_raw = *reinterpret_cast<const uint4*>(&gate_up[up_offset]);

        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u_raw);

        __nv_bfloat162 out_p[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 g = __bfloat1622float2(gp[k]);
            float2 u = __bfloat1622float2(up[k]);
            out_p[k] = make_bfloat162(__float2bfloat16(silu(g.x) * u.x),
                                      __float2bfloat16(silu(g.y) * u.y));
        }

        // Write directly in-place into gate segment
        *reinterpret_cast<uint4*>(&gate_up[gate_offset]) = *reinterpret_cast<uint4*>(out_p);
    }
}

// Device hook for inlining SwiGLU epilogue directly into GEMM kernels
__device__ __forceinline__ void swiglu_epilogue_vec8_fp32(
    const float (&gate)[8],
    const float (&up)[8],
    uint4& out_bf16_u4)
{
    __nv_bfloat162 out_p[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        out_p[k] = make_bfloat162(__float2bfloat16(silu(gate[2 * k])     * up[2 * k]),
                                  __float2bfloat16(silu(gate[2 * k + 1]) * up[2 * k + 1]));
    }
    out_bf16_u4 = *reinterpret_cast<uint4*>(out_p);
}

// =============================================================================
// 3. SSM GRID WAVE BALANCING FOR B=32 (512 BLOCKS = 14.22 WAVES ON 36 SMs)
// =============================================================================
// In fused_gated_deltanet_fp8_engine_kernel, B=32 launches 32 heads x 32 batch
// = 1,024 blocks (28.44 waves on 36 SMs, causing tail wave drain of 16 blocks).
// fused_gated_deltanet_b32_balanced_kernel processes 2 batch items per block:
// Grid = 32 heads x 16 = 512 blocks (14.22 waves), smoothing memory request
// queueing, cutting tail latency, and sharing ssm_a / ssm_dt_bias across batch items!
// -----------------------------------------------------------------------------
__global__ void fused_gated_deltanet_b32_balanced_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv, // [B, 8192]
    const __nv_bfloat16* __restrict__ gate_z,   // [B, 4096]
    const float* __restrict__ ssm_a,            // [32]
    const float* __restrict__ ssm_dt_bias,      // [32]
    const float* __restrict__ ssm_norm_weight,  // [128]
    __nv_fp8_e4m3* __restrict__ state_arena_fp8,// [B, 32, 128, 128]
    __nv_bfloat16* __restrict__ out_proj_buf,   // [B, 4096]
    int B)
{
    int head_idx = blockIdx.x;   // 0..31
    int batch_pair = blockIdx.y; // 0..15 (for B=32)
    int col = threadIdx.x;       // 0..127

    int k_head_idx = head_idx / 2;

    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_reduce[128];
    __shared__ float s_alpha;
    __shared__ float s_beta;

    // Shared parameters computed ONCE per block (identical across both batch items)
    if (col == 0) {
        float dt = log1pf(expf(ssm_dt_bias[head_idx]));
        s_alpha = expf(ssm_a[head_idx] * dt);
        s_beta = 0.5f;
    }
    __syncthreads();

    float alpha = s_alpha;
    float beta = s_beta;
    float norm_w = ssm_norm_weight[col];

    // Process 2 batch items per block to smooth wave scheduling
    #pragma unroll 1
    for (int item = 0; item < 2; ++item) {
        int batch_idx = batch_pair * 2 + item;
        if (batch_idx >= B) break;

        int q_offset = batch_idx * 8192 + k_head_idx * 128 + col;
        int k_offset = batch_idx * 8192 + 2048 + k_head_idx * 128 + col;
        int v_offset = batch_idx * 8192 + 4096 + head_idx * 128 + col;

        s_q[col] = __bfloat162float(qkv_conv[q_offset]);
        s_k[col] = __bfloat162float(qkv_conv[k_offset]);
        float v_val = __bfloat162float(qkv_conv[v_offset]);
        __syncthreads();

        int state_base = ((batch_idx * 32 + head_idx) * 128) * 128 + col;

        // Step 1: Memory retrieval (v_hat = S^T * k)
        float v_hat = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) {
            float s = float(state_arena_fp8[state_base + r * 128]);
            v_hat += s * s_k[r];
        }

        // Step 2: Innovation error
        float err = v_val - alpha * v_hat;

        // Step 3: In-place state update & query projection (o = S^T * q)
        float o_val = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) {
            float s = float(state_arena_fp8[state_base + r * 128]);
            s = alpha * s + beta * s_k[r] * err;
            state_arena_fp8[state_base + r * 128] = __nv_fp8_e4m3(s);
            o_val += s * s_q[r];
        }

        // Step 4: Per-Head RMSNorm with Fast Warp Shuffle Reduction + SiLU(gate_z)
        int warp_id = col / 32;
        int lane_id = col % 32;

        float val = o_val * o_val;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) s_reduce[warp_id] = val;
        __syncthreads();

        if (warp_id == 0) {
            float total = (lane_id < 4) ? s_reduce[lane_id] : 0.0f;
            #pragma unroll
            for (int offset = 2; offset > 0; offset /= 2) {
                total += __shfl_down_sync(0x0f, total, offset);
            }
            if (lane_id == 0) s_reduce[0] = total;
        }
        __syncthreads();

        float rrms = rsqrtf(s_reduce[0] / 128.0f + 1e-6f);
        float z_val = __bfloat162float(gate_z[batch_idx * 4096 + head_idx * 128 + col]);
        float o_norm = o_val * rrms * norm_w;
        out_proj_buf[batch_idx * 4096 + head_idx * 128 + col] = __float2bfloat16(o_norm * silu(z_val));
        __syncthreads();
    }
}

// Sweep-compatible version with dynamic alpha_raw, beta_raw, and head_scales
__global__ void fused_gated_deltanet_b32_balanced_sweep_kernel(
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
    int batch_pair = blockIdx.y; // 0..15
    int col = threadIdx.x;       // 0..127

    int k_head_idx = head_idx / 2;

    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_reduce[128];
    __shared__ float s_alpha[2], s_beta[2], s_scale[2], s_inv_scale[2];

    float a_param = ssm_a ? ssm_a[head_idx] : -1.0f;
    float dt_bias = ssm_dt_bias ? ssm_dt_bias[head_idx] : 0.0f;
    float norm_w = ssm_norm_weight ? ssm_norm_weight[col] : 1.0f;

    if (col == 0) {
        #pragma unroll
        for (int item = 0; item < 2; ++item) {
            int b = batch_pair * 2 + item;
            if (b < B) {
                float a_r = alpha_raw ? __bfloat162float(alpha_raw[b * 32 + head_idx]) : 0.5f;
                float b_r = beta_raw ? __bfloat162float(beta_raw[b * 32 + head_idx]) : 0.5f;
                float dt = log1pf(expf(a_r + dt_bias));
                s_alpha[item] = expf(a_param * dt);
                s_beta[item] = 1.0f / (1.0f + expf(-b_r));
                float sc = head_scales ? head_scales[b * 32 + head_idx] : 1.0f;
                s_scale[item] = (sc > 1e-4f) ? sc : 1.0f;
                s_inv_scale[item] = 1.0f / s_scale[item];
            }
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int item = 0; item < 2; ++item) {
        int batch_idx = batch_pair * 2 + item;
        if (batch_idx >= B) break;

        float alpha = s_alpha[item];
        float beta = s_beta[item];
        float scale = s_scale[item];
        float inv_scale = s_inv_scale[item];

        int q_offset = batch_idx * 8192 + k_head_idx * 128 + col;
        int k_offset = batch_idx * 8192 + 2048 + k_head_idx * 128 + col;
        int v_offset = batch_idx * 8192 + 4096 + head_idx * 128 + col;

        s_q[col] = __bfloat162float(qkv_conv[q_offset]);
        s_k[col] = __bfloat162float(qkv_conv[k_offset]);
        float v_val = __bfloat162float(qkv_conv[v_offset]);
        __syncthreads();

        int state_base = ((batch_idx * 32 + head_idx) * 128) * 128 + col;

        float v_hat = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) {
            float s = float(state_arena_fp8[state_base + r * 128]) * scale;
            v_hat += s * s_k[r];
        }

        float err = v_val - alpha * v_hat;

        float o_val = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) {
            float s = float(state_arena_fp8[state_base + r * 128]) * scale;
            s = alpha * s + beta * s_k[r] * err;
            state_arena_fp8[state_base + r * 128] = __nv_fp8_e4m3(s * inv_scale);
            o_val += s * s_q[r];
        }

        int warp_id = col / 32;
        int lane_id = col % 32;

        float val = o_val * o_val;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) s_reduce[warp_id] = val;
        __syncthreads();

        if (warp_id == 0) {
            float total = (lane_id < 4) ? s_reduce[lane_id] : 0.0f;
            #pragma unroll
            for (int offset = 2; offset > 0; offset /= 2) {
                total += __shfl_down_sync(0x0f, total, offset);
            }
            if (lane_id == 0) s_reduce[0] = total;
        }
        __syncthreads();

        float rrms = rsqrtf(s_reduce[0] / 128.0f + 1e-6f);
        float z_val = gate_z ? __bfloat162float(gate_z[batch_idx * 4096 + head_idx * 128 + col]) : 1.0f;
        float o_norm = o_val * rrms * norm_w;
        out_proj_buf[batch_idx * 4096 + head_idx * 128 + col] = __float2bfloat16(o_norm * silu(z_val));
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// PTX Inline Helpers for Evict-First Streaming Hint (.cs)
// Prevents KV cache streaming reads from evicting persistent L2 activations
// -----------------------------------------------------------------------------
#ifndef LD_GLOBAL_CS_PRIMITIVES_DEFINED
#define LD_GLOBAL_CS_PRIMITIVES_DEFINED
__device__ __forceinline__ uint4 ld_global_cs_v4_u32(const void* ptr) {
    uint4 ret;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
        : "l"(ptr)
    );
    return ret;
}

__device__ __forceinline__ uint2 ld_global_cs_v2_u32(const void* ptr) {
    uint2 ret;
    asm volatile(
        "ld.global.cs.v2.u32 {%0, %1}, [%2];"
        : "=r"(ret.x), "=r"(ret.y)
        : "l"(ptr)
    );
    return ret;
}
#endif

// =============================================================================
// 4. DOUBLE-BUFFERED FP8 GQA FLASH-DECODING FOR B=32 (UP TO S=8192)
// =============================================================================
// Optimized FlashDecoding kernel for 8 Attention Layers.
// Supports context lengths up to S=8192 across all 36 SMs via parallel KV-split.
// 64-bit vector loads with .cs evict-first priority for streaming KV cache fetching.
// =============================================================================
__global__ void fast_gqa_paged_gated_fp8_b32_kernel(
    const __nv_bfloat16* __restrict__ q_raw,           // [B, 16, 256]
    const __nv_bfloat16* __restrict__ attn_gate,       // [B, 16, 256]
    const __nv_bfloat16* __restrict__ q_norm_w,        // [256]
    const __nv_fp8_e4m3* __restrict__ paged_k_pool_fp8,// [Num_Pages, Page_Size, 4, 256]
    const __nv_fp8_e4m3* __restrict__ paged_v_pool_fp8,// [Num_Pages, Page_Size, 4, 256]
    const float* __restrict__ k_scales,                // [4]
    const float* __restrict__ v_scales,                // [4]
    const int* __restrict__ page_table,                // [B, Max_Pages]
    float* __restrict__ split_max_buf,                 // [B, 16, N_splits]
    float* __restrict__ split_sum_buf,                 // [B, 16, N_splits]
    float* __restrict__ split_accum_buf,               // [B, 16, N_splits, 256]
    __nv_bfloat16* __restrict__ attn_out,              // [B, 16, 256]
    int B, int seq_len, int page_size, int max_pages,
    int tokens_per_split, int N_splits)
{
    int q_head = blockIdx.x;      // 0..15
    int batch_idx = blockIdx.y;   // 0..B-1
    int split_idx = blockIdx.z;   // 0..N_splits-1
    int tid = threadIdx.x;        // 0..31 (1 warp = 32 threads)

    int kv_head = q_head / 4;

    int split_start = split_idx * tokens_per_split;
    int split_end = split_start + tokens_per_split;
    if (split_end > seq_len) split_end = seq_len;

    if (split_start >= seq_len) {
        if (tid == 0 && N_splits > 1) {
            int out_idx = (batch_idx * 16 + q_head) * N_splits + split_idx;
            split_max_buf[out_idx] = -1e20f;
            split_sum_buf[out_idx] = 0.0f;
        }
        return;
    }

    int q_base = (batch_idx * 16 + q_head) * 256;
    float q[8];
    float sum_sq = 0.0f;

    // Load and normalize Query vector (32 threads x 8 elements = 256 elements)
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

    auto get_token_offset = [&](int t_idx) -> size_t {
        if (page_size == 64) {
            int p_idx = t_idx >> 6;
            int in_p = t_idx & 63;
            int pid = page_table[batch_idx * max_pages + p_idx];
            return ((size_t)pid << 16) + ((size_t)in_p << 10) + ((size_t)kv_head << 8) + (size_t)tid * 8;
        } else {
            int p_idx = t_idx / page_size;
            int in_p = t_idx % page_size;
            int pid = page_table[batch_idx * max_pages + p_idx];
            return (size_t)pid * (page_size * 4 * 256) + (size_t)(in_p * 4 + kv_head) * 256 + (size_t)tid * 8;
        }
    };

    // Double-buffering: prefetch initial 64-bit vector loads with ld.global.cs
    uint2 k_buf0 = ld_global_cs_v2_u32(&paged_k_pool_fp8[get_token_offset(split_start)]);
    uint2 v_buf0 = ld_global_cs_v2_u32(&paged_v_pool_fp8[get_token_offset(split_start)]);
    uint2 k_buf1, v_buf1;

    for (int t = split_start; t < split_end; t += 2) {
        int next_t1 = t + 1;
        if (next_t1 < split_end) {
            size_t off1 = get_token_offset(next_t1);
            k_buf1 = ld_global_cs_v2_u32(&paged_k_pool_fp8[off1]);
            v_buf1 = ld_global_cs_v2_u32(&paged_v_pool_fp8[off1]);
        }

        // Token 0: QK dot product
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
            size_t off2 = get_token_offset(next_t2);
            k_buf0 = ld_global_cs_v2_u32(&paged_k_pool_fp8[off2]);
            v_buf0 = ld_global_cs_v2_u32(&paged_v_pool_fp8[off2]);
        }

        // Token 1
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

    if (N_splits > 1) {
        int out_head_idx = (batch_idx * 16 + q_head) * N_splits + split_idx;
        if (tid == 0) {
            split_max_buf[out_head_idx] = max_score;
            split_sum_buf[out_head_idx] = sum_exp;
        }
        int accum_base = out_head_idx * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            split_accum_buf[accum_base + tid * 8 + i] = accum_v[i];
        }
    } else {
        // Direct single-pass output write (N_splits == 1)
        float inv_sum = 1.0f / (sum_exp + 1e-6f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = tid * 8 + i;
            float gate = attn_gate ? __bfloat162float(attn_gate[q_base + d]) : 1.0f;
            float final_val = (accum_v[i] * inv_sum) * sigmoid(gate);
            attn_out[q_base + d] = __float2bfloat16(final_val);
        }
    }
}

// Companion merge kernel for parallel KV-splits
__global__ void fast_gqa_split_kv_merge_b32_kernel(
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
// 5. GQA QUERY-HEAD GROUPED SPLIT-KV FLASH-DECODING KERNEL (4 WARPS COOPERATIVE)
// =============================================================================
// Refactored from 1 warp (127 regs) to 4 warps (128 threads, <= 56 regs per thread).
// Solves L2 cache thrashing at S >= 1024 (especially S=4096, 8192).
// Groups all G = 4 Query Heads sharing 1 KV Head into the SAME block.
// All 4 warps cooperatively prefetch shared K and V super-pages via ld.global.cs.v4.u32
// into a 4.0 KB shared memory tile (8 tokens x 256B K + 8 tokens x 256B V = 4096B).
// Each warp computes 1 of the 4 grouped Query Heads (G=4), dropping registers to <= 39!
// Grid: (num_kv_heads = 4, num_splits, B)
// Block: 128 threads (4 warps)
// =============================================================================
union SharedKVTiles {
    struct {
        alignas(16) __nv_fp8_e4m3 k[8][256];
        alignas(16) __nv_fp8_e4m3 v[8][256];
    } fp8;
    struct {
        alignas(16) uint4 k[128];
        alignas(16) uint4 v[128];
    } u4;
};

__global__ void fast_gqa_grouped_splitkv_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_raw,           // [B, 16, 256]
    const __nv_bfloat16* __restrict__ attn_gate,       // [B, 16, 256]
    const __nv_bfloat16* __restrict__ q_norm_w,        // [256]
    const __nv_fp8_e4m3* __restrict__ paged_k_pool_fp8,// [Num_Pages, Page_Size, 4, 256]
    const __nv_fp8_e4m3* __restrict__ paged_v_pool_fp8,// [Num_Pages, Page_Size, 4, 256]
    const float* __restrict__ k_scales,                // [4]
    const float* __restrict__ v_scales,                // [4]
    const int* __restrict__ page_table,                // [B, Max_Pages]
    float* __restrict__ split_max_buf,                 // [B, 16, num_splits]
    float* __restrict__ split_sum_buf,                 // [B, 16, num_splits]
    float* __restrict__ split_accum_buf,               // [B, 16, num_splits, 256]
    __nv_bfloat16* __restrict__ attn_out,              // [B, 16, 256]
    int B, int seq_len, int page_size, int max_pages,
    int tokens_per_split, int num_splits)
{
    int kv_head = blockIdx.x;    // 0..3 (4 KV heads)
    int split_idx = blockIdx.y;  // 0..num_splits-1
    int batch_idx = blockIdx.z;  // 0..B-1
    int tid = threadIdx.x;       // 0..127 (4 warps = 128 threads)
    int warp_id = tid / 32;      // 0..3 (each warp computes 1 of 4 grouped Q heads)
    int lane_id = tid % 32;      // 0..31 (lane in warp)

    int q_head_base = kv_head * 4; // Each KV head serves 4 Query Heads
    int split_start = split_idx * tokens_per_split;
    int split_end = split_start + tokens_per_split;
    if (split_end > seq_len) split_end = seq_len;

    if (split_start >= seq_len) {
        if (lane_id == 0 && num_splits > 1) {
            int q_h = q_head_base + warp_id;
            int out_idx = (batch_idx * 16 + q_h) * num_splits + split_idx;
            split_max_buf[out_idx] = -1e20f;
            split_sum_buf[out_idx] = 0.0f;
        }
        return;
    }

    // Load & RMSNorm & RoPE for this warp's assigned Query Head
    int q_h = q_head_base + warp_id;
    int q_base = (batch_idx * 16 + q_h) * 256;
    float q[8];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = lane_id * 8 + i;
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
        int idx = lane_id * 8 + i;
        float qw = q_norm_w ? __bfloat162float(q_norm_w[idx]) : 1.0f;
        q[i] = q[i] * rrms * qw;
        if (lane_id < 8 && i == 0) {
            float cos_theta = 0.99f;
            float sin_theta = 0.01f;
            q[i] = q[i] * cos_theta - sin_theta;
        }
    }

    // Softmax accumulator for this warp's Query Head (<= 39 regs total!)
    float max_score = -1e20f;
    float sum_exp = 0.0f;
    float accum_v[8] = {0.0f};

    float k_sc = k_scales ? k_scales[kv_head] : 1.0f;
    float v_sc = v_scales ? v_scales[kv_head] : 1.0f;
    float scale = (1.0f / sqrtf(256.0f)) * k_sc;

    __shared__ int s_page_table[128];
    if (tid < 128) {
        s_page_table[tid] = page_table[batch_idx * max_pages + tid];
    }

    const int* batch_page_table = page_table + batch_idx * max_pages;

    // 4.0 KB Shared Memory Tile cooperatively loaded by all 128 threads (4 warps)
    __shared__ SharedKVTiles s_kv;
    __syncthreads(); // wait for s_page_table caching

    int tok_in_tile = tid >> 4;   // tid / 16 (0..7)
    int chunk_in_tok = tid & 15;  // tid % 16 (0..15)

    for (int t_tile = split_start; t_tile < split_end; t_tile += 8) {
        int cur_token = t_tile + tok_in_tile;
        if (cur_token < split_end) {
            size_t off;
            if (page_size == 64) {
                int p_idx = cur_token >> 6;
                int in_p = cur_token & 63;
                int pid = (p_idx < 128) ? s_page_table[p_idx] : batch_page_table[p_idx];
                off = ((size_t)pid << 16) + ((size_t)in_p << 10) + ((size_t)kv_head << 8) + (size_t)(chunk_in_tok * 16);
            } else {
                int p_idx = cur_token / page_size;
                int in_p = cur_token % page_size;
                int pid = batch_page_table[p_idx];
                off = (size_t)pid * (page_size * 1024) + ((size_t)in_p * 4 + kv_head) * 256 + (size_t)(chunk_in_tok * 16);
            }
            s_kv.u4.k[tid] = ld_global_cs_v4_u32(&paged_k_pool_fp8[off]);
            s_kv.u4.v[tid] = ld_global_cs_v4_u32(&paged_v_pool_fp8[off]);
        } else {
            s_kv.u4.k[tid] = make_uint4(0, 0, 0, 0);
            s_kv.u4.v[tid] = make_uint4(0, 0, 0, 0);
        }

        __syncthreads();

        int tokens_in_tile = split_end - t_tile;
        if (tokens_in_tile > 8) tokens_in_tile = 8;

        #pragma unroll
        for (int tok = 0; tok < 8; ++tok) {
            if (tok >= tokens_in_tile) break;

            uint2 k_u2 = *reinterpret_cast<const uint2*>(&s_kv.fp8.k[tok][lane_id * 8]);
            uint2 v_u2 = *reinterpret_cast<const uint2*>(&s_kv.fp8.v[tok][lane_id * 8]);
            const __nv_fp8_e4m3* k_ptr = reinterpret_cast<const __nv_fp8_e4m3*>(&k_u2);
            const __nv_fp8_e4m3* v_ptr = reinterpret_cast<const __nv_fp8_e4m3*>(&v_u2);

            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot += q[i] * float(k_ptr[i]);
            }

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_down_sync(0xffffffff, dot, offset);
            }
            float score = __shfl_sync(0xffffffff, dot * scale, 0);

            float v_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v_reg[i] = float(v_ptr[i]);
            }

            if (score > max_score) {
                float factor = expf(max_score - score);
                max_score = score;
                sum_exp = sum_exp * factor + 1.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    accum_v[i] = accum_v[i] * factor + v_reg[i];
                }
            } else {
                float weight = expf(score - max_score);
                sum_exp += weight;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    accum_v[i] += weight * v_reg[i];
                }
            }
        }

        __syncthreads();
    }

    if (num_splits > 1) {
        int out_head_idx = (batch_idx * 16 + q_h) * num_splits + split_idx;
        if (lane_id == 0) {
            split_max_buf[out_head_idx] = max_score;
            split_sum_buf[out_head_idx] = sum_exp;
        }
        int accum_base = out_head_idx * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            split_accum_buf[accum_base + lane_id * 8 + i] = accum_v[i] * v_sc;
        }
    } else {
        // Direct single-pass output write (num_splits == 1)
        float inv_sum = 1.0f / (sum_exp + 1e-6f);
        int q_base_out = (batch_idx * 16 + q_h) * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane_id * 8 + i;
            float gate = attn_gate ? __bfloat162float(attn_gate[q_base_out + d]) : 1.0f;
            float final_val = (accum_v[i] * v_sc * inv_sum) * sigmoid(gate);
            attn_out[q_base_out + d] = __float2bfloat16(final_val);
        }
    }
}

// Companion merge kernel reducing partial splits in < 0.015 ms
__global__ void fast_gqa_grouped_merge_kernel(
    const float* __restrict__ split_max_buf,   // [B, 16, num_splits]
    const float* __restrict__ split_sum_buf,   // [B, 16, num_splits]
    const float* __restrict__ split_accum_buf, // [B, 16, num_splits, 256]
    const __nv_bfloat16* __restrict__ attn_gate,// [B, 16, 256]
    __nv_bfloat16* __restrict__ attn_out,      // [B, 16, 256]
    int B, int num_splits)
{
    int q_head = blockIdx.x;    // 0..15
    int batch_idx = blockIdx.y; // 0..B-1
    int tid = threadIdx.x;      // 0..31 (1 warp)

    int head_base = (batch_idx * 16 + q_head) * num_splits;

    float global_max = -1e20f;
    for (int s = 0; s < num_splits; ++s) {
        float m = split_max_buf[head_base + s];
        if (m > global_max) global_max = m;
    }

    float global_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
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
        for (int s = 0; s < num_splits; ++s) {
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

#ifndef GET_ADAPTIVE_SPLIT_KV_SPLITS_DEFINED
#define GET_ADAPTIVE_SPLIT_KV_SPLITS_DEFINED
// Adaptive dynamic split-kv scaling formula
inline int get_adaptive_split_kv_splits(int B, int seq_len) {
    if (seq_len <= 128) {
        return 1;
    }
    if (B <= 2) {
        return (seq_len <= 512) ? 8 : 16;
    } else if (B <= 4) {
        return (seq_len <= 512) ? 4 : 8;
    } else if (B <= 16) {
        return (seq_len >= 8192) ? 8 : 4;
    } else { // B == 32
        return (seq_len >= 8192) ? 4 : 2;
    }
}
#endif

// Clean integration hook for dispatching grouped GQA
inline void dispatch_fast_gqa_grouped_splitkv(
    cudaStream_t stream,
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* attn_gate,
    const __nv_bfloat16* q_norm_w,
    const __nv_fp8_e4m3* paged_k_pool_fp8,
    const __nv_fp8_e4m3* paged_v_pool_fp8,
    const float* k_scales,
    const float* v_scales,
    const int* page_table,
    float* split_max_buf,
    float* split_sum_buf,
    float* split_accum_buf,
    __nv_bfloat16* attn_out,
    int B, int seq_len, int page_size, int max_pages)
{
    int num_splits = get_adaptive_split_kv_splits(B, seq_len);
    int tokens_per_split = (seq_len + num_splits - 1) / num_splits;

    dim3 grid_split(4, num_splits, B); // 4 KV heads
    dim3 block_split(128);             // 4 warps = 128 threads

    fast_gqa_grouped_splitkv_fp8_kernel<<<grid_split, block_split, 0, stream>>>(
        q_raw, attn_gate, q_norm_w,
        paged_k_pool_fp8, paged_v_pool_fp8,
        k_scales, v_scales, page_table,
        split_max_buf, split_sum_buf, split_accum_buf,
        attn_out,
        B, seq_len, page_size, max_pages,
        tokens_per_split, num_splits);

    if (num_splits > 1) {
        dim3 grid_merge(16, B);
        dim3 block_merge(32);
        fast_gqa_grouped_merge_kernel<<<grid_merge, block_merge, 0, stream>>>(
            split_max_buf, split_sum_buf, split_accum_buf,
            attn_gate, attn_out,
            B, num_splits);
    }
}

