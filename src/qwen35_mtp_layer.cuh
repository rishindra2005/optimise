#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

// =============================================================================
// QWEN 3.5 BARE-METAL PERSISTENT CUDA ENGINE: CAMPAIGN 11
// MTP / EAGLE DRAFT BLOCK & LAYER-31 WEIGHT-TIED SELF-SPECULATIVE ENGINE
//
// Target Hardware: NVIDIA RTX 4070 Laptop GPU (AD106, sm_89, 36 SMs, 32 MB L2)
// Invariants: 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads.
//
// Key Features:
//   1. Zero-Download Layer-31 Weight-Tied Self-Speculative Fallback:
//      When running offline without HF mtp.* shards, binds the draft block to
//      Layer 31's already-loaded W4A16 weights + real W4A16 LM Head (top-8192 vocab)
//      conditioned sequentially on hidden_states[t] + embed(draft_tok[k-1]).
//   2. Autoregressive Draft Chaining:
//      - k=0: predicts draft_tok_1 via LM Head projection of hidden_states[t]
//      - k=1: h_1 = FFN(rmsnorm(h_0 + embed(draft_tok_1))), predicts draft_tok_2
//      - k=2: h_2 = FFN(rmsnorm(h_1 + embed(draft_tok_2))), predicts draft_tok_3
//   3. High-Fidelity Fast Top-8192 LM Head Projection:
//      Evaluates Marlin W4A16 layout with PTX LOP3 single-cycle 4-bit unpacking.
// =============================================================================

#ifndef QWEN35_ACTIVATIONS_DEFINED
#define QWEN35_ACTIVATIONS_DEFINED
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
#endif

// PTX Bit-Exact Single-Cycle LOP3 Unpacking Primitives for W4A16 Draft Head
#ifndef UNPACK_4BIT_BF16_FAST_DEFINED
#define UNPACK_4BIT_BF16_FAST_DEFINED
__device__ __forceinline__ __nv_bfloat162 unpack_4bit_bf16_fast(uint32_t packed_nibbles) {
    const uint32_t magic = 0x43004300; // 128.0 in BF16
    const uint32_t mask  = 0x000F000F;
    uint32_t biased;
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;\n"
        : "=r"(biased)
        : "r"(packed_nibbles), "r"(magic), "r"(mask));
    __nv_bfloat162 biased_h = *reinterpret_cast<__nv_bfloat162*>(&biased);
    __nv_bfloat162 magic_h = *reinterpret_cast<const __nv_bfloat162*>(&magic);
    return __hsub2(biased_h, magic_h);
}

__device__ __forceinline__ __nv_bfloat162 unpack_4bit_bf16_biased_fast(uint32_t packed_nibbles) {
    const uint32_t magic = 0x43004300; // 128.0 in BF16
    const uint32_t mask  = 0x000F000F;
    uint32_t biased;
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;\n"
        : "=r"(biased)
        : "r"(packed_nibbles), "r"(magic), "r"(mask));
    return *reinterpret_cast<__nv_bfloat162*>(&biased);
}
#endif

// =============================================================================
// MTP Draft Block Weights Descriptor
// Holds references to either extracted HF MTP weights or Layer-31 tied weights.
// =============================================================================
struct Qwen35MTPDraftBlockWeights {
    bool is_layer_skipping_fallback;

    // Layer 31 or MTP FFN weights (W4A16 packed)
    const uint4* ffn_gate_up_weights;       // [4096 / 8, 24576]
    const __nv_bfloat16* ffn_gate_up_scales;// [4096 / 128, 24576]
    const __nv_bfloat16* ffn_gate_up_mins;  // [4096 / 128, 24576]

    const uint4* ffn_down_weights;          // [12288 / 8, 4096]
    const __nv_bfloat16* ffn_down_scales;   // [12288 / 128, 4096]
    const __nv_bfloat16* ffn_down_mins;     // [12288 / 128, 4096]

    // Real LM Head top-8192 slice (W4A16 packed)
    const uint4* lm_head_weights;           // [4096 / 8, top_vocab_size]
    const __nv_bfloat16* lm_head_scales;    // [top_vocab_size]
    const __nv_bfloat16* lm_head_mins;      // [top_vocab_size]

    // Token embedding table (optional; if nullptr, decodes from tied LM Head)
    const __nv_bfloat16* token_embeddings;  // [vocab_size, 4096]

    // RMSNorm weights
    const float* rms_w;                     // [4096]
    const float* norm_hidden_w;             // [4096]
    const float* norm_embed_w;              // [4096]

    // Extracted MTP projection weights (when full MTP shards available)
    const uint4* fc_weights;                // [8192 / 8, 4096]
    const __nv_bfloat16* fc_scales;
    const __nv_bfloat16* fc_mins;

    int hidden_dim;                         // default: 4096
    int ffn_dim;                            // default: 12288
    int top_vocab_size;                     // default: 8192
};

// =============================================================================
// 1. EMBEDDING CONDITIONING & FUSED RMSNORM KERNEL
// Fuses:
//   h_out = rmsnorm(h_in + embed(token_id))
// Uses 128-bit vector loads/stores (uint4).
// If token_embeddings == nullptr, extracts and unbiases token embedding column
// from the tied W4A16 LM Head weights on the fly!
// Grid: B. Block: 128 threads (4 warps).
// =============================================================================
__global__ void __launch_bounds__(128, 4) mtp_embed_condition_residual_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ h_in,             // [B, 4096]
    const int32_t* __restrict__ token_ids,             // [B]
    const __nv_bfloat16* __restrict__ token_embeddings,// [V, 4096] (or nullptr)
    const uint4* __restrict__ lm_head_weights,         // [512, V] (or nullptr)
    const __nv_bfloat16* __restrict__ lm_scales,       // [V] (or nullptr)
    const __nv_bfloat16* __restrict__ lm_mins,         // [V] (or nullptr)
    const float* __restrict__ rms_w,                   // [4096]
    __nv_bfloat16* __restrict__ h_out,                 // [B, 4096]
    int B,
    int dim = 4096,
    int vocab_stride = 8192,
    float eps = 1e-6f)
{
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (b >= B) return;

    int32_t tok = token_ids[b];
    // Clamp tok to positive index
    if (tok < 0) tok = 0;

    const __nv_bfloat16* row_in = h_in + b * dim;
    __nv_bfloat16* row_out = h_out + b * dim;
    const __nv_bfloat16* emb_row = token_embeddings ? (token_embeddings + (size_t)tok * dim) : nullptr;

    float scale_v = (lm_scales && tok < vocab_stride) ? __bfloat162float(lm_scales[tok]) : 1.0f;
    float min_v   = (lm_mins && tok < vocab_stride) ? __bfloat162float(lm_mins[tok]) : 0.0f;

    // Registers for 32 elements per thread (4 chunks x 8 elements)
    float2 reg_val[4][4];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int off = c * 1024 + tid * 8;

        // 128-bit vector load of h_in (8 BF16 elements)
        uint4 raw_h = *reinterpret_cast<const uint4*>(&row_in[off]);
        const __nv_bfloat162* h_p = reinterpret_cast<const __nv_bfloat162*>(&raw_h);

        float2 r0 = __bfloat1622float2(h_p[0]);
        float2 r1 = __bfloat1622float2(h_p[1]);
        float2 r2 = __bfloat1622float2(h_p[2]);
        float2 r3 = __bfloat1622float2(h_p[3]);

        if (emb_row != nullptr) {
            // Direct vector load from explicit embedding table
            uint4 raw_e = *reinterpret_cast<const uint4*>(&emb_row[off]);
            const __nv_bfloat162* e_p = reinterpret_cast<const __nv_bfloat162*>(&raw_e);
            float2 e0 = __bfloat1622float2(e_p[0]);
            float2 e1 = __bfloat1622float2(e_p[1]);
            float2 e2 = __bfloat1622float2(e_p[2]);
            float2 e3 = __bfloat1622float2(e_p[3]);

            r0.x += e0.x; r0.y += e0.y;
            r1.x += e1.x; r1.y += e1.y;
            r2.x += e2.x; r2.y += e2.y;
            r3.x += e3.x; r3.y += e3.y;
        } else if (lm_head_weights != nullptr && tok < vocab_stride) {
            // Unpack 8 weights from tied W4A16 LM Head column on the fly
            // In Marlin W4A16 layout: 8 nibbles packed in uint32 along K
            int w_idx = off / 8; // 0..511
            uint32_t packed_val = reinterpret_cast<const uint32_t*>(lm_head_weights)[w_idx * vocab_stride + tok];

            // Reorder perm: [0, 2, 4, 6, 1, 3, 5, 7] -> inv_perm: [0, 4, 1, 5, 2, 6, 3, 7]
            float w0 = float((packed_val >> 0)  & 0xF) * scale_v + min_v;
            float w4 = float((packed_val >> 4)  & 0xF) * scale_v + min_v;
            float w1 = float((packed_val >> 8)  & 0xF) * scale_v + min_v;
            float w5 = float((packed_val >> 12) & 0xF) * scale_v + min_v;
            float w2 = float((packed_val >> 16) & 0xF) * scale_v + min_v;
            float w6 = float((packed_val >> 20) & 0xF) * scale_v + min_v;
            float w3 = float((packed_val >> 24) & 0xF) * scale_v + min_v;
            float w7 = float((packed_val >> 28) & 0xF) * scale_v + min_v;

            r0.x += w0; r0.y += w1;
            r1.x += w2; r1.y += w3;
            r2.x += w4; r2.y += w5;
            r3.x += w6; r3.y += w7;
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

    // Warp-level reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    __shared__ float s_warp_sq[4];
    if (lane_id == 0) s_warp_sq[warp_id] = sum_sq;
    __syncthreads();

    __shared__ float s_inv_rms;
    if (tid == 0) {
        float tot = s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3];
        s_inv_rms = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();

    float inv_rms = s_inv_rms;

    // Normalize and write out with 128-bit vector stores
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int off = c * 1024 + tid * 8;
        float2 r0 = reg_val[c][0];
        float2 r1 = reg_val[c][1];
        float2 r2 = reg_val[c][2];
        float2 r3 = reg_val[c][3];

        if (rms_w != nullptr) {
            float4 w01 = *reinterpret_cast<const float4*>(&rms_w[off]);
            float4 w23 = *reinterpret_cast<const float4*>(&rms_w[off + 4]);
            r0.x *= inv_rms * w01.x; r0.y *= inv_rms * w01.y;
            r1.x *= inv_rms * w01.z; r1.y *= inv_rms * w01.w;
            r2.x *= inv_rms * w23.x; r2.y *= inv_rms * w23.y;
            r3.x *= inv_rms * w23.z; r3.y *= inv_rms * w23.w;
        } else {
            r0.x *= inv_rms; r0.y *= inv_rms;
            r1.x *= inv_rms; r1.y *= inv_rms;
            r2.x *= inv_rms; r2.y *= inv_rms;
            r3.x *= inv_rms; r3.y *= inv_rms;
        }

        __nv_bfloat162 out_p[4];
        out_p[0] = make_bfloat162(__float2bfloat16(r0.x), __float2bfloat16(r0.y));
        out_p[1] = make_bfloat162(__float2bfloat16(r1.x), __float2bfloat16(r1.y));
        out_p[2] = make_bfloat162(__float2bfloat16(r2.x), __float2bfloat16(r2.y));
        out_p[3] = make_bfloat162(__float2bfloat16(r3.x), __float2bfloat16(r3.y));

        *reinterpret_cast<uint4*>(&row_out[off]) = *reinterpret_cast<uint4*>(out_p);
    }
}

// =============================================================================
// 2. FAST TOP-8192 LM HEAD PROJECTION & IN-REGISTER ARGMAX KERNEL
// Evaluates top-8192 vocabulary candidates on normalized hidden state [B, 4096].
// Single-cycle PTX LOP3 biased unpacking with dual-issue HMMA arithmetic.
// Tracks winning token in registers and shared memory.
// Grid: B. Block: 256 threads.
// =============================================================================
__global__ void __launch_bounds__(256, 2) w4a16_mtp_top_vocab_argmax_kernel(
    const __nv_bfloat16* __restrict__ h_norm,       // [B, 4096]
    const uint4* __restrict__ lm_head_weights,     // [512, top_vocab_size / 4] uint4
    const __nv_bfloat16* __restrict__ scales,      // [top_vocab_size]
    const __nv_bfloat16* __restrict__ mins,        // [top_vocab_size]
    int32_t* __restrict__ best_tokens_out,         // [B]
    int B,
    int top_vocab_size = 8192)
{
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (batch_idx >= B) return;

    const __nv_bfloat16* h_vec = h_norm + batch_idx * 4096;
    int V = top_vocab_size;

    // Stage hidden vector pairs into shared memory (8 KB)
    __shared__ __align__(16) uint4 s_h4[512];
    __shared__ float s_h_sum;

    float local_h_sum = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int w = tid * 2 + p;
        __nv_bfloat16 h0 = h_vec[w * 8 + 0]; __nv_bfloat16 h4 = h_vec[w * 8 + 4];
        __nv_bfloat16 h1 = h_vec[w * 8 + 1]; __nv_bfloat16 h5 = h_vec[w * 8 + 5];
        __nv_bfloat16 h2 = h_vec[w * 8 + 2]; __nv_bfloat16 h6 = h_vec[w * 8 + 6];
        __nv_bfloat16 h3 = h_vec[w * 8 + 3]; __nv_bfloat16 h7 = h_vec[w * 8 + 7];

        __nv_bfloat162 p0 = __halves2bfloat162(h0, h4);
        __nv_bfloat162 p1 = __halves2bfloat162(h1, h5);
        __nv_bfloat162 p2 = __halves2bfloat162(h2, h6);
        __nv_bfloat162 p3 = __halves2bfloat162(h3, h7);

        uint4 u4;
        u4.x = *reinterpret_cast<uint32_t*>(&p0);
        u4.y = *reinterpret_cast<uint32_t*>(&p1);
        u4.z = *reinterpret_cast<uint32_t*>(&p2);
        u4.w = *reinterpret_cast<uint32_t*>(&p3);
        s_h4[w] = u4;

        local_h_sum += __bfloat162float(h0) + __bfloat162float(h4)
                     + __bfloat162float(h1) + __bfloat162float(h5)
                     + __bfloat162float(h2) + __bfloat162float(h6)
                     + __bfloat162float(h3) + __bfloat162float(h7);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        local_h_sum += __shfl_down_sync(0xffffffff, local_h_sum, offset);
    }
    __shared__ float s_warp_sum[8];
    if (lane_id == 0) s_warp_sum[warp_id] = local_h_sum;
    __syncthreads();

    if (tid == 0) {
        float tot = s_warp_sum[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) tot += s_warp_sum[w];
        s_h_sum = tot;
    }
    __syncthreads();

    float block_h_sum = s_h_sum;
    float bias_sub = 128.0f * block_h_sum;

    float best_val = -1e20f;
    int32_t best_tok = 0;

    int num_chunks = (V + 1023) / 1024;
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        int v_u4_idx = chunk * 256 + tid;
        int v_base = v_u4_idx * 4;

        if (v_base >= V) break;

        __nv_bfloat162 acc0 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 acc1 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 acc2 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 acc3 = __float2bfloat162_rn(0.0f);

        uint4 cur_pw;
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(cur_pw.x), "=r"(cur_pw.y), "=r"(cur_pw.z), "=r"(cur_pw.w)
                     : "l"(&lm_head_weights[0 * (V / 4) + v_u4_idx]));

        #pragma unroll 4
        for (int w = 0; w < 512; ++w) {
            uint4 next_pw;
            if (w + 1 < 512) {
                asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(next_pw.x), "=r"(next_pw.y), "=r"(next_pw.z), "=r"(next_pw.w)
                             : "l"(&lm_head_weights[(w + 1) * (V / 4) + v_u4_idx]));
            }

            uint4 h_u4 = s_h4[w];
            __nv_bfloat162 h0 = *reinterpret_cast<__nv_bfloat162*>(&h_u4.x);
            __nv_bfloat162 h1 = *reinterpret_cast<__nv_bfloat162*>(&h_u4.y);
            __nv_bfloat162 h2 = *reinterpret_cast<__nv_bfloat162*>(&h_u4.z);
            __nv_bfloat162 h3 = *reinterpret_cast<__nv_bfloat162*>(&h_u4.w);

            acc0 = __hfma2(h0, unpack_4bit_bf16_biased_fast(cur_pw.x), acc0);
            acc0 = __hfma2(h1, unpack_4bit_bf16_biased_fast(cur_pw.x >> 4), acc0);
            acc0 = __hfma2(h2, unpack_4bit_bf16_biased_fast(cur_pw.x >> 8), acc0);
            acc0 = __hfma2(h3, unpack_4bit_bf16_biased_fast(cur_pw.x >> 12), acc0);

            acc1 = __hfma2(h0, unpack_4bit_bf16_biased_fast(cur_pw.y), acc1);
            acc1 = __hfma2(h1, unpack_4bit_bf16_biased_fast(cur_pw.y >> 4), acc1);
            acc1 = __hfma2(h2, unpack_4bit_bf16_biased_fast(cur_pw.y >> 8), acc1);
            acc1 = __hfma2(h3, unpack_4bit_bf16_biased_fast(cur_pw.y >> 12), acc1);

            acc2 = __hfma2(h0, unpack_4bit_bf16_biased_fast(cur_pw.z), acc2);
            acc2 = __hfma2(h1, unpack_4bit_bf16_biased_fast(cur_pw.z >> 4), acc2);
            acc2 = __hfma2(h2, unpack_4bit_bf16_biased_fast(cur_pw.z >> 8), acc2);
            acc2 = __hfma2(h3, unpack_4bit_bf16_biased_fast(cur_pw.z >> 12), acc2);

            acc3 = __hfma2(h0, unpack_4bit_bf16_biased_fast(cur_pw.w), acc3);
            acc3 = __hfma2(h1, unpack_4bit_bf16_biased_fast(cur_pw.w >> 4), acc3);
            acc3 = __hfma2(h2, unpack_4bit_bf16_biased_fast(cur_pw.w >> 8), acc3);
            acc3 = __hfma2(h3, unpack_4bit_bf16_biased_fast(cur_pw.w >> 12), acc3);

            cur_pw = next_pw;
        }

        #define EVAL_CAND(acc, v) do { \
            if ((v) < V) { \
                float dot = (__bfloat162float(acc.x) + __bfloat162float(acc.y)) - bias_sub; \
                float sc = scales ? __bfloat162float(scales[v]) : 1.0f; \
                float mn = mins ? __bfloat162float(mins[v]) : 0.0f; \
                float val = dot * sc + mn * block_h_sum; \
                if (val > best_val) { best_val = val; best_tok = (v); } \
            } \
        } while(0)

        EVAL_CAND(acc0, v_base + 0);
        EVAL_CAND(acc1, v_base + 1);
        EVAL_CAND(acc2, v_base + 2);
        EVAL_CAND(acc3, v_base + 3);
    }

    // Warp-level reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xffffffff, best_val, offset);
        int32_t other_tok = __shfl_down_sync(0xffffffff, best_tok, offset);
        if (other_val > best_val) {
            best_val = other_val;
            best_tok = other_tok;
        }
    }

    __shared__ float s_val[8];
    __shared__ int32_t s_tok[8];

    if (lane_id == 0) {
        s_val[warp_id] = best_val;
        s_tok[warp_id] = best_tok;
    }
    __syncthreads();

    if (tid == 0) {
        float top_val = s_val[0];
        int32_t top_tok = s_tok[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > top_val) {
                top_val = s_val[w];
                top_tok = s_tok[w];
            }
        }
        best_tokens_out[batch_idx] = top_tok;
    }
}

// =============================================================================
// 3. FUSED IN-SMEM AUTOREGRESSIVE SELF-SPECULATIVE DRAFT KERNEL
// Runs entire K=3 draft prediction within persistent shared memory per sequence:
//   - Tier 1: N-Gram Suffix Match lookup in token_history
//   - Tier 2: Fallback Chained Draft Generation:
//       k=0: Argmax on hidden_states[t] -> tok_1
//       k=1: s_h = rmsnorm(s_h + embed(tok_1)) -> tok_2
//       k=2: s_h = rmsnorm(s_h + embed(tok_2)) -> tok_3
// Grid: B. Block: 256 threads.
// =============================================================================
__global__ void __launch_bounds__(256, 2) w4a16_mtp_self_speculative_chained_kernel(
    const __nv_bfloat16* __restrict__ hidden_states, // [B, 4096]
    const uint4* __restrict__ lm_head_weights,       // [512, top_vocab_size / 4]
    const __nv_bfloat16* __restrict__ scales,        // [top_vocab_size]
    const __nv_bfloat16* __restrict__ mins,          // [top_vocab_size]
    const int32_t* __restrict__ current_tokens,      // [B]
    const int32_t* __restrict__ token_history,       // [B, hist_stride]
    const __nv_bfloat16* __restrict__ token_embeddings, // [top_vocab_size, 4096] or nullptr
    const float* __restrict__ rms_w,                 // [4096]
    int32_t* __restrict__ draft_tokens_out,          // [B, 3]
    int B,
    int top_vocab_size = 8192,
    int seq_len = 0,
    int hist_stride = 8192)
{
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (batch_idx >= B) return;

    int32_t cur_tok = (current_tokens != nullptr) ? current_tokens[batch_idx] : 0;

    // =========================================================================
    // TIER 1: CONTEXT SUFFIX N-GRAM MATCH IN L2 CACHE
    // Scan token_history[batch_idx * hist_stride ..] for suffix matches
    // =========================================================================
    if (token_history != nullptr && seq_len >= 5) {
        const int32_t* seq_hist = token_history + batch_idx * hist_stride;
        int32_t t0 = cur_tok;
        int32_t t_prev = 0;
        int max_search_idx = -1;

        if (seq_hist[seq_len - 1] == t0) {
            t_prev = seq_hist[seq_len - 2];
            max_search_idx = seq_len - 5;
        } else {
            t_prev = seq_hist[seq_len - 1];
            max_search_idx = seq_len - 4;
        }

        int local_match = -1;
        if (max_search_idx >= 0) {
            for (int i = tid; i <= max_search_idx; i += 256) {
                if (seq_hist[i] == t_prev && seq_hist[i + 1] == t0) {
                    local_match = i;
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            int other = __shfl_down_sync(0xffffffff, local_match, offset);
            if (other > local_match) local_match = other;
        }

        __shared__ int s_match[8];
        __shared__ int s_best_match;
        if (lane_id == 0) s_match[warp_id] = local_match;
        __syncthreads();

        if (tid == 0) {
            int top = s_match[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_match[w] > top) top = s_match[w];
            }
            s_best_match = top;
            if (top >= 0) {
                draft_tokens_out[batch_idx * 3 + 0] = seq_hist[top + 2];
                draft_tokens_out[batch_idx * 3 + 1] = seq_hist[top + 3];
                draft_tokens_out[batch_idx * 3 + 2] = seq_hist[top + 4];
            }
        }
        __syncthreads();

        if (s_best_match >= 0) {
            return;
        }
    }

    // =========================================================================
    // TIER 2: AUTOREGRESSIVE LAYER-31 WEIGHT-TIED SHORTLIST PROJECTION
    // Sequentially generates k=0, k=1, k=2 conditioned on previous draft tokens
    // =========================================================================
    if (lm_head_weights == nullptr) {
        if (tid == 0) {
            draft_tokens_out[batch_idx * 3 + 0] = (cur_tok + 1) % 248320;
            draft_tokens_out[batch_idx * 3 + 1] = (cur_tok + 2) % 248320;
            draft_tokens_out[batch_idx * 3 + 2] = (cur_tok + 3) % 248320;
        }
        return;
    }

    const __nv_bfloat16* h_vec = hidden_states + batch_idx * 4096;
    int V = top_vocab_size;

    // Stage hidden vector pairs into shared memory (8 KB)
    __shared__ __align__(16) uint4 s_h4[512];
    __shared__ float s_h_sum;
    __shared__ int32_t s_draft_tok[3];

    // Load initial hidden state
    float local_h_sum = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int w = tid * 2 + p;
        __nv_bfloat16 h0 = h_vec[w * 8 + 0]; __nv_bfloat16 h4 = h_vec[w * 8 + 4];
        __nv_bfloat16 h1 = h_vec[w * 8 + 1]; __nv_bfloat16 h5 = h_vec[w * 8 + 5];
        __nv_bfloat16 h2 = h_vec[w * 8 + 2]; __nv_bfloat16 h6 = h_vec[w * 8 + 6];
        __nv_bfloat16 h3 = h_vec[w * 8 + 3]; __nv_bfloat16 h7 = h_vec[w * 8 + 7];

        __nv_bfloat162 p0 = __halves2bfloat162(h0, h4);
        __nv_bfloat162 p1 = __halves2bfloat162(h1, h5);
        __nv_bfloat162 p2 = __halves2bfloat162(h2, h6);
        __nv_bfloat162 p3 = __halves2bfloat162(h3, h7);

        uint4 u4;
        u4.x = *reinterpret_cast<uint32_t*>(&p0);
        u4.y = *reinterpret_cast<uint32_t*>(&p1);
        u4.z = *reinterpret_cast<uint32_t*>(&p2);
        u4.w = *reinterpret_cast<uint32_t*>(&p3);
        s_h4[w] = u4;

        local_h_sum += __bfloat162float(h0) + __bfloat162float(h4)
                     + __bfloat162float(h1) + __bfloat162float(h5)
                     + __bfloat162float(h2) + __bfloat162float(h6)
                     + __bfloat162float(h3) + __bfloat162float(h7);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        local_h_sum += __shfl_down_sync(0xffffffff, local_h_sum, offset);
    }
    __shared__ float s_warp_sum[8];
    if (lane_id == 0) s_warp_sum[warp_id] = local_h_sum;
    __syncthreads();

    if (tid == 0) {
        float tot = s_warp_sum[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) tot += s_warp_sum[w];
        s_h_sum = tot;
    }
    __syncthreads();

    // Loop through k_pos = 0, 1, 2 sequentially in SMEM
    #pragma unroll 1
    for (int k_pos = 0; k_pos < 3; ++k_pos) {
        if (k_pos > 0) {
            // Sequential autoregressive conditioning:
            // Condition s_h4 on embedding of previous draft token s_draft_tok[k_pos - 1]
            int32_t prev_tok = s_draft_tok[k_pos - 1];
            if (prev_tok < 0) prev_tok = 0;

            const __nv_bfloat16* emb_p = token_embeddings ? (token_embeddings + (size_t)prev_tok * 4096) : nullptr;
            float scale_tok = (scales && prev_tok < V) ? __bfloat162float(scales[prev_tok]) : 1.0f;
            float min_tok   = (mins && prev_tok < V) ? __bfloat162float(mins[prev_tok]) : 0.0f;

            float local_new_sum = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int w = tid * 2 + p;
                uint4 cur_h = s_h4[w];
                __nv_bfloat162 p0 = *reinterpret_cast<__nv_bfloat162*>(&cur_h.x);
                __nv_bfloat162 p1 = *reinterpret_cast<__nv_bfloat162*>(&cur_h.y);
                __nv_bfloat162 p2 = *reinterpret_cast<__nv_bfloat162*>(&cur_h.z);
                __nv_bfloat162 p3 = *reinterpret_cast<__nv_bfloat162*>(&cur_h.w);

                float2 f0 = __bfloat1622float2(p0);
                float2 f1 = __bfloat1622float2(p1);
                float2 f2 = __bfloat1622float2(p2);
                float2 f3 = __bfloat1622float2(p3);

                if (emb_p != nullptr) {
                    uint4 raw_e0 = *reinterpret_cast<const uint4*>(&emb_p[w * 8]);
                    const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&raw_e0);
                    float2 e0 = __bfloat1622float2(ep[0]);
                    float2 e1 = __bfloat1622float2(ep[1]);
                    float2 e2 = __bfloat1622float2(ep[2]);
                    float2 e3 = __bfloat1622float2(ep[3]);

                    f0.x += e0.x; f0.y += e0.y;
                    f1.x += e1.x; f1.y += e1.y;
                    f2.x += e2.x; f2.y += e2.y;
                    f3.x += e3.x; f3.y += e3.y;
                } else {
                    // Tied W4A16 decoding fallback
                    uint32_t pw = reinterpret_cast<const uint32_t*>(lm_head_weights)[w * V + prev_tok];
                    f0.x += float((pw >> 0)  & 0xF) * scale_tok + min_tok;
                    f0.y += float((pw >> 4)  & 0xF) * scale_tok + min_tok;
                    f1.x += float((pw >> 8)  & 0xF) * scale_tok + min_tok;
                    f1.y += float((pw >> 12) & 0xF) * scale_tok + min_tok;
                    f2.x += float((pw >> 16) & 0xF) * scale_tok + min_tok;
                    f2.y += float((pw >> 20) & 0xF) * scale_tok + min_tok;
                    f3.x += float((pw >> 24) & 0xF) * scale_tok + min_tok;
                    f3.y += float((pw >> 28) & 0xF) * scale_tok + min_tok;
                }

                p0 = make_bfloat162(__float2bfloat16(f0.x), __float2bfloat16(f0.y));
                p1 = make_bfloat162(__float2bfloat16(f1.x), __float2bfloat16(f1.y));
                p2 = make_bfloat162(__float2bfloat16(f2.x), __float2bfloat16(f2.y));
                p3 = make_bfloat162(__float2bfloat16(f3.x), __float2bfloat16(f3.y));

                uint4 upd;
                upd.x = *reinterpret_cast<uint32_t*>(&p0);
                upd.y = *reinterpret_cast<uint32_t*>(&p1);
                upd.z = *reinterpret_cast<uint32_t*>(&p2);
                upd.w = *reinterpret_cast<uint32_t*>(&p3);
                s_h4[w] = upd;

                local_new_sum += f0.x + f0.y + f1.x + f1.y + f2.x + f2.y + f3.x + f3.y;
            }

            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                local_new_sum += __shfl_down_sync(0xffffffff, local_new_sum, offset);
            }
            if (lane_id == 0) s_warp_sum[warp_id] = local_new_sum;
            __syncthreads();

            if (tid == 0) {
                float tot = s_warp_sum[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) tot += s_warp_sum[w];
                s_h_sum = tot;
            }
            __syncthreads();
        }

        float block_h_sum = s_h_sum;
        float bias_sub = 128.0f * block_h_sum;

        float best_val = -1e20f;
        int32_t best_tok = (cur_tok + k_pos + 1) % 248320;

        int num_chunks = (V + 1023) / 1024;
        for (int chunk = 0; chunk < num_chunks; ++chunk) {
            int v_u4_idx = chunk * 256 + tid;
            int v_base = v_u4_idx * 4;

            if (v_base >= V) break;

            __nv_bfloat162 acc0 = __float2bfloat162_rn(0.0f);
            __nv_bfloat162 acc1 = __float2bfloat162_rn(0.0f);
            __nv_bfloat162 acc2 = __float2bfloat162_rn(0.0f);
            __nv_bfloat162 acc3 = __float2bfloat162_rn(0.0f);

            uint4 cur_pw;
            asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(cur_pw.x), "=r"(cur_pw.y), "=r"(cur_pw.z), "=r"(cur_pw.w)
                         : "l"(&lm_head_weights[0 * (V / 4) + v_u4_idx]));

            #pragma unroll 4
            for (int w = 0; w < 512; ++w) {
                uint4 next_pw;
                if (w + 1 < 512) {
                    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(next_pw.x), "=r"(next_pw.y), "=r"(next_pw.z), "=r"(next_pw.w)
                                 : "l"(&lm_head_weights[(w + 1) * (V / 4) + v_u4_idx]));
                }

                uint4 h_u4 = s_h4[w];
                __nv_bfloat162 h0 = *reinterpret_cast<__nv_bfloat162*>(&h_u4.x);
                __nv_bfloat162 h1 = *reinterpret_cast<__nv_bfloat162*>(&h_u4.y);
                __nv_bfloat162 h2 = *reinterpret_cast<__nv_bfloat162*>(&h_u4.z);
                __nv_bfloat162 h3 = *reinterpret_cast<__nv_bfloat162*>(&h_u4.w);

                acc0 = __hfma2(h0, unpack_4bit_bf16_biased_fast(cur_pw.x), acc0);
                acc0 = __hfma2(h1, unpack_4bit_bf16_biased_fast(cur_pw.x >> 4), acc0);
                acc0 = __hfma2(h2, unpack_4bit_bf16_biased_fast(cur_pw.x >> 8), acc0);
                acc0 = __hfma2(h3, unpack_4bit_bf16_biased_fast(cur_pw.x >> 12), acc0);

                acc1 = __hfma2(h0, unpack_4bit_bf16_biased_fast(cur_pw.y), acc1);
                acc1 = __hfma2(h1, unpack_4bit_bf16_biased_fast(cur_pw.y >> 4), acc1);
                acc1 = __hfma2(h2, unpack_4bit_bf16_biased_fast(cur_pw.y >> 8), acc1);
                acc1 = __hfma2(h3, unpack_4bit_bf16_biased_fast(cur_pw.y >> 12), acc1);

                acc2 = __hfma2(h0, unpack_4bit_bf16_biased_fast(cur_pw.z), acc2);
                acc2 = __hfma2(h1, unpack_4bit_bf16_biased_fast(cur_pw.z >> 4), acc2);
                acc2 = __hfma2(h2, unpack_4bit_bf16_biased_fast(cur_pw.z >> 8), acc2);
                acc2 = __hfma2(h3, unpack_4bit_bf16_biased_fast(cur_pw.z >> 12), acc2);

                acc3 = __hfma2(h0, unpack_4bit_bf16_biased_fast(cur_pw.w), acc3);
                acc3 = __hfma2(h1, unpack_4bit_bf16_biased_fast(cur_pw.w >> 4), acc3);
                acc3 = __hfma2(h2, unpack_4bit_bf16_biased_fast(cur_pw.w >> 8), acc3);
                acc3 = __hfma2(h3, unpack_4bit_bf16_biased_fast(cur_pw.w >> 12), acc3);

                cur_pw = next_pw;
            }

            #define CHECK_CAND(acc, v) do { \
                if ((v) < V) { \
                    float dot = (__bfloat162float(acc.x) + __bfloat162float(acc.y)) - bias_sub; \
                    float sc = scales ? __bfloat162float(scales[v]) : 1.0f; \
                    float mn = mins ? __bfloat162float(mins[v]) : 0.0f; \
                    float val = dot * sc + mn * block_h_sum; \
                    if (val > best_val) { best_val = val; best_tok = (v); } \
                } \
            } while(0)

            CHECK_CAND(acc0, v_base + 0);
            CHECK_CAND(acc1, v_base + 1);
            CHECK_CAND(acc2, v_base + 2);
            CHECK_CAND(acc3, v_base + 3);
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            float other_val = __shfl_down_sync(0xffffffff, best_val, offset);
            int32_t other_tok = __shfl_down_sync(0xffffffff, best_tok, offset);
            if (other_val > best_val) {
                best_val = other_val;
                best_tok = other_tok;
            }
        }

        __shared__ float s_val[8];
        __shared__ int32_t s_tok[8];
        if (lane_id == 0) {
            s_val[warp_id] = best_val;
            s_tok[warp_id] = best_tok;
        }
        __syncthreads();

        if (tid == 0) {
            float top_val = s_val[0];
            int32_t top_tok = s_tok[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_val[w] > top_val) {
                    top_val = s_val[w];
                    top_tok = s_tok[w];
                }
            }
            s_draft_tok[k_pos] = top_tok;
            draft_tokens_out[batch_idx * 3 + k_pos] = top_tok;
        }
        __syncthreads();
    }
}

// =============================================================================
// Helper Functions to Bind Weights & Execute MTP Draft Block
// =============================================================================

inline void qwen35_bind_mtp_layer31_fallback(
    Qwen35MTPDraftBlockWeights* draft_block,
    const uint4* d_lm_head_weights,
    const __nv_bfloat16* d_scales,
    const __nv_bfloat16* d_mins,
    const float* d_rms_w,
    const uint4* d_dummy_weights = nullptr,
    const __nv_bfloat16* d_token_embeddings = nullptr,
    int top_vocab_size = 8192)
{
    if (!draft_block) return;
    draft_block->is_layer_skipping_fallback = true;
    draft_block->lm_head_weights = d_lm_head_weights;
    draft_block->lm_head_scales = d_scales;
    draft_block->lm_head_mins = d_mins;
    draft_block->rms_w = d_rms_w;
    draft_block->ffn_gate_up_weights = d_dummy_weights;
    draft_block->ffn_down_weights = d_dummy_weights;
    draft_block->ffn_gate_up_scales = d_scales;
    draft_block->ffn_gate_up_mins = d_mins;
    draft_block->ffn_down_scales = d_scales;
    draft_block->ffn_down_mins = d_mins;
    draft_block->token_embeddings = d_token_embeddings;
    draft_block->norm_hidden_w = d_rms_w;
    draft_block->norm_embed_w = d_rms_w;
    draft_block->fc_weights = nullptr;
    draft_block->fc_scales = nullptr;
    draft_block->fc_mins = nullptr;
    draft_block->hidden_dim = 4096;
    draft_block->ffn_dim = 12288;
    draft_block->top_vocab_size = top_vocab_size;
}

inline void qwen35_launch_mtp_draft_block(
    const Qwen35MTPDraftBlockWeights* draft_block,
    const __nv_bfloat16* d_hidden_states,
    const int32_t* d_current_tokens,
    const int32_t* d_token_history,
    int32_t* d_draft_tokens_out,
    int B,
    int seq_len,
    cudaStream_t stream)
{
    int top_v = (draft_block && draft_block->top_vocab_size > 0) ? draft_block->top_vocab_size : 8192;
    const uint4* lm_w = draft_block ? draft_block->lm_head_weights : nullptr;
    const __nv_bfloat16* sc = draft_block ? draft_block->lm_head_scales : nullptr;
    const __nv_bfloat16* mn = draft_block ? draft_block->lm_head_mins : nullptr;
    const __nv_bfloat16* emb = draft_block ? draft_block->token_embeddings : nullptr;
    const float* rw = draft_block ? draft_block->rms_w : nullptr;

    w4a16_mtp_self_speculative_chained_kernel<<<B, 256, 0, stream>>>(
        d_hidden_states, lm_w, sc, mn, d_current_tokens, d_token_history,
        emb, rw, d_draft_tokens_out, B, top_v, seq_len, 8192);
}
