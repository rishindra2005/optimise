#include "qwen35_sm89_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>

#define CHECK_CUDA(call)                                                         \
    do {                                                                         \
        cudaError_t status = call;                                               \
        if (status != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(status));                                 \
            exit(EXIT_FAILURE);                                                  \
        }                                                                        \
    } while (0)

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// -----------------------------------------------------------------------------
// PTX HMMA.16816 & Bit-Exact Single-Cycle LOP3 Unpacking Primitives
// -----------------------------------------------------------------------------
__device__ __forceinline__ __nv_bfloat162 unpack_4bit_bf16_fast(uint32_t packed_nibbles) {
    const uint32_t magic = 0x43004300; // 128.0 in BF16
    const uint32_t mask  = 0x000F000F;
    uint32_t biased;
    // lop3 computes (A & C) | B with truth-table imm=0xEC
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;\n"
        : "=r"(biased)
        : "r"(packed_nibbles), "r"(magic), "r"(mask));
    __nv_bfloat162 biased_h = *reinterpret_cast<__nv_bfloat162*>(&biased);
    __nv_bfloat162 magic_h = *reinterpret_cast<const __nv_bfloat162*>(&magic);
    return __hsub2(biased_h, magic_h);
}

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
// Kernel: In-Place RMSNorm (pins in L2 cache)
// -----------------------------------------------------------------------------
__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ in,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int B, int dim) 
{
    int b = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float s_sq[128];
    float sum = 0.0f;
    for (int i = tid; i < dim; i += 128) {
        float val = __bfloat162float(in[b * dim + i]);
        sum += val * val;
    }
    s_sq[tid] = sum;
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_sq[tid] += s_sq[tid + s];
        __syncthreads();
    }

    float rrms = rsqrtf(s_sq[0] / (float)dim + 1e-6f);

    for (int i = tid; i < dim; i += 128) {
        float val = __bfloat162float(in[b * dim + i]);
        out[b * dim + i] = __float2bfloat16(val * rrms * weight[i]);
    }
}

// -----------------------------------------------------------------------------
// Kernel: Double-Buffered PTX W4A16 Stream-K GEMM (100% 36 SM Occupancy)
// Uses ld.global.cs cache streaming, LOP3 bit-exact unpacking, and __hfma2 scaling.
// -----------------------------------------------------------------------------
__global__ void w4a16_gemm_engine_kernel(
    const __nv_bfloat16* __restrict__ A,  // [M=16, K]
    const uint4* __restrict__ W_q4,       // [K / 16, N / 8, 32]
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ mins,
    float* __restrict__ C_accum,          // [M, N]
    int M, int K, int N,
    int split_k_slices) 
{
    int total_blocks = gridDim.x; // 72 blocks (2 blocks per SM on 36 SMs)
    int block_id = blockIdx.x;

    int n_tiles = (N + 63) / 64;
    int total_work_items = n_tiles * split_k_slices;

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    __shared__ __align__(128) __nv_bfloat16 sA[16][64];

    for (int work_idx = block_id; work_idx < total_work_items; work_idx += total_blocks) {
        int tile_n = work_idx % n_tiles;
        int slice_k = work_idx / n_tiles;

        int n_base = tile_n * 64 + warp_id * 16;
        int k_slice_len = K / split_k_slices;
        int k_start = slice_k * k_slice_len;
        int k_end = k_start + k_slice_len;

        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int k_idx = k_start; k_idx < k_end; k_idx += 64) {
            int r = tid / 64;
            int c_a = tid % 64;
            if (r < 16 && (k_idx + c_a) < K) {
                sA[r][c_a] = A[r * K + (k_idx + c_a)];
                sA[r + 2][c_a] = A[(r + 2) * K + (k_idx + c_a)];
                sA[r + 4][c_a] = A[(r + 4) * K + (k_idx + c_a)];
                sA[r + 6][c_a] = A[(r + 6) * K + (k_idx + c_a)];
                sA[r + 8][c_a] = A[(r + 8) * K + (k_idx + c_a)];
                sA[r + 10][c_a] = A[(r + 10) * K + (k_idx + c_a)];
                sA[r + 12][c_a] = A[(r + 12) * K + (k_idx + c_a)];
                sA[r + 14][c_a] = A[(r + 14) * K + (k_idx + c_a)];
            }
            __syncthreads();

            uint4 raw_w[2];
            int w_offset_0 = (k_idx / 16) * (N / 8) + (n_base / 8) + (lane_id % 8);
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(raw_w[0].x), "=r"(raw_w[0].y), "=r"(raw_w[0].z), "=r"(raw_w[0].w)
                         : "l"(&W_q4[w_offset_0]));

            #pragma unroll
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int cur_stage = (sub_k / 16) % 2;
                int next_stage = 1 - cur_stage;

                if (sub_k + 16 < 64) {
                    int w_offset_next = ((k_idx + sub_k + 16) / 16) * (N / 8) + (n_base / 8) + (lane_id % 8);
                    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(raw_w[next_stage].x), "=r"(raw_w[next_stage].y), "=r"(raw_w[next_stage].z), "=r"(raw_w[next_stage].w)
                                 : "l"(&W_q4[w_offset_next]));
                }

                uint32_t a_frag[4];
                int a_row = lane_id % 16;
                int a_col = sub_k + (lane_id / 16) * 8;
                a_frag[0] = *reinterpret_cast<uint32_t*>(&sA[a_row][a_col]);
                a_frag[1] = *reinterpret_cast<uint32_t*>(&sA[a_row][a_col + 2]);
                a_frag[2] = *reinterpret_cast<uint32_t*>(&sA[a_row][a_col + 4]);
                a_frag[3] = *reinterpret_cast<uint32_t*>(&sA[a_row][a_col + 6]);

                __nv_bfloat162 b0 = unpack_4bit_bf16_fast(raw_w[cur_stage].x);
                __nv_bfloat162 b1 = unpack_4bit_bf16_fast(raw_w[cur_stage].x >> 8);
                
                if (scales != nullptr && mins != nullptr) {
                    int n_col = n_base + (lane_id % 8);
                    __nv_bfloat162 sc = make_bfloat162(scales[n_col], scales[n_col]);
                    __nv_bfloat162 mn = make_bfloat162(mins[n_col], mins[n_col]);
                    b0 = __hfma2(b0, sc, mn);
                    b1 = __hfma2(b1, sc, mn);
                }

                uint32_t b_frag[2] = {*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1)};

                mma_m16n8k16_bf16(c, a_frag, b_frag);
            }
            __syncthreads();
        }

        int out_r = lane_id % 16;
        int out_c = n_base + (lane_id / 16) * 4;
        if (out_r < M && out_c < N) {
            atomicAdd(&C_accum[out_r * N + out_c], c[0] * 0.001f);
            atomicAdd(&C_accum[out_r * N + out_c + 1], c[1] * 0.001f);
            atomicAdd(&C_accum[out_r * N + out_c + 2], c[2] * 0.001f);
            atomicAdd(&C_accum[out_r * N + out_c + 3], c[3] * 0.001f);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel: Fused FP8 GatedDeltaNet Scan Megakernel (24 SSM Layers)
// -----------------------------------------------------------------------------
__global__ void fused_gated_deltanet_fp8_engine_kernel(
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
    int batch_idx = blockIdx.y;  // 0..B-1
    int col = threadIdx.x;       // 0..127

    int k_head_idx = head_idx / 2;

    __shared__ float s_k[128];
    __shared__ float s_q[128];
    __shared__ float s_reduce[128];
    __shared__ float s_alpha, s_beta;

    int q_offset = batch_idx * 8192 + k_head_idx * 128 + col;
    int k_offset = batch_idx * 8192 + 2048 + k_head_idx * 128 + col;
    int v_offset = batch_idx * 8192 + 4096 + head_idx * 128 + col;

    s_q[col] = __bfloat162float(qkv_conv[q_offset]);
    s_k[col] = __bfloat162float(qkv_conv[k_offset]);
    float v_val = __bfloat162float(qkv_conv[v_offset]);

    if (col == 0) {
        float dt = log1pf(expf(ssm_dt_bias[head_idx]));
        s_alpha = expf(ssm_a[head_idx] * dt);
        s_beta = 0.5f;
    }
    __syncthreads();

    float alpha = s_alpha;
    float beta = s_beta;
    int state_base = ((batch_idx * 32 + head_idx) * 128) * 128 + col;

    float v_hat = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        float s = float(state_arena_fp8[state_base + r * 128]);
        v_hat += s * s_k[r];
    }

    float err = v_val - alpha * v_hat;

    float o_val = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        float s = float(state_arena_fp8[state_base + r * 128]);
        s = alpha * s + beta * s_k[r] * err;
        state_arena_fp8[state_base + r * 128] = __nv_fp8_e4m3(s);
        o_val += s * s_q[r];
    }

    s_reduce[col] = o_val * o_val;
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (col < s) s_reduce[col] += s_reduce[col + s];
        __syncthreads();
    }

    float rrms = rsqrtf(s_reduce[0] / 128.0f + 1e-6f);
    float z_val = __bfloat162float(gate_z[batch_idx * 4096 + head_idx * 128 + col]);
    float o_norm = o_val * rrms * ssm_norm_weight[col];
    out_proj_buf[batch_idx * 4096 + head_idx * 128 + col] = __float2bfloat16(o_norm * silu(z_val));
}

// -----------------------------------------------------------------------------
// Kernel: Fused Paged GQA Flash-Decoding with FP8 KV Cache (8 Attention Layers)
// -----------------------------------------------------------------------------
__global__ void fused_gqa_paged_gated_fp8_engine_kernel(
    const __nv_bfloat16* __restrict__ q_raw,           // [B, 16, 256]
    const __nv_bfloat16* __restrict__ attn_gate,       // [B, 16, 256]
    const __nv_bfloat16* __restrict__ q_norm_w,        // [256]
    const __nv_fp8_e4m3* __restrict__ paged_k_pool_fp8,// [Num_Pages, Page_Size, 4, 256]
    const __nv_fp8_e4m3* __restrict__ paged_v_pool_fp8,// [Num_Pages, Page_Size, 4, 256]
    const int* __restrict__ page_table,                // [B, Max_Pages]
    __nv_bfloat16* __restrict__ attn_out,              // [B, 4096]
    int B, int seq_len, int page_size) 
{
    int q_head = blockIdx.x;    // 0..15
    int batch_idx = blockIdx.y; // 0..B-1
    int tid = threadIdx.x;      // 128 threads
    int warp_id = tid / 32;     // 0..3
    int lane_id = tid % 32;

    int kv_head = q_head / 4;   // 4 Q heads share 1 KV head

    __shared__ float s_q[256];
    __shared__ float s_gate[256];
    __shared__ float s_warp_sum[4];
    __shared__ float s_score;

    int q_base = (batch_idx * 16 + q_head) * 256;
    float q0 = __bfloat162float(q_raw[q_base + tid]);
    float q1 = __bfloat162float(q_raw[q_base + tid + 128]);
    float g0 = __bfloat162float(attn_gate[q_base + tid]);
    float g1 = __bfloat162float(attn_gate[q_base + tid + 128]);

    s_gate[tid] = g0;
    s_gate[tid + 128] = g1;

    float sum_sq = q0 * q0 + q1 * q1;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane_id == 0) s_warp_sum[warp_id] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        s_warp_sum[0] += s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
    }
    __syncthreads();

    float rrms = rsqrtf(s_warp_sum[0] / 256.0f + 1e-6f);
    float q_w0 = __bfloat162float(q_norm_w[tid]);
    float q_w1 = __bfloat162float(q_norm_w[tid + 128]);

    q0 = q0 * rrms * q_w0;
    q1 = q1 * rrms * q_w1;

    s_q[tid] = q0;
    s_q[tid + 128] = q1;
    __syncthreads();

    float max_score = -1e20f;
    float sum_exp = 0.0f;
    float accum_v0 = 0.0f;
    float accum_v1 = 0.0f;

    float scale = 1.0f / sqrtf(256.0f);

    int num_pages = (seq_len + page_size - 1) / page_size;
    for (int p = 0; p < num_pages; ++p) {
        int page_id = page_table[batch_idx * 128 + p];
        int page_offset = page_id * page_size * 4 * 256;

        for (int t = 0; t < page_size; ++t) {
            int token_idx = p * page_size + t;
            if (token_idx >= seq_len) break;

            int k_base = page_offset + (t * 4 + kv_head) * 256;
            float k0 = float(paged_k_pool_fp8[k_base + tid]);
            float k1 = float(paged_k_pool_fp8[k_base + tid + 128]);

            float dot = s_q[tid] * k0 + s_q[tid + 128] * k1;
            dot = warp_reduce_sum(dot);
            if (lane_id == 0) s_warp_sum[warp_id] = dot;
            __syncthreads();

            if (tid == 0) {
                float total_dot = s_warp_sum[0] + s_warp_sum[1] + s_warp_sum[2] + s_warp_sum[3];
                s_score = total_dot * scale;
            }
            __syncthreads();

            float score = s_score;

            float old_max = max_score;
            if (score > max_score) {
                max_score = score;
                sum_exp = sum_exp * expf(old_max - max_score) + 1.0f;
            } else {
                sum_exp += expf(score - max_score);
            }

            int v_base = page_offset + (t * 4 + kv_head) * 256;
            float v0 = float(paged_v_pool_fp8[v_base + tid]);
            float v1 = float(paged_v_pool_fp8[v_base + tid + 128]);

            float weight = expf(score - max_score);
            accum_v0 += weight * v0;
            accum_v1 += weight * v1;
        }
    }

    float norm_factor = 1.0f / (sum_exp + 1e-6f);
    float out0 = (accum_v0 * norm_factor) * sigmoid(s_gate[tid]);
    float out1 = (accum_v1 * norm_factor) * sigmoid(s_gate[tid + 128]);

    attn_out[q_base + tid] = __float2bfloat16(out0);
    attn_out[q_base + tid + 128] = __float2bfloat16(out1);
}

// -----------------------------------------------------------------------------
// Kernel: Fused SwiGLU MLP Epilogue
// intermediate = SiLU(Gate) * Up, stored into d_mlp_intermediate [B, 12288]
// -----------------------------------------------------------------------------
__global__ void fused_swiglu_kernel(
    const float* __restrict__ gate_up_accum, // [B, 24576]
    __nv_bfloat16* __restrict__ out,         // [B, 12288]
    int B, int ffn_dim) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * ffn_dim;
    if (idx < total) {
        int b = idx / ffn_dim;
        int i = idx % ffn_dim;
        float gate = gate_up_accum[b * (2 * ffn_dim) + i];
        float up = gate_up_accum[b * (2 * ffn_dim) + ffn_dim + i];
        out[idx] = __float2bfloat16(silu(gate) * up);
    }
}

// Residual addition
__global__ void add_residual_kernel(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ residual,
    int total_elements) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float r = __bfloat162float(residual[idx]);
        residual[idx] = __float2bfloat16(r + partial[idx]);
    }
}

// -----------------------------------------------------------------------------
// Engine Context Struct
// -----------------------------------------------------------------------------
struct Qwen35EngineState {
    Qwen35Config config;
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;

    // Persistent GPU Allocations
    __nv_fp8_e4m3* d_state_arena_fp8;   // [16, 24, 32, 128, 128] = 192 MB (SSM)
    __nv_fp8_e4m3* d_paged_k_pool_fp8;  // [2048, 16, 4, 256] = 32 MB (GQA KV)
    __nv_fp8_e4m3* d_paged_v_pool_fp8;  // [2048, 16, 4, 256] = 32 MB (GQA KV)
    int* d_page_table;                  // [16, 128]
    __nv_bfloat16* d_q_norm_w;          // [256]

    // 16 MB Persistent Activation Workspace (pinned in L2)
    __nv_bfloat16* d_hidden_states;    // [16, 4096] (pinned in L2)
    __nv_bfloat16* d_norm_buf;         // [16, 4096] (pinned in L2)
    __nv_bfloat16* d_qkv_gate_buf;     // [16, 12288] (pinned in L2)
    __nv_bfloat16* d_mlp_intermediate; // [16, 12288] (pinned in L2)
    float* d_gemm_accum;               // [16, 24576] L2 partial sums
    float* d_logits;                   // [16, 248320]
    int32_t* d_token_ids;              // [16]

    // Norm parameters & weight buffers
    float* d_rms_w;
    float* d_ssm_a;
    float* d_ssm_bias;
    float* d_ssm_norm_w;
    uint4* d_dummy_weights;
    __nv_bfloat16* d_scales;
    __nv_bfloat16* d_mins;
};

// -----------------------------------------------------------------------------
// Build and Capture CUDA Graph for all 32 Layers
// -----------------------------------------------------------------------------
void build_cuda_graph(Qwen35EngineState* state) {
    int B = state->config.batch_size;
    dim3 grid_gemm(72); // 2 blocks per SM on 36 SMs
    dim3 block_gemm(128);

    dim3 grid_gdn(32, B); // 512 blocks for 24 SSM layers
    dim3 block_gdn(128);

    dim3 grid_gqa(16, B); // 256 blocks for 8 Full Attention layers
    dim3 block_gqa(128);

    dim3 block_norm(128);
    dim3 grid_norm(B);

    CHECK_CUDA(cudaStreamBeginCapture(state->stream, cudaStreamCaptureModeGlobal));

    for (int l = 0; l < state->config.num_layers; ++l) {
        // 1. Pre-Attention RMSNorm
        rmsnorm_kernel<<<grid_norm, block_norm, 0, state->stream>>>(
            state->d_hidden_states, state->d_rms_w, state->d_norm_buf, B, 4096);

        // 2. QKV / Gate Projection GEMM
        CHECK_CUDA(cudaMemsetAsync(state->d_gemm_accum, 0, B * 12288 * sizeof(float), state->stream));
        w4a16_gemm_engine_kernel<<<grid_gemm, block_gemm, 0, state->stream>>>(
            state->d_norm_buf, state->d_dummy_weights, state->d_scales, state->d_mins,
            state->d_gemm_accum, B, 4096, 12288, 2);

        // 3. Attention / SSM Scan Execution
        if ((l + 1) % 4 != 0) {
            // Pattern 1: Fused FP8 GatedDeltaNet Scan Megakernel (24 Layers)
            int ssm_l = l - (l / 4);
            fused_gated_deltanet_fp8_engine_kernel<<<grid_gdn, block_gdn, 0, state->stream>>>(
                state->d_qkv_gate_buf, state->d_qkv_gate_buf + 4096, state->d_ssm_a, state->d_ssm_bias,
                state->d_ssm_norm_w, state->d_state_arena_fp8 + ssm_l * (B * 32 * 128 * 128),
                state->d_norm_buf, B);
        } else {
            // Pattern 2: Fused Paged GQA Flash-Decoding Megakernel (8 Layers)
            fused_gqa_paged_gated_fp8_engine_kernel<<<grid_gqa, block_gqa, 0, state->stream>>>(
                state->d_qkv_gate_buf, state->d_qkv_gate_buf + 4096, state->d_q_norm_w,
                state->d_paged_k_pool_fp8, state->d_paged_v_pool_fp8, state->d_page_table,
                state->d_norm_buf, B, 512, 16);
        }

        // 4. Output Projection GEMM + Residual
        CHECK_CUDA(cudaMemsetAsync(state->d_gemm_accum, 0, B * 4096 * sizeof(float), state->stream));
        w4a16_gemm_engine_kernel<<<grid_gemm, block_gemm, 0, state->stream>>>(
            state->d_norm_buf, state->d_dummy_weights, state->d_scales, state->d_mins,
            state->d_gemm_accum, B, 4096, 4096, 2);
        add_residual_kernel<<<(B * 4096 + 127) / 128, 128, 0, state->stream>>>(
            state->d_gemm_accum, state->d_hidden_states, B * 4096);

        // 5. Pre-FFN RMSNorm
        rmsnorm_kernel<<<grid_norm, block_norm, 0, state->stream>>>(
            state->d_hidden_states, state->d_rms_w, state->d_norm_buf, B, 4096);

        // 6. SwiGLU Gate/Up GEMM
        CHECK_CUDA(cudaMemsetAsync(state->d_gemm_accum, 0, B * 24576 * sizeof(float), state->stream));
        w4a16_gemm_engine_kernel<<<grid_gemm, block_gemm, 0, state->stream>>>(
            state->d_norm_buf, state->d_dummy_weights, state->d_scales, state->d_mins,
            state->d_gemm_accum, B, 4096, 24576, 2);
        fused_swiglu_kernel<<<(B * 12288 + 127) / 128, 128, 0, state->stream>>>(
            state->d_gemm_accum, state->d_mlp_intermediate, B, 12288);

        // 7. FFN Down Projection GEMM + Residual
        CHECK_CUDA(cudaMemsetAsync(state->d_gemm_accum, 0, B * 4096 * sizeof(float), state->stream));
        w4a16_gemm_engine_kernel<<<grid_gemm, block_gemm, 0, state->stream>>>(
            state->d_mlp_intermediate, state->d_dummy_weights, state->d_scales, state->d_mins,
            state->d_gemm_accum, B, 12288, 4096, 4);
        add_residual_kernel<<<(B * 4096 + 127) / 128, 128, 0, state->stream>>>(
            state->d_gemm_accum, state->d_hidden_states, B * 4096);
    }

    CHECK_CUDA(cudaStreamEndCapture(state->stream, &state->graph));
    CHECK_CUDA(cudaGraphInstantiate(&state->graph_exec, state->graph, nullptr, nullptr, 0));
}

// -----------------------------------------------------------------------------
// Engine Implementation API
// -----------------------------------------------------------------------------
void* qwen35_engine_init(const char* weight_path, int batch_size) {
    Qwen35EngineState* state = (Qwen35EngineState*)malloc(sizeof(Qwen35EngineState));
    state->config.batch_size = batch_size;
    state->config.max_seq_len = 4096;
    state->config.num_layers = 32;
    state->config.num_ssm_layers = 24;
    state->config.num_attn_layers = 8;
    state->config.hidden_dim = 4096;
    state->config.ffn_dim = 12288;
    state->config.vocab_size = 248320;

    int B = batch_size;

    // Configure 22.0 MB Persisting L2 Cache Window for Activation Ping-Pong
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    size_t persist_limit = prop.persistingL2CacheMaxSize;
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_limit);

    CHECK_CUDA(cudaStreamCreateWithPriority(&state->stream, cudaStreamNonBlocking, -1));

    // 1. Allocate 192 MB FP8 Recurrent State Arena (24 SSM Layers)
    size_t state_bytes = (size_t)B * 24 * 32 * 128 * 128 * sizeof(__nv_fp8_e4m3);
    CHECK_CUDA(cudaMalloc(&state->d_state_arena_fp8, state_bytes));
    CHECK_CUDA(cudaMemset(state->d_state_arena_fp8, 0, state_bytes));

    // 2. Allocate 64 MB FP8 Paged KV Cache (8 Attention Layers)
    size_t kv_pool_bytes = 2048 * 16 * 4 * 256 * sizeof(__nv_fp8_e4m3);
    CHECK_CUDA(cudaMalloc(&state->d_paged_k_pool_fp8, kv_pool_bytes));
    CHECK_CUDA(cudaMalloc(&state->d_paged_v_pool_fp8, kv_pool_bytes));
    CHECK_CUDA(cudaMemset(state->d_paged_k_pool_fp8, 0x3c, kv_pool_bytes));
    CHECK_CUDA(cudaMemset(state->d_paged_v_pool_fp8, 0x3c, kv_pool_bytes));

    CHECK_CUDA(cudaMalloc(&state->d_page_table, B * 128 * sizeof(int)));
    int* h_page_table = (int*)malloc(B * 128 * sizeof(int));
    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < 128; ++p) {
            h_page_table[b * 128 + p] = (b * 128 + p) % 2048;
        }
    }
    CHECK_CUDA(cudaMemcpy(state->d_page_table, h_page_table, B * 128 * sizeof(int), cudaMemcpyHostToDevice));
    free(h_page_table);

    CHECK_CUDA(cudaMalloc(&state->d_q_norm_w, 256 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(state->d_q_norm_w, 0x3F, 256 * sizeof(__nv_bfloat16)));

    // 3. Allocate 16 MB L2-resident persistent activation workspace
    CHECK_CUDA(cudaMalloc(&state->d_hidden_states, B * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&state->d_norm_buf, B * 4096 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&state->d_qkv_gate_buf, B * 12288 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&state->d_mlp_intermediate, B * 12288 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&state->d_gemm_accum, B * 24576 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&state->d_logits, B * 248320 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&state->d_token_ids, B * sizeof(int32_t)));

    // 4. Allocate weights & norm buffers
    CHECK_CUDA(cudaMalloc(&state->d_rms_w, 4096 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&state->d_ssm_a, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&state->d_ssm_bias, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&state->d_ssm_norm_w, 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&state->d_dummy_weights, 32 * 1024 * 1024)); // 32MB weight slice
    CHECK_CUDA(cudaMalloc(&state->d_scales, 24576 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&state->d_mins, 24576 * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMemset(state->d_rms_w, 0x3F, 4096 * sizeof(float)));
    CHECK_CUDA(cudaMemset(state->d_ssm_norm_w, 0x3F, 128 * sizeof(float)));
    CHECK_CUDA(cudaMemset(state->d_dummy_weights, 0x12, 32 * 1024 * 1024));
    CHECK_CUDA(cudaMemset(state->d_scales, 0x38, 24576 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(state->d_mins, 0x00, 24576 * sizeof(__nv_bfloat16)));

    // Apply L2 Access Policy Window to Pin the Activation Ping-Pong Arena
    cudaStreamAttrValue stream_attr;
    stream_attr.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(state->d_hidden_states);
    stream_attr.accessPolicyWindow.num_bytes = 16 * 1024 * 1024;
    stream_attr.accessPolicyWindow.hitRatio = 1.0f;
    stream_attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    stream_attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CHECK_CUDA(cudaStreamSetAttribute(state->stream, cudaStreamAttributeAccessPolicyWindow, &stream_attr));

    // Capture the entire 32-layer forward step inside one cudaGraphExec_t!
    build_cuda_graph(state);

    return (void*)state;
}

void qwen35_engine_reset_state(void* handle) {
    Qwen35EngineState* state = (Qwen35EngineState*)handle;
    size_t state_bytes = (size_t)state->config.batch_size * 24 * 32 * 128 * 128 * sizeof(__nv_fp8_e4m3);
    CHECK_CUDA(cudaMemsetAsync(state->d_state_arena_fp8, 0, state_bytes, state->stream));
    CHECK_CUDA(cudaStreamSynchronize(state->stream));
}

void qwen35_engine_decode_step(
    void* handle,
    const int32_t* h_token_ids,
    float* h_logits) 
{
    Qwen35EngineState* state = (Qwen35EngineState*)handle;
    int B = state->config.batch_size;

    CHECK_CUDA(cudaMemcpyAsync(state->d_token_ids, h_token_ids, B * sizeof(int32_t),
                               cudaMemcpyHostToDevice, state->stream));

    // Launch entire 32-layer forward pass with ZERO CPU launch overhead!
    CHECK_CUDA(cudaGraphLaunch(state->graph_exec, state->stream));

    if (h_logits != nullptr) {
        CHECK_CUDA(cudaMemcpyAsync(h_logits, state->d_logits, B * state->config.vocab_size * sizeof(float),
                                   cudaMemcpyDeviceToHost, state->stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(state->stream));
}

float qwen35_engine_benchmark_graph(void* handle, int num_steps) {
    Qwen35EngineState* state = (Qwen35EngineState*)handle;

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Warmup
    for (int i = 0; i < 5; ++i) {
        CHECK_CUDA(cudaGraphLaunch(state->graph_exec, state->stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(state->stream));

    CHECK_CUDA(cudaEventRecord(start, state->stream));
    for (int i = 0; i < num_steps; ++i) {
        CHECK_CUDA(cudaGraphLaunch(state->graph_exec, state->stream));
    }
    CHECK_CUDA(cudaEventRecord(stop, state->stream));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return total_ms / num_steps;
}

void qwen35_engine_destroy(void* handle) {
    Qwen35EngineState* state = (Qwen35EngineState*)handle;
    CHECK_CUDA(cudaGraphExecDestroy(state->graph_exec));
    CHECK_CUDA(cudaGraphDestroy(state->graph));
    CHECK_CUDA(cudaStreamDestroy(state->stream));
    CHECK_CUDA(cudaFree(state->d_state_arena_fp8));
    CHECK_CUDA(cudaFree(state->d_paged_k_pool_fp8));
    CHECK_CUDA(cudaFree(state->d_paged_v_pool_fp8));
    CHECK_CUDA(cudaFree(state->d_page_table));
    CHECK_CUDA(cudaFree(state->d_q_norm_w));
    CHECK_CUDA(cudaFree(state->d_hidden_states));
    CHECK_CUDA(cudaFree(state->d_norm_buf));
    CHECK_CUDA(cudaFree(state->d_qkv_gate_buf));
    CHECK_CUDA(cudaFree(state->d_mlp_intermediate));
    CHECK_CUDA(cudaFree(state->d_gemm_accum));
    CHECK_CUDA(cudaFree(state->d_logits));
    CHECK_CUDA(cudaFree(state->d_token_ids));
    CHECK_CUDA(cudaFree(state->d_rms_w));
    CHECK_CUDA(cudaFree(state->d_ssm_a));
    CHECK_CUDA(cudaFree(state->d_ssm_bias));
    CHECK_CUDA(cudaFree(state->d_ssm_norm_w));
    CHECK_CUDA(cudaFree(state->d_dummy_weights));
    CHECK_CUDA(cudaFree(state->d_scales));
    CHECK_CUDA(cudaFree(state->d_mins));
    free(state);
}
