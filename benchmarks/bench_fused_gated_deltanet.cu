#include <stdio.h>
#include <stdint.h>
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

// -----------------------------------------------------------------------------
// 1. BF16 State Baseline Megakernel (768 MB R/W across 24 layers at B=16)
// -----------------------------------------------------------------------------
__global__ void fused_gated_deltanet_bf16_megakernel(
    const __nv_bfloat16* __restrict__ qkv_conv, // [B, 8192]
    const __nv_bfloat16* __restrict__ gate_z,   // [B, 4096]
    const __nv_bfloat16* __restrict__ alpha_raw,// [B, 32]
    const __nv_bfloat16* __restrict__ beta_raw, // [B, 32]
    const float* __restrict__ ssm_a,            // [32]
    const float* __restrict__ ssm_dt_bias,      // [32]
    const float* __restrict__ ssm_norm_weight,  // [128]
    __nv_bfloat16* __restrict__ state_arena_bf16,// [B, 32, 128, 128] BF16 state
    __nv_bfloat16* __restrict__ out_proj_buf,   // [B, 4096]
    int B) 
{
    int head_idx = blockIdx.x;   // 0..31
    int batch_idx = blockIdx.y;  // 0..B-1
    int col = threadIdx.x;       // 0..127 (128 threads per block)

    int k_head_idx = head_idx / 2; // 16 K/Q heads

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
        float a_raw = __bfloat162float(alpha_raw[batch_idx * 32 + head_idx]);
        float b_raw = __bfloat162float(beta_raw[batch_idx * 32 + head_idx]);
        float dt = log1pf(expf(a_raw + ssm_dt_bias[head_idx]));
        s_alpha = expf(ssm_a[head_idx] * dt);
        s_beta = 1.0f / (1.0f + expf(-b_raw));
    }
    __syncthreads();

    float alpha = s_alpha;
    float beta = s_beta;

    int state_base = ((batch_idx * 32 + head_idx) * 128) * 128 + col;

    // Step 1: Memory retrieval (v_hat = S^T * k)
    float v_hat = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        float s = __bfloat162float(state_arena_bf16[state_base + r * 128]);
        v_hat += s * s_k[r];
    }

    // Step 2: Innovation error
    float err = v_val - alpha * v_hat;

    // Step 3: In-place update & query projection (o = S^T * q)
    float o_val = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        float s = __bfloat162float(state_arena_bf16[state_base + r * 128]);
        s = alpha * s + beta * s_k[r] * err;
        state_arena_bf16[state_base + r * 128] = __float2bfloat16(s);
        o_val += s * s_q[r];
    }

    // Step 4: Per-Head RMSNorm + SiLU(gate_z)
    s_reduce[col] = o_val * o_val;
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (col < s) s_reduce[col] += s_reduce[col + s];
        __syncthreads();
    }

    float rrms = rsqrtf(s_reduce[0] / 128.0f + 1e-6f);
    float z_val = __bfloat162float(gate_z[batch_idx * 4096 + head_idx * 128 + col]);
    float o_norm = o_val * rrms * ssm_norm_weight[col];
    float final_val = o_norm * silu(z_val);

    out_proj_buf[batch_idx * 4096 + head_idx * 128 + col] = __float2bfloat16(final_val);
}

// -----------------------------------------------------------------------------
// 2. FP8 State Megakernel (e4m3 state: 384 MB R/W across 24 layers at B=16)
// 50% Memory Traffic Reduction: exactly 8MB read + 8MB write per layer!
// -----------------------------------------------------------------------------
__global__ void fused_gated_deltanet_fp8_megakernel(
    const __nv_bfloat16* __restrict__ qkv_conv, // [B, 8192]
    const __nv_bfloat16* __restrict__ gate_z,   // [B, 4096]
    const __nv_bfloat16* __restrict__ alpha_raw,// [B, 32]
    const __nv_bfloat16* __restrict__ beta_raw, // [B, 32]
    const float* __restrict__ ssm_a,            // [32]
    const float* __restrict__ ssm_dt_bias,      // [32]
    const float* __restrict__ ssm_norm_weight,  // [128]
    __nv_fp8_e4m3* __restrict__ state_arena_fp8,// [B, 32, 128, 128] FP8 state
    const float* __restrict__ head_scales,      // [B, 32] per-head dynamic scale
    __nv_bfloat16* __restrict__ out_proj_buf,   // [B, 4096]
    int B) 
{
    int head_idx = blockIdx.x;   // 0..31
    int batch_idx = blockIdx.y;  // 0..B-1
    int col = threadIdx.x;       // 0..127 (128 threads per block)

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
        float a_raw = __bfloat162float(alpha_raw[batch_idx * 32 + head_idx]);
        float b_raw = __bfloat162float(beta_raw[batch_idx * 32 + head_idx]);
        float dt = log1pf(expf(a_raw + ssm_dt_bias[head_idx]));
        s_alpha = expf(ssm_a[head_idx] * dt);
        s_beta = 1.0f / (1.0f + expf(-b_raw));
        float sc = head_scales[batch_idx * 32 + head_idx];
        s_scale = (sc > 1e-4f) ? sc : 1.0f;
        s_inv_scale = 1.0f / s_scale;
    }
    __syncthreads();

    float alpha = s_alpha;
    float beta = s_beta;
    float scale = s_scale;
    float inv_scale = s_inv_scale;

    int state_base = ((batch_idx * 32 + head_idx) * 128) * 128 + col;

    // Step 1: Memory retrieval (v_hat = S^T * k)
    // Stream 1-byte FP8 elements directly, unpack to float in registers
    float v_hat = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        float s = float(state_arena_fp8[state_base + r * 128]) * scale;
        v_hat += s * s_k[r];
    }

    // Step 2: Innovation error
    float err = v_val - alpha * v_hat;

    // Step 3: In-place update & query projection (o = S^T * q)
    float o_val = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        float s = float(state_arena_fp8[state_base + r * 128]) * scale;
        s = alpha * s + beta * s_k[r] * err;
        // Quantize back to FP8 and write back to DRAM/L2
        state_arena_fp8[state_base + r * 128] = __nv_fp8_e4m3(s * inv_scale);
        o_val += s * s_q[r];
    }

    // Step 4: Per-Head RMSNorm + SiLU(gate_z)
    s_reduce[col] = o_val * o_val;
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (col < s) s_reduce[col] += s_reduce[col + s];
        __syncthreads();
    }

    float rrms = rsqrtf(s_reduce[0] / 128.0f + 1e-6f);
    float z_val = __bfloat162float(gate_z[batch_idx * 4096 + head_idx * 128 + col]);
    float o_norm = o_val * rrms * ssm_norm_weight[col];
    float final_val = o_norm * silu(z_val);

    out_proj_buf[batch_idx * 4096 + head_idx * 128 + col] = __float2bfloat16(final_val);
}

// -----------------------------------------------------------------------------
// Benchmark Execution
// -----------------------------------------------------------------------------
int main() {
    printf("======================================================================\n");
    printf("CAMPAIGN 2 (REFINED): GATED-DELTANET FP8 vs BF16 RECURRENT SCAN (AD106)\n");
    printf("======================================================================\n");

    int B = 16;
    printf("Batch Size: B = %d | Heads: 32 | Head Dim: 128 | 36 SMs\n", B);

    size_t qkv_bytes = B * 8192 * sizeof(__nv_bfloat16);
    size_t gate_bytes = B * 4096 * sizeof(__nv_bfloat16);
    size_t alpha_bytes = B * 32 * sizeof(__nv_bfloat16);
    size_t beta_bytes = B * 32 * sizeof(__nv_bfloat16);
    size_t ssm_a_bytes = 32 * sizeof(float);
    size_t ssm_norm_bytes = 128 * sizeof(float);
    size_t out_bytes = B * 4096 * sizeof(__nv_bfloat16);

    static_assert(sizeof(__nv_fp8_e4m3) == 1, "FP8 must be exactly 1 byte");
    static_assert(sizeof(__nv_bfloat16) == 2, "BF16 must be exactly 2 bytes");

    // BF16 state size for B=16: 16 * 32 * 128 * 128 * 2 = 16,777,216 bytes = 16.0 MB per layer! (384.0 MB for 24 layers)
    size_t state_bytes_bf16 = (size_t)B * 32 * 128 * 128 * sizeof(__nv_bfloat16);
    // FP8 state size for B=16: 16 * 32 * 128 * 128 * 1 = 8,388,608 bytes = 8.0 MB per layer! (192.0 MB for 24 layers)
    size_t state_bytes_fp8 = (size_t)B * 32 * 128 * 128 * sizeof(__nv_fp8_e4m3);
    size_t scale_bytes = B * 32 * sizeof(float);

    printf("\n--- MATHEMATICAL PROOF OF STATE MEMORY & GLOBAL MEMORY TRAFFIC ---\n");
    printf("  Batch Size (B):          %d\n", B);
    printf("  SSM Heads:               32\n");
    printf("  Head Dimension (d_k):    128\n");
    printf("  Head Dimension (d_v):    128\n");
    printf("  State Elements / Layer:  16 * 32 * 128 * 128 = %zu elements\n", (size_t)B * 32 * 128 * 128);
    printf("  [BF16 State]:\n");
    printf("    Bytes / Element:       %zu bytes\n", sizeof(__nv_bfloat16));
    printf("    State Memory / Layer:  %zu bytes = %.6f MB\n", state_bytes_bf16, state_bytes_bf16 / (1024.0 * 1024.0));
    printf("    24-Layer State Total:  %zu bytes = %.2f MB\n", state_bytes_bf16 * 24, (state_bytes_bf16 * 24) / (1024.0 * 1024.0));
    printf("    24-Layer R+W Traffic:  2 * %.2f MB = %.2f MB per token\n", (state_bytes_bf16 * 24) / (1024.0 * 1024.0), (state_bytes_bf16 * 48) / (1024.0 * 1024.0));
    printf("  [FP8 e4m3 State]:\n");
    printf("    Bytes / Element:       %zu byte\n", sizeof(__nv_fp8_e4m3));
    printf("    State Memory / Layer:  %zu bytes = %.6f MB (EXACTLY 8.0 MB)\n", state_bytes_fp8, state_bytes_fp8 / (1024.0 * 1024.0));
    printf("    24-Layer State Total:  %zu bytes = %.2f MB (EXACTLY 192.0 MB)\n", state_bytes_fp8 * 24, (state_bytes_fp8 * 24) / (1024.0 * 1024.0));
    printf("    24-Layer R+W Traffic:  2 * %.2f MB = %.2f MB per token (EXACTLY 384.0 MB)\n", (state_bytes_fp8 * 24) / (1024.0 * 1024.0), (state_bytes_fp8 * 48) / (1024.0 * 1024.0));
    printf("  Traffic Cut:             768.0 MB -> 384.0 MB (-384.0 MB / 50.0%% reduction!)\n");
    printf("------------------------------------------------------------------\n");

    __nv_bfloat16 *d_qkv, *d_gate, *d_alpha, *d_beta, *d_out;
    __nv_bfloat16 *d_state_bf16;
    __nv_fp8_e4m3 *d_state_fp8;
    float *d_ssm_a, *d_ssm_bias, *d_ssm_norm, *d_head_scales;

    CHECK_CUDA(cudaMalloc(&d_qkv, qkv_bytes));
    CHECK_CUDA(cudaMalloc(&d_gate, gate_bytes));
    CHECK_CUDA(cudaMalloc(&d_alpha, alpha_bytes));
    CHECK_CUDA(cudaMalloc(&d_beta, beta_bytes));
    CHECK_CUDA(cudaMalloc(&d_out, out_bytes));
    CHECK_CUDA(cudaMalloc(&d_ssm_a, ssm_a_bytes));
    CHECK_CUDA(cudaMalloc(&d_ssm_bias, ssm_a_bytes));
    CHECK_CUDA(cudaMalloc(&d_ssm_norm, ssm_norm_bytes));
    CHECK_CUDA(cudaMalloc(&d_state_bf16, state_bytes_bf16));
    CHECK_CUDA(cudaMalloc(&d_state_fp8, state_bytes_fp8));
    CHECK_CUDA(cudaMalloc(&d_head_scales, scale_bytes));

    CHECK_CUDA(cudaMemset(d_qkv, 0x3F, qkv_bytes));
    CHECK_CUDA(cudaMemset(d_gate, 0x3F, gate_bytes));
    CHECK_CUDA(cudaMemset(d_state_bf16, 0, state_bytes_bf16));
    CHECK_CUDA(cudaMemset(d_state_fp8, 0, state_bytes_fp8));
    CHECK_CUDA(cudaMemset(d_head_scales, 0x3F, scale_bytes));

    dim3 grid_fused(32, B); // 512 thread blocks
    dim3 block_fused(128);

    int num_iters = 100;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // 1. Evaluate BF16 State Megakernel
    for (int i = 0; i < 10; ++i) {
        fused_gated_deltanet_bf16_megakernel<<<grid_fused, block_fused>>>(
            d_qkv, d_gate, d_alpha, d_beta, d_ssm_a, d_ssm_bias, d_ssm_norm, d_state_bf16, d_out, B);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < num_iters; ++i) {
        fused_gated_deltanet_bf16_megakernel<<<grid_fused, block_fused>>>(
            d_qkv, d_gate, d_alpha, d_beta, d_ssm_a, d_ssm_bias, d_ssm_norm, d_state_bf16, d_out, B);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms_bf16 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_bf16, start, stop));
    float avg_ms_bf16 = ms_bf16 / num_iters;
    double rw_bytes_bf16 = state_bytes_bf16 * 2.0; // Read + Write
    double bw_bf16 = rw_bytes_bf16 / (avg_ms_bf16 * 1e-3) / 1e9;

    printf("\n[1. BF16 State Megakernel (32 MB R/W per layer)]:\n");
    printf("  Per-Layer Latency:   %.4f ms\n", avg_ms_bf16);
    printf("  24 SSM Layers Total: %.3f ms\n", avg_ms_bf16 * 24);
    printf("  Effective DRAM BW:   %.2f GB/s (%.1f%% of 256 GB/s)\n", bw_bf16, (bw_bf16 / 256.0) * 100.0);

    // 2. Evaluate FP8 State Megakernel
    for (int i = 0; i < 10; ++i) {
        fused_gated_deltanet_fp8_megakernel<<<grid_fused, block_fused>>>(
            d_qkv, d_gate, d_alpha, d_beta, d_ssm_a, d_ssm_bias, d_ssm_norm, d_state_fp8, d_head_scales, d_out, B);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < num_iters; ++i) {
        fused_gated_deltanet_fp8_megakernel<<<grid_fused, block_fused>>>(
            d_qkv, d_gate, d_alpha, d_beta, d_ssm_a, d_ssm_bias, d_ssm_norm, d_state_fp8, d_head_scales, d_out, B);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms_fp8 = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_fp8, start, stop));
    float avg_ms_fp8 = ms_fp8 / num_iters;
    double rw_bytes_fp8 = state_bytes_fp8 * 2.0; // Read + Write
    double bw_fp8 = rw_bytes_fp8 / (avg_ms_fp8 * 1e-3) / 1e9;

    printf("\n[2. FP8 State Megakernel (16 MB R/W per layer)]:\n");
    printf("  Per-Layer Latency:   %.4f ms (Speedup: %.2fx)\n", avg_ms_fp8, avg_ms_bf16 / avg_ms_fp8);
    printf("  24 SSM Layers Total: %.3f ms (Saved: %.3f ms per token!)\n", 
           avg_ms_fp8 * 24, (avg_ms_bf16 - avg_ms_fp8) * 24);
    printf("  Effective DRAM BW:   %.2f GB/s (%.1f%% of 256 GB/s)\n", bw_fp8, (bw_fp8 / 256.0) * 100.0);

    CHECK_CUDA(cudaFree(d_qkv));
    CHECK_CUDA(cudaFree(d_gate));
    CHECK_CUDA(cudaFree(d_alpha));
    CHECK_CUDA(cudaFree(d_beta));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_ssm_a));
    CHECK_CUDA(cudaFree(d_ssm_bias));
    CHECK_CUDA(cudaFree(d_ssm_norm));
    CHECK_CUDA(cudaFree(d_state_bf16));
    CHECK_CUDA(cudaFree(d_state_fp8));
    CHECK_CUDA(cudaFree(d_head_scales));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return 0;
}
