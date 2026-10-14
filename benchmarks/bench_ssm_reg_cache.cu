#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>

#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

// -----------------------------------------------------------------------------
// Baseline FP8 Megakernel (reads state twice from global memory)
// -----------------------------------------------------------------------------
__global__ void ssm_baseline_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ gate_z,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_norm_weight,
    __nv_fp8_e4m3* __restrict__ state_arena_fp8,
    __nv_bfloat16* __restrict__ out_proj_buf,
    int B) 
{
    int head_idx = blockIdx.x;
    int batch_idx = blockIdx.y;
    int col = threadIdx.x;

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
// Upgraded FP8 Megakernel with 32-Register In-Flight State Cache (Single GMEM Read)
// -----------------------------------------------------------------------------
__global__ void ssm_reg_cached_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ gate_z,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_norm_weight,
    __nv_fp8_e4m3* __restrict__ state_arena_fp8,
    __nv_bfloat16* __restrict__ out_proj_buf,
    int B) 
{
    int head_idx = blockIdx.x;
    int batch_idx = blockIdx.y;
    int col = threadIdx.x;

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

    // Cache all 128 FP8 elements in 32 uint32_t registers
    uint32_t s_fp8[32];
    float v_hat = 0.0f;

    #pragma unroll 4
    for (int g = 0; g < 32; ++g) {
        int r0 = 4 * g + 0;
        int r1 = 4 * g + 1;
        int r2 = 4 * g + 2;
        int r3 = 4 * g + 3;

        __nv_fp8_e4m3 b0 = state_arena_fp8[state_base + r0 * 128];
        __nv_fp8_e4m3 b1 = state_arena_fp8[state_base + r1 * 128];
        __nv_fp8_e4m3 b2 = state_arena_fp8[state_base + r2 * 128];
        __nv_fp8_e4m3 b3 = state_arena_fp8[state_base + r3 * 128];

        uint8_t u0 = *reinterpret_cast<uint8_t*>(&b0);
        uint8_t u1 = *reinterpret_cast<uint8_t*>(&b1);
        uint8_t u2 = *reinterpret_cast<uint8_t*>(&b2);
        uint8_t u3 = *reinterpret_cast<uint8_t*>(&b3);

        s_fp8[g] = ((uint32_t)u3 << 24) | ((uint32_t)u2 << 16) | ((uint32_t)u1 << 8) | ((uint32_t)u0);

        v_hat += float(b0) * s_k[r0] +
                 float(b1) * s_k[r1] +
                 float(b2) * s_k[r2] +
                 float(b3) * s_k[r3];
    }

    float err = v_val - alpha * v_hat;
    float o_val = 0.0f;

    #pragma unroll 4
    for (int g = 0; g < 32; ++g) {
        int r0 = 4 * g + 0;
        int r1 = 4 * g + 1;
        int r2 = 4 * g + 2;
        int r3 = 4 * g + 3;

        uint32_t p = s_fp8[g];
        uint8_t u0 = p & 0xFF;
        uint8_t u1 = (p >> 8) & 0xFF;
        uint8_t u2 = (p >> 16) & 0xFF;
        uint8_t u3 = (p >> 24) & 0xFF;

        __nv_fp8_e4m3 b0 = *reinterpret_cast<__nv_fp8_e4m3*>(&u0);
        __nv_fp8_e4m3 b1 = *reinterpret_cast<__nv_fp8_e4m3*>(&u1);
        __nv_fp8_e4m3 b2 = *reinterpret_cast<__nv_fp8_e4m3*>(&u2);
        __nv_fp8_e4m3 b3 = *reinterpret_cast<__nv_fp8_e4m3*>(&u3);

        float s0 = alpha * float(b0) + beta * s_k[r0] * err;
        float s1 = alpha * float(b1) + beta * s_k[r1] * err;
        float s2 = alpha * float(b2) + beta * s_k[r2] * err;
        float s3 = alpha * float(b3) + beta * s_k[r3] * err;

        state_arena_fp8[state_base + r0 * 128] = __nv_fp8_e4m3(s0);
        state_arena_fp8[state_base + r1 * 128] = __nv_fp8_e4m3(s1);
        state_arena_fp8[state_base + r2 * 128] = __nv_fp8_e4m3(s2);
        state_arena_fp8[state_base + r3 * 128] = __nv_fp8_e4m3(s3);

        o_val += s0 * s_q[r0] +
                 s1 * s_q[r1] +
                 s2 * s_q[r2] +
                 s3 * s_q[r3];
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

int main() {
    int B = 16;
    size_t state_bytes = (size_t)B * 24 * 32 * 128 * 128 * sizeof(__nv_fp8_e4m3); // 192 MB
    size_t qkv_bytes = B * 8192 * sizeof(__nv_bfloat16);
    size_t gate_bytes = B * 4096 * sizeof(__nv_bfloat16);
    size_t out_bytes = B * 4096 * sizeof(__nv_bfloat16);

    __nv_bfloat16 *d_qkv, *d_gate, *d_out;
    float *d_ssm_a, *d_dt_bias, *d_norm_w;
    __nv_fp8_e4m3 *d_state;

    CHECK_CUDA(cudaMalloc(&d_qkv, qkv_bytes));
    CHECK_CUDA(cudaMalloc(&d_gate, gate_bytes));
    CHECK_CUDA(cudaMalloc(&d_out, out_bytes));
    CHECK_CUDA(cudaMalloc(&d_ssm_a, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dt_bias, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_norm_w, 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_state, state_bytes));

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    dim3 grid(32, B);
    dim3 block(128);
    int iters = 50;

    // Test Baseline across 24 cold layers
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        for (int l = 0; l < 24; ++l) {
            ssm_baseline_kernel<<<grid, block>>>(d_qkv, d_gate, d_ssm_a, d_dt_bias, d_norm_w,
                d_state + l * (B * 32 * 128 * 128), d_out, B);
        }
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms_base = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_base, start, stop));
    ms_base /= iters;

    // Test Register-Cached across 24 cold layers
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        for (int l = 0; l < 24; ++l) {
            ssm_reg_cached_kernel<<<grid, block>>>(d_qkv, d_gate, d_ssm_a, d_dt_bias, d_norm_w,
                d_state + l * (B * 32 * 128 * 128), d_out, B);
        }
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms_opt = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_opt, start, stop));
    ms_opt /= iters;

    printf("====================================================================\n");
    printf("SSM 24-LAYER SCAN COLD-STATE STREAMING TEST (192 MB State Arena)\n");
    printf("====================================================================\n");
    printf("  Baseline (Double GMEM Read): %6.3f ms (%5.1f us / layer)\n", ms_base, ms_base * 1000.0f / 24.0f);
    printf("  Reg-Cached (Single GMEM Read): %6.3f ms (%5.1f us / layer)\n", ms_opt, ms_opt * 1000.0f / 24.0f);
    printf("  Speedup:                     %6.2fx (Time Saved: %6.3f ms!)\n", ms_base / ms_opt, ms_base - ms_opt);
    printf("====================================================================\n");

    return 0;
}
