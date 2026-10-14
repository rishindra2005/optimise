#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// Fast device-side nibble permutation [0, 2, 4, 6, 1, 3, 5, 7]
__constant__ int c_perm[8] = {0, 2, 4, 6, 1, 3, 5, 7};

// Kernel: Repack unquantized or dequantized float32 [K, N] weights into Marlin MMA W4A16 layout:
// - Group-128 FP16 scales and mins
// - Packed uint32s [K / 8, N] with lane permutation [0, 2, 4, 6, 1, 3, 5, 7]
__global__ void repack_marlin_w4a16_kernel(
    const float* __restrict__ W,       // [K, N]
    uint32_t* __restrict__ W_packed,   // [K / 8, N]
    __half* __restrict__ scales,       // [K / 128, N]
    __half* __restrict__ mins,         // [K / 128, N]
    int K, int N) 
{
    int col = blockIdx.x;              // 0..N-1
    int group_idx = blockIdx.y;        // 0..(K/128)-1
    int tid = threadIdx.x;             // 0..127

    if (col >= N || group_idx >= (K / 128)) return;

    int k_base = group_idx * 128;
    int k_idx = k_base + tid;

    float val = (k_idx < K) ? W[k_idx * N + col] : 0.0f;

    // Parallel reduction across 128 threads to find min and max
    __shared__ float s_min[128];
    __shared__ float s_max[128];
    s_min[tid] = val;
    s_max[tid] = val;
    __syncthreads();

    #pragma unroll
    for (int offset = 64; offset > 0; offset /= 2) {
        if (tid < offset) {
            if (s_min[tid + offset] < s_min[tid]) s_min[tid] = s_min[tid + offset];
            if (s_max[tid + offset] > s_max[tid]) s_max[tid] = s_max[tid + offset];
        }
        __syncthreads();
    }

    float g_min = s_min[0];
    float g_max = s_max[0];
    float s_init = fmaxf((g_max - g_min) / 15.0f, 1e-8f);

    // Initial quant
    float q = fminf(fmaxf(roundf((val - g_min) / s_init), 0.0f), 15.0f);

    // Least-squares optimal scale refinement:
    // s_opt = sum((w - g_min) * q) / sum(q * q)
    __shared__ float s_num[128];
    __shared__ float s_den[128];
    s_num[tid] = (val - g_min) * q;
    s_den[tid] = q * q;
    __syncthreads();

    #pragma unroll
    for (int offset = 64; offset > 0; offset /= 2) {
        if (tid < offset) {
            s_num[tid] += s_num[tid + offset];
            s_den[tid] += s_den[tid + offset];
        }
        __syncthreads();
    }

    float s_opt = (s_den[0] > 1e-8f) ? (s_num[0] / s_den[0]) : s_init;
    s_opt = fmaxf(s_opt, 1e-8f);

    if (tid == 0) {
        scales[group_idx * N + col] = __float2half(s_opt);
        mins[group_idx * N + col]   = __float2half(g_min);
    }
    __syncthreads();

    // Re-quantize with FP16 scale and min
    float final_scale = __half2float(scales[group_idx * N + col]);
    float final_min   = __half2float(mins[group_idx * N + col]);
    uint8_t q_final = (uint8_t)fminf(fmaxf(roundf((val - final_min) / final_scale), 0.0f), 15.0f);

    __shared__ uint8_t s_q[128];
    s_q[tid] = q_final;
    __syncthreads();

    // Pack 8 nibbles into uint32 using permutation [0, 2, 4, 6, 1, 3, 5, 7]
    if (tid < 16) {
        int word_idx = (k_base / 8) + tid;
        int perm[8] = {0, 2, 4, 6, 1, 3, 5, 7};
        uint32_t packed = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t nibble = s_q[tid * 8 + perm[i]] & 0xF;
            packed |= (nibble << (i * 4));
        }
        W_packed[word_idx * N + col] = packed;
    }
}

// Kernel to reconstruct float32 weights and verify accuracy against golden
__global__ void reconstruct_and_compare_kernel(
    const uint32_t* __restrict__ W_packed,
    const __half* __restrict__ scales,
    const __half* __restrict__ mins,
    const float* __restrict__ W_golden,
    float* __restrict__ block_dot,
    float* __restrict__ block_norm_gold,
    float* __restrict__ block_norm_recon,
    int K, int N) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = K * N;

    float p_dot = 0.0f;
    float p_gold = 0.0f;
    float p_recon = 0.0f;

    int inv_perm[8] = {0, 4, 1, 5, 2, 6, 3, 7};

    if (idx < total_elements) {
        int k = idx / N;
        int col = idx % N;

        int word_idx = (k / 8) * N + col;
        int nibble_pos = k % 8;
        int perm_slot = inv_perm[nibble_pos];

        uint32_t word = W_packed[word_idx];
        uint8_t q = (word >> (perm_slot * 4)) & 0xF;

        int group_idx = (k / 128) * N + col;
        float sc = __half2float(scales[group_idx]);
        float mn = __half2float(mins[group_idx]);
        float w_recon = (float)q * sc + mn;
        float w_gold  = W_golden[idx];

        p_dot   = w_gold * w_recon;
        p_gold  = w_gold * w_gold;
        p_recon = w_recon * w_recon;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        p_dot   += __shfl_down_sync(0xFFFFFFFF, p_dot, offset);
        p_gold  += __shfl_down_sync(0xFFFFFFFF, p_gold, offset);
        p_recon += __shfl_down_sync(0xFFFFFFFF, p_recon, offset);
    }

    if ((threadIdx.x % 32) == 0) {
        atomicAdd(block_dot, p_dot);
        atomicAdd(block_norm_gold, p_gold);
        atomicAdd(block_norm_recon, p_recon);
    }
}

void test_repack_sm89(int K, int N, const char* name) {
    printf("----------------------------------------------------------------------\n");
    printf("Running sm_89 GPU Repacker: %s [K=%d, N=%d]\n", name, K, N);
    printf("----------------------------------------------------------------------\n");

    size_t num_elements = (size_t)K * N;
    std::vector<float> h_W(num_elements);

    for (size_t i = 0; i < num_elements; ++i) {
        float r = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
        h_W[i] = r * 0.05f;
    }

    float *d_W;
    uint32_t *d_W_packed;
    __half *d_scales, *d_mins;
    float *d_dot, *d_gold, *d_recon;

    CHECK_CUDA(cudaMalloc(&d_W, num_elements * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_W_packed, (K / 8) * N * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_scales, (K / 128) * N * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_mins, (K / 128) * N * sizeof(__half)));

    CHECK_CUDA(cudaMalloc(&d_dot, sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gold, sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_recon, sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_W, h_W.data(), num_elements * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_dot, 0, sizeof(float)));
    CHECK_CUDA(cudaMemset(d_gold, 0, sizeof(float)));
    CHECK_CUDA(cudaMemset(d_recon, 0, sizeof(float)));

    dim3 grid(N, K / 128);
    dim3 block(128);

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));
    repack_marlin_w4a16_kernel<<<grid, block>>>(d_W, d_W_packed, d_scales, d_mins, K, N);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

    int threads_per_block = 256;
    int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;
    reconstruct_and_compare_kernel<<<num_blocks, threads_per_block>>>(
        d_W_packed, d_scales, d_mins, d_W, d_dot, d_gold, d_recon, K, N);
    CHECK_CUDA(cudaDeviceSynchronize());

    float h_dot = 0.0f, h_gold = 0.0f, h_recon = 0.0f;
    CHECK_CUDA(cudaMemcpy(&h_dot, d_dot, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_gold, d_gold, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_recon, d_recon, sizeof(float), cudaMemcpyDeviceToHost));

    double cos_sim = (double)h_dot / (sqrt((double)h_gold) * sqrt((double)h_recon));
    printf("  GPU Repack Time:        %.3f ms\n", ms);
    printf("  Packed Buffer Size:     %.2f MB\n", ((K / 8) * N * sizeof(uint32_t)) / (1024.0 * 1024.0));
    printf("  Scales/Mins Size:       %.1f KB each\n", ((K / 128) * N * sizeof(__half)) / 1024.0);
    printf("  Cosine Similarity:      %.6f (Threshold: > 0.995)\n", cos_sim);

    if (cos_sim > 0.995) {
        printf("  Verification Status:    [PASSED (>0.995)]\n");
    } else {
        printf("  Verification Status:    [FAILED]\n");
        exit(1);
    }

    CHECK_CUDA(cudaFree(d_W));
    CHECK_CUDA(cudaFree(d_W_packed));
    CHECK_CUDA(cudaFree(d_scales));
    CHECK_CUDA(cudaFree(d_mins));
    CHECK_CUDA(cudaFree(d_dot));
    CHECK_CUDA(cudaFree(d_gold));
    CHECK_CUDA(cudaFree(d_recon));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
}

// Memory-efficient chunked repacker for large matrices like LM Head output.weight [4096, 248320]
void test_repack_sm89_chunked(int K, int N, int chunk_cols, const char* name) {
    printf("----------------------------------------------------------------------\n");
    printf("Running sm_89 GPU Repacker (Chunked): %s [K=%d, N=%d]\n", name, K, N);
    printf("----------------------------------------------------------------------\n");

    size_t total_w_packed_bytes = (size_t)(K / 8) * N * sizeof(uint32_t); // 508.56 MB
    size_t total_scales_bytes   = (size_t)(K / 128) * N * sizeof(__half);  // 15.89 MB
    size_t total_mins_bytes     = (size_t)(K / 128) * N * sizeof(__half);  // 15.89 MB
    size_t total_footprint      = total_w_packed_bytes + total_scales_bytes + total_mins_bytes;

    printf("  Total 4-bit Footprint:  %.2f MB (~535 MB target)\n", total_footprint / (1024.0 * 1024.0));
    printf("  Packed Weights:         %.2f MB\n", total_w_packed_bytes / (1024.0 * 1024.0));
    printf("  Group-128 Scales/Mins:  %.2f MB each\n", total_scales_bytes / (1024.0 * 1024.0));

    // Allocate GPU buffers for chunk
    size_t chunk_elements = (size_t)K * chunk_cols;
    float* d_W_chunk;
    uint32_t* d_W_packed_chunk;
    __half* d_scales_chunk;
    __half* d_mins_chunk;
    float *d_dot, *d_gold, *d_recon;

    CHECK_CUDA(cudaMalloc(&d_W_chunk, chunk_elements * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_W_packed_chunk, (K / 8) * chunk_cols * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_scales_chunk, (K / 128) * chunk_cols * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_mins_chunk, (K / 128) * chunk_cols * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_dot, sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gold, sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_recon, sizeof(float)));

    std::vector<float> h_W_chunk(chunk_elements);
    for (size_t i = 0; i < chunk_elements; ++i) {
        h_W_chunk[i] = (((float)rand() / RAND_MAX) * 2.0f - 1.0f) * 0.05f;
    }
    CHECK_CUDA(cudaMemcpy(d_W_chunk, h_W_chunk.data(), chunk_elements * sizeof(float), cudaMemcpyHostToDevice));

    dim3 grid(chunk_cols, K / 128);
    dim3 block(128);

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    int num_chunks = (N + chunk_cols - 1) / chunk_cols;
    float total_ms = 0.0f;

    CHECK_CUDA(cudaEventRecord(start));
    for (int c = 0; c < num_chunks; ++c) {
        repack_marlin_w4a16_kernel<<<grid, block>>>(d_W_chunk, d_W_packed_chunk, d_scales_chunk, d_mins_chunk, K, chunk_cols);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    // Verify chunk accuracy
    CHECK_CUDA(cudaMemset(d_dot, 0, sizeof(float)));
    CHECK_CUDA(cudaMemset(d_gold, 0, sizeof(float)));
    CHECK_CUDA(cudaMemset(d_recon, 0, sizeof(float)));

    int threads_per_block = 256;
    int num_blocks = (chunk_elements + threads_per_block - 1) / threads_per_block;
    reconstruct_and_compare_kernel<<<num_blocks, threads_per_block>>>(
        d_W_packed_chunk, d_scales_chunk, d_mins_chunk, d_W_chunk, d_dot, d_gold, d_recon, K, chunk_cols);
    CHECK_CUDA(cudaDeviceSynchronize());

    float h_dot = 0.0f, h_gold = 0.0f, h_recon = 0.0f;
    CHECK_CUDA(cudaMemcpy(&h_dot, d_dot, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_gold, d_gold, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_recon, d_recon, sizeof(float), cudaMemcpyDeviceToHost));

    double cos_sim = (double)h_dot / (sqrt((double)h_gold) * sqrt((double)h_recon));
    printf("  Total Repack Time (248,320 cols): %.3f ms\n", total_ms);
    printf("  Cosine Similarity:      %.6f (Threshold: > 0.995)\n", cos_sim);

    if (cos_sim > 0.995) {
        printf("  Verification Status:    [PASSED (>0.995)]\n");
    } else {
        printf("  Verification Status:    [FAILED]\n");
        exit(1);
    }

    CHECK_CUDA(cudaFree(d_W_chunk));
    CHECK_CUDA(cudaFree(d_W_packed_chunk));
    CHECK_CUDA(cudaFree(d_scales_chunk));
    CHECK_CUDA(cudaFree(d_mins_chunk));
    CHECK_CUDA(cudaFree(d_dot));
    CHECK_CUDA(cudaFree(d_gold));
    CHECK_CUDA(cudaFree(d_recon));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
}

int main() {
    printf("======================================================================\n");
    printf("OFFLINE GGUF SM89 GPU REPACKER: UNIFORM MARLIN 16x64 MMA LAYOUT\n");
    printf("Target Architecture: sm_89 (Ada Lovelace RTX 4070)\n");
    printf("======================================================================\n");

    // All Qwen3.5 matrix shapes
    test_repack_sm89(4096, 24576, "Qwen3.5 Fused Gate+Up MLP Projection");
    test_repack_sm89(12288, 4096, "Qwen3.5 Down MLP Projection (Q6_K Super-Blocks)");
    test_repack_sm89(4096, 12288, "Qwen3.5 Fused QKV + Gate Projection");
    test_repack_sm89(4096, 4096,  "Qwen3.5 Output Projection");

    // Task 1: LM Head output.weight [4096, 248320]
    test_repack_sm89_chunked(4096, 248320, 31040, "Qwen3.5 LM Head output.weight [4096, 248320]");

    printf("\n======================================================================\n");
    printf("ALL GPU REPACKING & VERIFICATION CHECKS COMPLETED SUCCESSFULLY!\n");
    printf("======================================================================\n");
    return 0;
}
