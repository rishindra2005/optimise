#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>

#include "src/qwen35_fused_elementwise.cuh"
#include "src/qwen35_b32_dual_hmma.cuh"

#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// Kernel w4a16_lm_head_quad_tile_argmax_kernel is provided by src/qwen35_b32_dual_hmma.cuh

int main() {
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    int M = 64;
    int K = 4096;
    int N = 248320;

    __nv_bfloat16 *d_A;
    uint4 *d_W;
    ArgmaxCandidate *d_cands;
    int32_t *d_tokens_out;

    CHECK_CUDA(cudaMalloc(&d_A, M * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_W, (K / 64) * 1940 * 256 * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_cands, M * 388 * sizeof(ArgmaxCandidate)));
    CHECK_CUDA(cudaMalloc(&d_tokens_out, M * sizeof(int32_t)));

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Warmup
    for (int i = 0; i < 5; ++i) {
        w4a16_lm_head_quad_tile_argmax_kernel<64><<<388, 256, 0, stream>>>(
            d_A, d_W, nullptr, nullptr, d_cands, M, K, N, 388);
        final_argmax_reduction_b32_kernel<<<64, 256, 0, stream>>>(
            d_cands, d_tokens_out, 388);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    int iters = 20;
    CHECK_CUDA(cudaEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) {
        w4a16_lm_head_quad_tile_argmax_kernel<64><<<388, 256, 0, stream>>>(
            d_A, d_W, nullptr, nullptr, d_cands, M, K, N, 388);
        final_argmax_reduction_b32_kernel<<<64, 256, 0, stream>>>(
            d_cands, d_tokens_out, 388);
    }
    CHECK_CUDA(cudaEventRecord(stop, stream));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    ms /= iters;

    printf("Single-pass LM Head Argmax (M=64, N=248320): %.3f ms\n", ms);

    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_W));
    CHECK_CUDA(cudaFree(d_cands));
    CHECK_CUDA(cudaFree(d_tokens_out));
    CHECK_CUDA(cudaStreamDestroy(stream));
    return 0;
}
