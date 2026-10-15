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

int main() {
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    int M = 64;
    __nv_bfloat16 *d_A, *d_Out;
    uint4 *d_W;
    float *d_accum;

    CHECK_CUDA(cudaMalloc(&d_A, M * 12288 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Out, M * 24576 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_W, (12288 / 64) * (24576 / 128) * 256 * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_accum, M * 24576 * sizeof(float)));

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    auto test_gemm = [&](const char* name, int K, int N, int grid, int splitk) {
        for (int i = 0; i < 5; ++i) {
            w4a16_gemm_mtp_quad_hmma_kernel<4><<<grid, 256, 0, stream>>>(
                d_A, d_W, nullptr, nullptr, d_accum, d_Out, nullptr, M, K, N, splitk);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        int iters = 20;
        CHECK_CUDA(cudaEventRecord(start, stream));
        for (int i = 0; i < iters; ++i) {
            w4a16_gemm_mtp_quad_hmma_kernel<4><<<grid, 256, 0, stream>>>(
                d_A, d_W, nullptr, nullptr, d_accum, d_Out, nullptr, M, K, N, splitk);
        }
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        printf("  %s (K=%5d, N=%5d, grid=%3d, splitk=%d): %6.3f ms (x32 layers = %6.2f ms)\n",
               name, K, N, grid, splitk, ms / iters, (ms / iters) * 32.0f);
    };

    printf("Profiling M=64 GEMM Kernels:\n");
    test_gemm("QKV GEMM    ", 4096, 12288, 192, 1);
    test_gemm("Out GEMM    ", 4096,  4096,  64, 1);
    test_gemm("Gate+Up GEMM", 4096, 24576, 384, 1);
    test_gemm("Down GEMM   ", 12288, 4096, 128, 2);

    auto test_b32 = [&](const char* name, int K, int N, int grid, int splitk) {
        for (int i = 0; i < 5; ++i) {
            w4a16_gemm_b32_engine_kernel<<<grid, 256, 0, stream>>>(
                d_A, d_W, nullptr, nullptr, d_accum, d_Out, nullptr, 32, K, N, splitk);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        int iters = 20;
        CHECK_CUDA(cudaEventRecord(start, stream));
        for (int i = 0; i < iters; ++i) {
            w4a16_gemm_b32_engine_kernel<<<grid, 256, 0, stream>>>(
                d_A, d_W, nullptr, nullptr, d_accum, d_Out, nullptr, 32, K, N, splitk);
        }
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        printf("  %s (K=%5d, N=%5d, grid=%3d, splitk=%d): %6.3f ms (x32 layers = %6.2f ms)\n",
               name, K, N, grid, splitk, ms / iters, (ms / iters) * 32.0f);
    };

    printf("\nProfiling B=32 (M=32, N_TILE=128) GEMM Kernels:\n");
    test_b32("QKV GEMM    ", 4096, 12288,  96, 1);
    test_b32("Out GEMM    ", 4096,  4096,  32, 1);
    test_b32("Gate+Up GEMM", 4096, 24576, 192, 1);
    test_b32("Down GEMM   ", 12288, 4096,  64, 2);

    return 0;
}
