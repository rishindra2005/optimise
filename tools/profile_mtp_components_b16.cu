#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>

#include "src/qwen35_fused_elementwise.cuh"
#include "src/qwen35_b32_dual_hmma.cuh"
#include "src/qwen35_mtp_speculative.cuh"
#include "src/qwen35_mtp_layer.cuh"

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

    int B = 16;
    int M = 4 * B; // 64
    int K = 4096;
    int vocab_size = 248320;

    __nv_bfloat16 *d_hidden, *d_norm, *d_qkv, *d_mlp_inter, *d_out;
    float *d_gemm_accum;
    uint4 *d_W;
    ArgmaxCandidate *d_cands;
    int32_t *d_tokens;
    __nv_fp8_e4m3 *d_state_arena;

    CHECK_CUDA(cudaMalloc(&d_hidden, M * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_norm, M * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qkv, M * 12288 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_mlp_inter, M * 12288 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out, M * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gemm_accum, M * 24576 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_W, (12288 / 64) * (248320 / 128) * 256 * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_cands, M * 388 * sizeof(ArgmaxCandidate)));
    CHECK_CUDA(cudaMalloc(&d_tokens, M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_state_arena, (size_t)B * 24 * 32 * 128 * 128 * sizeof(__nv_fp8_e4m3)));
    float *d_ssm_a, *d_ssm_bias, *d_ssm_norm;
    CHECK_CUDA(cudaMalloc(&d_ssm_a, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ssm_bias, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ssm_norm, 128 * sizeof(float)));
    __nv_bfloat16 *d_conv_state;
    float *d_conv_w, *d_conv_b;
    CHECK_CUDA(cudaMalloc(&d_conv_state, (size_t)B * 3 * 8192 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_conv_w, 8192 * 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_conv_b, 8192 * sizeof(float)));
    int *d_page_table;
    CHECK_CUDA(cudaMalloc(&d_page_table, B * 128 * sizeof(int)));
    float *d_split_max, *d_split_sum, *d_split_accum;
    CHECK_CUDA(cudaMalloc(&d_split_max, (size_t)M * 16 * 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_split_sum, (size_t)M * 16 * 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_split_accum, (size_t)M * 16 * 16 * 256 * sizeof(float)));

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    auto bench = [&](const char* name, int iters, auto fn) {
        for (int i = 0; i < 5; ++i) fn();
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaEventRecord(start, stream));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        printf("  %-35s: %6.3f ms\n", name, ms / iters);
        return ms / iters;
    };

    printf("====================================================================\n");
    printf("ISOLATED MTP COMPONENT BREAKDOWN (B=16, M=64)\n");
    printf("====================================================================\n");

    float t_draft = bench("1. Chained Draft Kernel (B=16)", 20, [&]() {
        w4a16_bare_metal_mtp_draft_kernel<<<B, 256, 0, stream>>>(
            d_hidden, d_W, d_W, d_W, d_W, d_W, d_norm, d_norm, d_W, nullptr, nullptr,
            d_tokens, nullptr, d_tokens, B, 4096, 0, 8192, nullptr, nullptr);
    });

    float t_qkv = bench("2. 32x QKV GEMM (M=64, N=12288)", 20, [&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_mtp_quad_hmma_kernel<4, true><<<192, 256, 0, stream>>>(
                d_norm, d_W, nullptr, nullptr, nullptr, d_qkv, nullptr, M, 4096, 12288, 1);
        }
    });

    float t_conv = bench("2b. 24x Causal Conv1D + SiLU", 20, [&]() {
        for (int l = 0; l < 24; ++l) {
            mtp_causal_conv1d_silu_kernel<<<dim3(64, B), 128, 0, stream>>>(
                d_qkv, d_conv_state, d_conv_w, d_conv_b, d_qkv, B, 8192);
        }
    });

    float t_ssm = bench("3. 24x Fused MTP SSM Recurrence", 20, [&]() {
        for (int l = 0; l < 24; ++l) {
            fused_gated_deltanet_mtp_verify_kernel<<<dim3(32, B), 128, 0, stream>>>(
                d_qkv, d_qkv + 4096, d_ssm_a, d_ssm_bias, d_ssm_norm,
                d_state_arena + (size_t)l * (B * 32 * 128 * 128), nullptr, d_norm, B);
        }
    });

    float t_gqa = bench("3b. 8x Fast GQA MTP Verify", 20, [&]() {
        for (int l = 0; l < 8; ++l) {
            dispatch_fast_gqa_mtp_verify(
                stream, d_qkv, d_qkv + (size_t)M * 4096, d_qkv + (size_t)M * 5120, d_qkv + (size_t)M * 6144,
                nullptr, (const __nv_fp8_e4m3*)d_state_arena, (const __nv_fp8_e4m3*)d_state_arena,
                d_ssm_a, d_ssm_bias, d_page_table, d_norm, B, 512, 64,
                d_split_max, d_split_sum, d_split_accum);
        }
    });

    float t_out = bench("4. 32x Out GEMM (M=64, N=4096)", 20, [&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_mtp_quad_hmma_kernel<4, true><<<64, 256, 0, stream>>>(
                d_norm, d_W, nullptr, nullptr, nullptr, d_qkv, nullptr, M, 4096, 4096, 1);
        }
    });

    float t_gateup = bench("5. 32x Gate+Up GEMM (M=64, N=24576)", 20, [&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_mtp_quad_hmma_kernel<4, true><<<384, 256, 0, stream>>>(
                d_norm, d_W, nullptr, nullptr, d_gemm_accum, nullptr, nullptr, M, 4096, 24576, 1);
        }
    });

    float t_swiglu = bench("6. 32x SwiGLU (M=64, 12288)", 20, [&]() {
        for (int l = 0; l < 32; ++l) {
            fast_swiglu_inplace_vectorized_kernel<<<(M * 12288 / 8 + 255) / 256, 256, 0, stream>>>(
                d_gemm_accum, d_mlp_inter, M, 12288);
        }
    });

    float t_down = bench("7. 32x Down GEMM (M=64, SplitK=2)", 20, [&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_mtp_quad_hmma_kernel<4, true><<<128, 256, 0, stream>>>(
                d_mlp_inter, d_W, nullptr, nullptr, d_gemm_accum, nullptr, nullptr, M, 12288, 4096, 2);
        }
    });

    float t_lm_head = bench("8. 1x LM Head Argmax (M=64, N=248320)", 20, [&]() {
        w4a16_lm_head_quad_tile_argmax_kernel<64, true><<<388, 256, 0, stream>>>(
            d_norm, d_W, nullptr, nullptr, d_cands, 64, 4096, vocab_size, 388);
        final_argmax_reduction_b32_kernel<<<64, 256, 0, stream>>>(
            d_cands, d_tokens, 388);
    });

    float t_commit = bench("9. 1x MTP Verify & State Commit", 20, [&]() {
        mtp_verify_and_commit_state_kernel<<<dim3(32, 24, B), 128, 0, stream>>>(
            d_tokens, d_tokens, d_tokens, (int*)d_tokens,
            d_state_arena, nullptr, B,
            d_qkv, d_ssm_a, d_ssm_bias, 0,
            nullptr, d_hidden, d_hidden,
            nullptr, 3);
    });

    float total = t_draft + t_qkv + t_conv + t_ssm + t_gqa + t_out + t_gateup + t_swiglu + t_down + t_lm_head + t_commit;
    printf("--------------------------------------------------------------------\n");
    printf("  SUM OF ISOLATED COMPONENTS         : %6.3f ms\n", total);
    printf("====================================================================\n");

    return 0;
}
