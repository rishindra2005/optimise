#include "src/qwen35_sm89_engine.h"
#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

int main() {
    printf("====================================================================\n");
    printf("DETAILED COMPONENT-BY-COMPONENT ENGINE PROFILING (sm_89 AD106 B=16)\n");
    printf("====================================================================\n");

    int B = 16;
    void* handle = qwen35_engine_init("", B);
    Qwen35EngineState* state = (Qwen35EngineState*)handle;

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    int iters = 50;
    auto time_fn = [&](auto fn) -> float {
        // Warmup
        for (int i = 0; i < 5; ++i) fn();
        CHECK_CUDA(cudaStreamSynchronize(state->stream));

        CHECK_CUDA(cudaEventRecord(start, state->stream));
        for (int i = 0; i < iters; ++i) {
            fn();
        }
        CHECK_CUDA(cudaEventRecord(stop, state->stream));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        return ms / iters;
    };

    int num_lm_blocks = (state->config.vocab_size + 127) / 128;

    // 1. RMSNorm (65 calls in full pass: 32 pre-attn + 32 pre-ffn + 1 final)
    float t_rmsnorm = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            fast_rmsnorm_vectorized_kernel<<<B, 128, 0, state->stream>>>(
                state->d_hidden_states, state->d_rms_w, state->d_norm_buf, B, 4096);
            fast_rmsnorm_vectorized_kernel<<<B, 128, 0, state->stream>>>(
                state->d_hidden_states, state->d_rms_w, state->d_norm_buf, B, 4096);
        }
        fast_rmsnorm_vectorized_kernel<<<B, 128, 0, state->stream>>>(
            state->d_hidden_states, state->d_rms_w, state->d_norm_buf, B, 4096);
    });

    // 2. QKV GEMMs (32 calls)
    float t_qkv = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_engine_kernel<<<192, 128, 0, state->stream>>>(
                state->d_norm_buf, state->d_dummy_weights, state->d_scales, state->d_mins,
                state->d_gemm_accum, B, 4096, 12288, 1);
        }
    });

    // 3. Fused FP8 SSM Scan (24 calls)
    float t_ssm = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            if ((l + 1) % 4 != 0) {
                int ssm_l = l - (l / 4);
                fused_gated_deltanet_fp8_engine_kernel<<<dim3(32, B), 128, 0, state->stream>>>(
                    state->d_qkv_gate_buf, state->d_qkv_gate_buf + 4096, state->d_ssm_a, state->d_ssm_bias,
                    state->d_ssm_norm_w, state->d_state_arena_fp8 + ssm_l * (B * 32 * 128 * 128),
                    state->d_norm_buf, B);
            }
        }
    });

    // 4. Double-Buffered FP8 GQA (8 calls)
    float t_gqa = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            if ((l + 1) % 4 == 0) {
                fast_gqa_paged_gated_fp8_doublebuf_kernel<<<dim3(16, B), 32, 0, state->stream>>>(
                    state->d_qkv_gate_buf, state->d_qkv_gate_buf + 4096, state->d_q_norm_w,
                    state->d_paged_k_pool_fp8, state->d_paged_v_pool_fp8,
                    state->d_k_scales, state->d_v_scales, state->d_page_table,
                    state->d_norm_buf, B, 512, 16);
            }
        }
    });

    // 5. Out GEMMs (32 calls)
    float t_out = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_engine_kernel<<<64, 128, 0, state->stream>>>(
                state->d_norm_buf, state->d_dummy_weights, state->d_scales, state->d_mins,
                state->d_gemm_accum, B, 4096, 4096, 1);
        }
    });

    // 6. Gate+Up GEMMs (32 calls)
    float t_gateup = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_engine_kernel<<<384, 128, 0, state->stream>>>(
                state->d_norm_buf, state->d_dummy_weights, state->d_scales, state->d_mins,
                state->d_gemm_accum, B, 4096, 24576, 1);
        }
    });

    // 7. SwiGLU (32 calls)
    float t_swiglu = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            fast_swiglu_vectorized_kernel<<<384, 128, 0, state->stream>>>(
                state->d_gemm_accum, state->d_mlp_intermediate, B, 12288);
        }
    });

    // 8. Down GEMMs (32 calls)
    float t_down = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_engine_kernel<<<128, 128, 0, state->stream>>>(
                state->d_mlp_intermediate, state->d_dummy_weights, state->d_scales, state->d_mins,
                state->d_gemm_accum, B, 12288, 4096, 2);
        }
    });

    // 9. Residual Additions (64 calls)
    float t_residual = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            fast_fused_residual_add_kernel<<<(B * 4096 / 8 + 127) / 128, 128, 0, state->stream>>>(
                state->d_gemm_accum, state->d_hidden_states, B * 4096);
            fast_fused_residual_add_kernel<<<(B * 4096 / 8 + 127) / 128, 128, 0, state->stream>>>(
                state->d_gemm_accum, state->d_hidden_states, B * 4096);
        }
    });

    // 10. LM Head Tile Argmax + Reduction
    float t_lm_head = time_fn([&]() {
        w4a16_lm_head_tile_argmax_kernel<<<num_lm_blocks, 128, 0, state->stream>>>(
            state->d_norm_buf, state->d_lm_head_weights, state->d_scales, state->d_mins,
            state->d_block_cands, B, 4096, state->config.vocab_size, num_lm_blocks);
        final_argmax_reduction_kernel<<<B, 256, 0, state->stream>>>(
            state->d_block_cands, state->d_token_ids_out, num_lm_blocks);
    });

    float sum_components = t_rmsnorm + t_qkv + t_ssm + t_gqa + t_out + t_gateup + t_swiglu + t_down + t_residual + t_lm_head;

    // Full graph execution time
    float t_graph = qwen35_engine_benchmark_graph(handle, 100);

    printf("\nCOMPONENT BREAKDOWN TIMINGS:\n");
    printf("  1. 65x Fast Vectorized RMSNorm:               %6.3f ms (%4.1f%%)\n", t_rmsnorm, t_rmsnorm / sum_components * 100.0f);
    printf("  2. 32x QKV GEMMs (SplitK=1, 192 blk):          %6.3f ms (%4.1f%%)\n", t_qkv, t_qkv / sum_components * 100.0f);
    printf("  3. 24x Fused FP8 GatedDeltaNet SSM:           %6.3f ms (%4.1f%%)\n", t_ssm, t_ssm / sum_components * 100.0f);
    printf("  4.  8x Double-Buffered FP8 GQA:               %6.3f ms (%4.1f%%)\n", t_gqa, t_gqa / sum_components * 100.0f);
    printf("  5. 32x Output GEMMs (SplitK=1, 64 blk):        %6.3f ms (%4.1f%%)\n", t_out, t_out / sum_components * 100.0f);
    printf("  6. 32x Gate+Up GEMMs (SplitK=1, 384 blk):     %6.3f ms (%4.1f%%)\n", t_gateup, t_gateup / sum_components * 100.0f);
    printf("  7. 32x Fast Vectorized SwiGLU:                %6.3f ms (%4.1f%%)\n", t_swiglu, t_swiglu / sum_components * 100.0f);
    printf("  8. 32x Down GEMMs (SplitK=2, 128 blk):        %6.3f ms (%4.1f%%)\n", t_down, t_down / sum_components * 100.0f);
    printf("  9. 64x Fast Fused Residual Adds:              %6.3f ms (%4.1f%%)\n", t_residual, t_residual / sum_components * 100.0f);
    printf(" 10.  1x In-Register Tile Argmax LM Head:       %6.3f ms (%4.1f%%)\n", t_lm_head, t_lm_head / sum_components * 100.0f);
    printf("--------------------------------------------------------------------\n");
    printf("  Sum of Isolated Components:                   %6.3f ms\n", sum_components);
    printf("  Full End-to-End cudaGraphExec_t:              %6.3f ms\n", t_graph);
    printf("  Graph Aggregate Throughput:                   %6.2f TOK/S\n", (B * 1000.0f) / t_graph);
    printf("====================================================================\n");

    qwen35_engine_destroy(handle);
    return 0;
}
