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
    printf("DETAILED MTP SPECULATIVE VERIFY BREAKDOWN PROFILING (B=16, M=64)\n");
    printf("====================================================================\n");

    int B = 16;
    int M = 64;
    void* handle = qwen35_engine_init("", B);
    Qwen35EngineState* state = (Qwen35EngineState*)handle;

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    int iters = 20;
    auto time_fn = [&](auto fn) -> float {
        for (int i = 0; i < 5; ++i) fn();
        CHECK_CUDA(cudaStreamSynchronize(state->stream));
        CHECK_CUDA(cudaEventRecord(start, state->stream));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_CUDA(cudaEventRecord(stop, state->stream));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        return ms / iters;
    };

    // 1. Draft kernel
    float t_draft = time_fn([&]() {
        w4a16_bare_metal_mtp_draft_kernel<<<B, 256, 0, state->stream>>>(
            state->d_hidden_states, state->d_mtp_eh_proj_w, state->d_mtp_attn_qkv_w,
            state->d_mtp_attn_out_w, state->d_mtp_mlp_gate_up_w, state->d_mtp_mlp_down_w,
            state->d_mtp_rmsnorm_w, state->d_mtp_embed_tokens,
            (const uint4*)state->d_mtp_eh_proj_w, state->d_mtp_scales, state->d_mtp_mins,
            state->d_token_ids, state->d_token_history, state->d_mtp_draft_tokens,
            B, 8192, 0, 8192, nullptr, state->d_external_draft_override);
    });

    // 2. QKV GEMMs (32 calls)
    float t_qkv = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_mtp_quad_hmma_kernel<4><<<192, 256, 0, state->stream>>>(
                state->d_mtp_norm_buf, state->d_dummy_weights, state->d_scales, state->d_mins,
                nullptr, state->d_mtp_qkv_gate_buf, nullptr, M, 4096, 12288, 1);
        }
    });

    // 3. Conv1D + SSM (24 calls)
    float t_ssm = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            if ((l + 1) % 4 != 0) {
                int ssm_l = l - (l / 4);
                __nv_bfloat16* l_conv_state = state->d_conv_state + (size_t)ssm_l * (B * 3 * 8192);
                mtp_causal_conv1d_silu_kernel<<<dim3(64, B), 128, 0, state->stream>>>(
                    state->d_mtp_qkv_gate_buf, l_conv_state, nullptr, nullptr,
                    state->d_mtp_qkv_gate_buf, B, 8192);
                fused_gated_deltanet_mtp_verify_kernel<<<dim3(32, B), 128, 0, state->stream>>>(
                    state->d_mtp_qkv_gate_buf, state->d_mtp_qkv_gate_buf + 4096,
                    state->d_ssm_a, state->d_ssm_bias, state->d_ssm_norm_w,
                    state->d_state_arena_fp8 + (size_t)ssm_l * (B * 32 * 128 * 128),
                    nullptr, state->d_mtp_norm_buf, B);
            }
        }
    });

    // 4. GQA (8 calls)
    float t_gqa = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            if ((l + 1) % 4 == 0) {
                int seq_len = 512;
                dispatch_fast_gqa_mtp_verify(
                    state->stream, state->d_mtp_qkv_gate_buf,
                    state->d_mtp_qkv_gate_buf + (size_t)M * 4096,
                    state->d_mtp_qkv_gate_buf + (size_t)M * 5120,
                    state->d_mtp_qkv_gate_buf + (size_t)M * 6144,
                    state->d_q_norm_w, state->d_paged_k_pool_fp8, state->d_paged_v_pool_fp8,
                    state->d_k_scales, state->d_v_scales, state->d_page_table,
                    state->d_mtp_norm_buf, B, seq_len, 64,
                    state->d_split_max, state->d_split_sum, state->d_split_accum);
            }
        }
    });

    // 5. Out GEMM (32 calls)
    float t_out = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_mtp_quad_hmma_kernel<4><<<64, 256, 0, state->stream>>>(
                state->d_mtp_norm_buf, state->d_dummy_weights, state->d_scales, state->d_mins,
                nullptr, state->d_mtp_qkv_gate_buf, nullptr, M, 4096, 4096, 1);
        }
    });

    // 6. Gate+Up GEMM (32 calls)
    float t_gateup = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_mtp_quad_hmma_kernel<4><<<384, 256, 0, state->stream>>>(
                state->d_mtp_norm_buf, state->d_dummy_weights, state->d_scales, state->d_mins,
                state->d_mtp_gemm_accum, nullptr, nullptr, M, 4096, 24576, 1);
        }
    });

    // 7. SwiGLU (32 calls)
    float t_swiglu = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            fast_swiglu_inplace_vectorized_kernel<<<(M * 12288 / 8 + 255) / 256, 256, 0, state->stream>>>(
                state->d_mtp_gemm_accum, state->d_mtp_mlp_intermediate, M, 12288);
        }
    });

    // 8. Down GEMM (32 calls)
    float t_down = time_fn([&]() {
        for (int l = 0; l < 32; ++l) {
            w4a16_gemm_mtp_quad_hmma_kernel<4><<<128, 256, 0, state->stream>>>(
                state->d_mtp_mlp_intermediate, state->d_dummy_weights, state->d_scales, state->d_mins,
                state->d_mtp_gemm_accum, nullptr, nullptr, M, 12288, 4096, 2);
        }
    });

    // 9. LM Head (1 call)
    float t_lm_head = time_fn([&]() {
        w4a16_lm_head_quad_tile_argmax_kernel<64><<<388, 256, 0, state->stream>>>(
            state->d_mtp_norm_buf, state->d_lm_head_weights, state->d_scales, state->d_mins,
            state->d_mtp_block_cands, 64, 4096, state->config.vocab_size, 388);
        final_argmax_reduction_b32_kernel<<<M, 256, 0, state->stream>>>(
            state->d_mtp_block_cands, state->d_mtp_verify_tokens_out, 388);
    });

    // 10. Epilogue (1 call)
    float t_epilogue = time_fn([&]() {
        mtp_verify_and_commit_state_kernel<<<dim3(32, 24, B), 128, 0, state->stream>>>(
            state->d_mtp_verify_batch, state->d_mtp_verify_tokens_out,
            state->d_mtp_accepted_tokens, state->d_mtp_num_accepted,
            state->d_state_arena_fp8, nullptr, B,
            state->d_mtp_qkv_gate_buf, state->d_ssm_a, state->d_ssm_bias, 0,
            state->d_conv_state, state->d_hidden_states, state->d_mtp_hidden_states,
            state->d_total_accepted_counter, state->mtp_lookahead_k);
    });

    float sum = t_draft + t_qkv + t_ssm + t_gqa + t_out + t_gateup + t_swiglu + t_down + t_lm_head + t_epilogue;

    printf("Component Timing Breakdown (B=16, M=64):\n");
    printf("  1. Draft Gen:       %6.3f ms (%4.1f%%)\n", t_draft, t_draft/sum*100.0f);
    printf("  2. QKV GEMMs:       %6.3f ms (%4.1f%%)\n", t_qkv, t_qkv/sum*100.0f);
    printf("  3. Conv1D + SSM:    %6.3f ms (%4.1f%%)\n", t_ssm, t_ssm/sum*100.0f);
    printf("  4. GQA:             %6.3f ms (%4.1f%%)\n", t_gqa, t_gqa/sum*100.0f);
    printf("  5. Out GEMMs:       %6.3f ms (%4.1f%%)\n", t_out, t_out/sum*100.0f);
    printf("  6. Gate+Up GEMMs:   %6.3f ms (%4.1f%%)\n", t_gateup, t_gateup/sum*100.0f);
    printf("  7. SwiGLU:          %6.3f ms (%4.1f%%)\n", t_swiglu, t_swiglu/sum*100.0f);
    printf("  8. Down GEMMs:      %6.3f ms (%4.1f%%)\n", t_down, t_down/sum*100.0f);
    printf("  9. LM Head:         %6.3f ms (%4.1f%%)\n", t_lm_head, t_lm_head/sum*100.0f);
    printf(" 10. Epilogue:        %6.3f ms (%4.1f%%)\n", t_epilogue, t_epilogue/sum*100.0f);
    printf("  Sum of components:  %6.3f ms\n", sum);

    float eff_toks = 0.0f;
    float wall_ms = 0.0f;
    float graph_ms = qwen35_engine_benchmark_mtp_verify_dual(handle, 50, &eff_toks, &wall_ms);
    printf("  Captured Graph:     %6.3f ms (wall: %6.3f ms, accepted: %.2f)\n", graph_ms, wall_ms, eff_toks);

    qwen35_engine_destroy(handle);
    return 0;
}
