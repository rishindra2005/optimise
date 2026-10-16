#pragma once
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#ifdef __cplusplus
extern "C" {
#endif

// Engine initialization configuration
struct Qwen35Config {
    int batch_size;       // 16
    int max_seq_len;      // 4096
    int num_layers;       // 32
    int num_ssm_layers;   // 24
    int num_attn_layers;  // 8
    int hidden_dim;       // 4096
    int ffn_dim;          // 12288
    int vocab_size;       // 248320
};

// Public Engine API
void* qwen35_engine_init(const char* weight_path, int batch_size);
void qwen35_engine_destroy(void* handle);
void qwen35_engine_reset_state(void* handle);

// Decode step: takes batch_size tokens, outputs logits [batch_size, vocab_size]
void qwen35_engine_decode_step(
    void* handle,
    const int32_t* h_token_ids,
    float* h_logits);

// Decode step with winning token IDs output (Campaign 11)
void qwen35_engine_decode_step_with_tokens(
    void* handle,
    const int32_t* h_token_ids,
    float* h_logits,
    int32_t* h_token_ids_out);

// Set hidden states directly from input embeddings
void qwen35_engine_set_hidden_states(
    void* handle,
    const __nv_bfloat16* h_hidden_states);

void qwen35_engine_debug_mtp_buffers(void* handle);
void qwen35_engine_trace_layer0(void* handle);

// Benchmarking step: runs captured cudaGraphExec_t directly on GPU
float qwen35_engine_benchmark_graph(void* handle, int num_steps);
float qwen35_engine_benchmark_graph_dual(void* handle, int num_steps, float* out_wall_ms);

// Detailed component breakdown profiler
void qwen35_engine_profile_breakdown(void* handle);
void qwen35_engine_profile_mtp_breakdown(void* handle);

// Comprehensive sweep benchmarking API
void* qwen35_engine_init_sweep(int batch_size, int max_seq_len);
float qwen35_engine_benchmark_prefill(void* handle, int seq_len);
float qwen35_engine_benchmark_decode_sweep(void* handle, int num_steps, int current_seq_len);
size_t qwen35_engine_get_vram_bytes(void* handle);

// Campaign 9: Speculative MTP K=3 Verification API
int qwen35_forward_mtp_verify_step(
    void* handle,
    const int32_t* h_token_ids,
    int32_t* h_accepted_tokens,
    int* h_num_accepted);

// Campaign 11: Speculative MTP K=3 Verification API with external draft tokens
int qwen35_forward_mtp_verify_step_with_draft(
    void* handle,
    const int32_t* h_token_ids,
    int32_t* h_accepted_tokens,
    int* h_num_accepted,
    const int32_t* h_draft_tokens);

float qwen35_engine_benchmark_mtp_verify(
    void* handle,
    int num_steps,
    float* out_effective_tokens_per_step);
float qwen35_engine_benchmark_mtp_verify_dual(
    void* handle,
    int num_steps,
    float* out_effective_tokens_per_step,
    float* out_wall_ms);

// Campaign 12: Adaptive Lookahead Depth K(B) and Hardware Acceptance Counter
void qwen35_engine_set_mtp_lookahead_k(void* handle, int k);
int qwen35_engine_get_mtp_lookahead_k(void* handle);
int32_t* qwen35_engine_get_total_accepted_counter(void* handle);

// Dynamic Hardware Regime Detection (Memory Bandwidth Bound vs Compute Bound)
static inline int get_dynamic_schedule_lookahead_k(int B, int seq_len) {
    if (B >= 32) {
        // Deeply compute-bound: standard autoregressive decode delivers max throughput (1,352.71 tok/s)
        return 0; // Disable MTP -> pure autoregressive
    }
    if (B == 16) {
        if (seq_len >= 4096) {
            // Compute-bound at long context due to GQA attention over 64 candidates
            return 0; // Disable MTP -> autoregressive delivers 746 tok/s (S=4096) and 609 tok/s (S=8192)
        }
        return 3; // Bandwidth-bound / balanced for S <= 2048 -> delivers up to 1,370 - 1,610 tok/s
    }
    if (B <= 2) {
        // Heavily bandwidth bound -> K=4 maximizes tokens per weight load (up to 282.1 tok/s at B=1, 546.2 tok/s at B=2)
        return 4;
    }
    // B in {4, 8}: Bandwidth bound -> K=3 delivers max throughput (up to 862 tok/s at B=4, 1,130 tok/s at B=8)
    return 3;
}

static inline bool is_bandwidth_bound_regime(int B, int seq_len) {
    return get_dynamic_schedule_lookahead_k(B, seq_len) > 0;
}

static inline int get_default_adaptive_lookahead_k(int B) {
    return get_dynamic_schedule_lookahead_k(B, 512);
}

// Campaign 12: Full Bare-Metal MTP Draft + Verification Step
int qwen35_forward_bare_metal_mtp_step(
    void* handle,
    const int32_t* h_token_ids,
    int32_t* h_draft_tokens_out,
    int32_t* h_accepted_tokens,
    int* h_num_accepted);

// Unified production-level dynamic scheduling step (disables MTP when compute-bound, enables MTP when bandwidth-bound)
int qwen35_engine_step_production_dynamic(
    void* handle,
    const int32_t* h_token_ids,
    int32_t* h_accepted_tokens,
    int* h_num_accepted,
    int current_seq_len);

// Campaign 13: Ground-Truth Realistic Workload & Context-Aware Benchmarking
#define WORKLOAD_DEFAULT 0
#define WORKLOAD_REAL_CODE_RAG 1
#define WORKLOAD_REAL_NOVEL_TEXT 2

void qwen35_engine_set_benchmark_workload(void* handle, int workload_id);

float qwen35_engine_benchmark_mtp_verify_at_context_dual(
    void* handle,
    int seq_len,
    int num_steps,
    float* out_effective_tokens_per_step,
    float* out_wall_ms);

// Dynamic schedule benchmarking API
float qwen35_engine_benchmark_dynamic_schedule_dual(
    void* handle,
    int seq_len,
    int num_steps,
    float* out_effective_tokens_per_step,
    float* out_wall_ms,
    int* out_k_used,
    int* out_is_speculative);

#ifdef __cplusplus
}
#endif

