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

// Benchmarking step: runs captured cudaGraphExec_t directly on GPU
float qwen35_engine_benchmark_graph(void* handle, int num_steps);

// Detailed component breakdown profiler
void qwen35_engine_profile_breakdown(void* handle);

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

#ifdef __cplusplus
}
#endif
