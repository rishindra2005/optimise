// Qwen3.5-9B v2 decode engine: C API (see qwen35_v2.cu)
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
// dir: converted weights (data/v2). B: batch slots. ctx: max positions per slot.
// kv_tokens: size of the shared paged KV pool in tokens (<= 0: as much as fits in free VRAM, capped at B*ctx).
void* q35_create(const char* dir, int B, int ctx, int kv_tokens);
void q35_destroy(void* h);
// Clear recurrent (SSM + conv) state of one slot before starting a new sequence.
void q35_reset_slot(void* h, int slot);
// One decode step for all B slots: tok[b] at position pos[b] -> next token out[b] (greedy or sampled).
// Returns 0, or -(slot+1) if that slot's position is >= ctx or the KV pool has no free page (nothing ran).
int q35_step(void* h, const int* tok, const int* pos, int* out);
// Same, but only slots [0, n) are computed (n rounded up to 1,2,4,8,16,24,32,..): cheaper when few slots are busy.
int q35_step_n(void* h, int n, const int* tok, const int* pos, int* out);
// Speculative decoding with the MTP draft head (needs data/v2/mtp.bin). Slots [0, n); k < 0 = automatic.
// out_tok has B * Q35_RMAX entries (slot b's tokens at b * Q35_RMAX), out_cnt has B entries.
#define Q35_RMAX 5
int q35_spec_step(void* h, int n, const int* tok, const int* pos, int k, int* out_tok, int* out_cnt);
int q35_spec_info(void* h, float* alpha, int* last_k);
// KV pool accounting (tokens). q35_reset_slot returns a slot's pages to the pool.
int q35_kv_free_tokens(void* h);
int q35_kv_total_tokens(void* h);
// Prefill prompt tokens [start_pos, start_pos+n) of one slot (batched, 64-token chunks).
// Returns the next token after the last prompt token, -1 on bad arguments, -2 if the KV pool is full.
int q35_prefill(void* h, int slot, const int* tokens, int n, int start_pos);
// Same, and copy the logits of all n prompt positions to logits_out[n][248320] (if non-null).
int q35_prefill_ex(void* h, int slot, const int* tokens, int n, int start_pos, float* logits_out);
// Per-slot sampling: temperature <= 0 -> greedy; top_k 0 = off; top_p >= 1 = off.
void q35_set_sampling(void* h, int slot, float temperature, int top_k, float top_p, unsigned long long seed);
// Same as q35_step, without the graph; hidden (optional) receives [32][B][4096] residuals after each layer.
void q35_step_debug(void* h, const int* tok, const int* pos, int* out, float* hidden);
// Average ms per graph replay (state is modified; reset slots afterwards).
float q35_bench(void* h, int iters);
size_t q35_vram(void* h);
int q35_batch(void* h);
#ifdef __cplusplus
}
#endif
