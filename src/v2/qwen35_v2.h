// Qwen3.5-9B v2 decode engine: C API (see qwen35_v2.cu)
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
// dir: converted weights (data/v2). B: batch slots. ctx: max positions per slot.
void* q35_create(const char* dir, int B, int ctx);
void q35_destroy(void* h);
// Clear recurrent (SSM + conv) state of one slot before starting a new sequence.
void q35_reset_slot(void* h, int slot);
// One decode step for all B slots: tok[b] at position pos[b] -> greedy next token out[b].
void q35_step(void* h, const int* tok, const int* pos, int* out);
// Prefill prompt tokens [start_pos, start_pos+n) of one slot (batched, 64-token chunks).
// Returns the greedy next token after the last prompt token, or -1 on bad arguments.
int q35_prefill(void* h, int slot, const int* tokens, int n, int start_pos);
// Same as q35_step, without the graph; hidden (optional) receives [32][B][4096] residuals after each layer.
void q35_step_debug(void* h, const int* tok, const int* pos, int* out, float* hidden);
// Average ms per graph replay (state is modified; reset slots afterwards).
float q35_bench(void* h, int iters);
size_t q35_vram(void* h);
int q35_batch(void* h);
#ifdef __cplusplus
}
#endif
