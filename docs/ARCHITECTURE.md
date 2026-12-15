# v2 engine architecture

The v2 engine (`src/v2/qwen35_v2.cu`, about 3,000 lines of CUDA) runs **Qwen3.5-9B** on one consumer
Ada GPU (sm_89). It was developed and measured on an RTX 4070 Laptop with 8 GB and about 255 GB/s.

It runs the **exact Q4_K_M GGUF weights**, the same bits llama.cpp and Ollama use. Every
technique below was checked against a PyTorch reference for divergence before it was kept.

Diagrams and charts are Mermaid, which GitHub renders inline.

- [1. Model](#1-model)
- [2. Weights](#2-weights)
- [3. One decode step = one CUDA graph](#3-one-decode-step--one-cuda-graph)
- [4. Paged 8-bit KV cache](#4-paged-8-bit-kv-cache)
- [5. Attention: flash prefill and split-KV decode](#5-attention-flash-prefill-and-split-kv-decode)
- [6. MTP speculative decoding](#6-mtp-speculative-decoding)
- [7. Memory planning](#7-memory-planning)
- [8. Sampling](#8-sampling)
- [9. Server](#9-server)
- [10. Accuracy and divergence](#10-accuracy-and-divergence)
- [11. Performance](#11-performance)
- [12. Where the time goes, and what is left](#12-where-the-time-goes-and-what-is-left)

---

## 1. Model

Qwen3.5-9B is a hybrid model. 24 of its 32 layers are **Gated DeltaNet** layers (linear attention
with a recurrent state), and every 4th layer is full **gated attention**.

```mermaid
flowchart LR
    E[token embedding<br/>248,320 x 4096] --> L0
    subgraph S["32 layers = 8 x (3 DeltaNet + 1 attention)"]
      L0[DeltaNet] --> L1[DeltaNet] --> L2[DeltaNet] --> L3[Gated attention] --> L4[...]
    end
    L4 --> N[final RMSNorm] --> H[LM head<br/>4096 x 248,320] --> T[next token]
    N -.-> MTP[MTP draft head<br/>1 extra attention layer] -.-> D[draft tokens]
```

| Part | Shape |
|---|---|
| hidden / FFN | 4096 / 12288 (SwiGLU) |
| DeltaNet layer | in-proj 4096 → 12352 (qkv 8192, z 4096, β 32, α 32), causal conv1d k=4 over 8192 channels, 32 heads with a 128×128 fp16 state each |
| attention layer | 16 q heads, 4 kv heads, head dim 256, partial RoPE (64 dims), q/k RMSNorm, sigmoid output gate |
| recurrent state per sequence | 24 layers × 32 heads × 128×128 × 2 B = **24 MB** (plus conv state) |
| KV per token | 8 layers × 2 × 4 heads × 256 dims = 16,384 values: 32 KB in bf16, **17 KB in int8** (including scales) |

## 2. Weights

`tools/v2/convert_gguf.py` repacks the GGUF tensors losslessly into a GEMM-friendly layout.

- Q4_K, Q5_K and Q6_K blocks keep their exact quantized values and scales.
- One matrix can mix formats by row segment. For example, `ffn_down` uses Q6_K for some rows and
  Q4_K for others.
- In the packed layout, the 32 lanes of a warp read one 512-byte tile per 32 columns × 32 k.

```mermaid
flowchart LR
    G[Q4_K_M GGUF<br/>Q4_K / Q5_K / Q6_K blocks] -->|convert_gguf.py<br/>bit-exact repack| W[data/v2/weights.bin<br/>tiles: qw 512 B, scales 64 B, d/dmin 128 B]
    HF[HF bf16 mtp.* tensors] -->|convert_mtp.py<br/>4-bit, group 32| M[data/v2/mtp.bin  218 MB]
    G -->|32,768 most used rows of output.weight| M
```

**GEMM** (`k_gemm`):
- weight-streaming, fp16 `mma.sync m16n8k16` with fp32 or fp16 accumulation;
- each block of 8 warps owns 32 output columns per warp;
- the K dimension is split into slices, and a deterministic sum (`sum_slices`) is fused into the
  consumer kernel;
- for larger batches, the 16-row M tiles are split across blocks (M-split);
- the split-K and M-split for each (N, K, rows) shape are **autotuned** at start-up;
- the LM head GEMM has a fused **argmax** epilogue, so greedy decoding never writes the 248k logits.

## 3. One decode step = one CUDA graph

Token ids, positions, page tables and sampling parameters all live in device memory. So one graph
per batch bucket (1, 2, 4, 8, 16, 24, 32) is captured once and replayed for every step. There is
zero Python or launch overhead per token.

```mermaid
flowchart TD
    A[embed + RMSNorm] --> B{layer type}
    B -->|DeltaNet x24| C[in-proj GEMM] --> C2[conv1d + SiLU<br/>conv-state shift] --> C3[gated delta rule<br/>state S fp16 in registers] --> C4[gated RMSNorm]
    B -->|attention x8| D[q/k/v/gate GEMM] --> D2[q/k norm, RoPE,<br/>KV write int8] --> D3[paged attention<br/>+ sigmoid gate]
    C4 --> O[out GEMM]
    D3 --> O
    O --> R[residual add + RMSNorm] --> F[gate_up GEMM] --> F2[SwiGLU] --> F3[down GEMM] --> R2[residual add + RMSNorm]
    R2 -->|next layer| B
    R2 -->|after layer 32| LM[LM head GEMM<br/>fused argmax or sampler]
```

**Gated delta rule**: 128 threads per (head, sequence). Each thread holds a 16×8 tile of the
128×128 state in registers, so the state is read once and written once per step. That makes the
kernel bound by memory bandwidth.

## 4. Paged 8-bit KV cache

- **Pool:** all sequences share one page pool of 16-token pages. A page table per slot maps position
  → page.
- **Allocation:** pages are taken on demand and returned when a request finishes. That lets a
  server with B slots hold a few long conversations or many short ones.
- **Format:** int8 values plus one fp16 scale per 32 dims (`KV_G=32`). The scale is
  `absmax/127`, rounded up, so nothing clips.
- **Decode:** each lane applies its group scale before the cross-lane reduction, so dequantization
  costs nothing extra.

```mermaid
flowchart LR
    subgraph slot0[slot 0 page table]
      p0[page 7] --> p1[page 2] --> p2[page 11]
    end
    subgraph pool["shared page pool: per layer, per page: 16 tok x 4 kv heads x 256 dims"]
      K[K int8] --- KS[K scales fp16<br/>8 per token-head]
      V[V int8] --- VS[V scales fp16]
    end
    slot0 --> pool
```

| Format (`Q35_KV`) | Bytes per token | KL vs bf16 KV (2k tokens) | top-1 agreement vs bf16 |
|---|---|---|---|
| `bf16` (exact) | 32,768 | 0 | 100% |
| `int8`, scale per head | 16,512 | 0.00013 | 99.71% |
| **`int8`, scale per 32 dims (default)** | 17,408 | **0.00006** | **99.90%** |
| `fp8` e4m3, per 32 dims | 17,408 | 0.00067 | 99.61% |

```mermaid
xychart-beta
    title "KV-cache quantization error: KL vs bf16 KV (x 1e-5, lower is better)"
    x-axis ["fp8 per-head", "fp8 g32", "fp8 g64", "int8 per-head", "int8 g64", "int8 g32"]
    y-axis "KL mean x 1e-5" 0 --> 100
    bar [92, 67, 40, 13, 7, 6]
```

## 5. Attention: flash prefill and split-KV decode

**Prefill** runs the prompt in 64-token chunks. Attention for a chunk uses a tensor-core
flash-attention kernel (`k_fa_prefill`):
- one block per (q head, key split) with 4 warps × 16 query rows;
- K/V tiles of 64 keys are read from the paged int8/bf16 cache, dequantized to fp16 in shared
  memory (V transposed), and fed to `mma.sync`;
- softmax runs online;
- `k_fa_combine` merges the key splits and applies the output gate.

Against the previous scalar kernel the logits differ by KL 2e-6, and the top-1 token matches at
every position.

**Decode** rows longer than 1,024 keys are split across up to 16 blocks (flash decoding), then
merged by `k_attn_dcombine`. The split count depends only on the row's own length, so a sequence
gets bit-identical results whatever else is in the batch. Short rows take the original single-block
path unchanged.

```mermaid
xychart-beta
    title "B=1 prefill speed (tok/s) by prompt length: flash attention (bars) vs old kernel (line)"
    x-axis ["1k", "8k", "16k", "32k"]
    y-axis "tok/s" 0 --> 1700
    bar [1437, 1496, 1419, 1278]
    line [1534, 1238, 1011, 731]
```

```mermaid
xychart-beta
    title "B=1 decode at long context (tok/s): split-KV (bars) vs single block (line), same tokens"
    x-axis ["8k context", "24k context"]
    y-axis "tok/s" 0 --> 45
    bar [39.7, 35.6]
    line [34.4, 25.8]
```

## 6. MTP speculative decoding

Qwen3.5 ships a **multi-token-prediction** (MTP) head: one extra attention layer that predicts the
token after next from:

- the embedding of the next token (`embed(t+1)`), and
- the final hidden state at the current position (`H[t]`).

The engine uses it to draft k tokens, then verifies all of them in one batched pass of the full
model.

```mermaid
sequenceDiagram
    participant H as host
    participant G as round graph (one launch)
    H->>G: tokens, positions, k
    Note over G: MTP chain: draft d1..dk (draft LM head = 32k most common rows)
    Note over G: verify: full model on n x (k+1) rows<br/>[t, d1, ..., dk] per slot
    Note over G: compare drafts with the model's own choices<br/>acc = longest matching prefix
    Note over G: keep row inputs of accepted rows (pending commit)
    G->>H: accepted tokens (1..k+1 per slot)
    Note over H: next round's SSM kernels replay<br/>the pending rows into the state first
```

**Why it is exact.** The verify pass computes, for every row, the token the plain model would have
produced at that position. Greedy picks the argmax. Sampling uses an RNG keyed on
(seed, position). Accepted tokens are therefore the ones plain decoding would emit.

**Recurrent state without snapshots.** DeltaNet layers cannot simply truncate rejected tokens, as a
KV cache can. So the verify pass leaves the state untouched and only records each row's inputs:
k, v, decay and β per head, and the conv inputs.

- **Lazy commit.** After acceptance, the first `acc+1` rows are marked as *pending*. The next pass's
  conv and delta kernels replay them into the state, using the same arithmetic as the normal path,
  before processing their own rows.
- **Cost.** This saves a full read and write of the 768 MB state at B=32, which used to cost
  9.45 ms per round.
- **Flush.** A separate flush pass runs only when k changes between rounds.

**Dynamic k.** At start-up the engine times the plain step and the round graph for each draft count
(k = 1, 2, 3) and batch bucket. While running it tracks an exponential moving average (EMA) of the
acceptance per draft position. Each round picks the k with the best expected tokens per
millisecond. Small batches usually pick k=3; B=32 picks k=1.

Round graphs are captured **on demand** and kept in an LRU cache of 8 (`Q35_SPEC_GRAPHS`), instead
of all 2 × 7 × 3 up front.

| Draft head | Size | 1-step acceptance (GSM8K) |
|---|---|---|
| Q6 (previous) | 313 MB | 91.7% / 88.5% |
| **Q4, group 32 (now)** | **218 MB** | **91.7% / 90.1%** |

## 7. Memory planning

The engine is sized twice at start-up:
1. **First pass:** weights are loaded, and the graphs are built with a tiny KV pool to measure
   their memory.
2. **Second pass:** the KV pool is sized to free memory minus a 64 MB margin
   (`Q35_KV_RESERVE_MB`), and the graphs are rebuilt.

This accounts for memory the driver keeps cached after a graph is destroyed.

```mermaid
pie title VRAM at B=16 with MTP, GiB (engine total 6.2; the embedding table stays in host memory)
    "weights (Q4_K_M)" : 4.80
    "MTP head + draft LM head" : 0.20
    "recurrent + conv state (16 slots)" : 0.41
    "activations, row buffers, graphs" : 0.25
    "KV pool (34k tokens, int8)" : 0.54
```

**Context capacity** (tokens in the shared pool):

| B | MTP on | MTP off | before (bf16 KV): on / off |
|---|---|---|---|
| 1 | 60,032 | 88,544 | 36k / 54k |
| 4 | 53,856 | 83,360 | 32.5k / – |
| 8 | 46,688 | 76,864 | 28.7k / – |
| 16 | 33,840 | 63,968 | 17.9k / 36k |
| 32 | 10,064 | 37,952 | ~5k / 22k |

```mermaid
xychart-beta
    title "KV tokens available (int8 KV): MTP off (bars) / MTP on (line)"
    x-axis ["B=1", "B=4", "B=8", "B=16", "B=32"]
    y-axis "tokens" 0 --> 90000
    bar [88544, 83360, 76864, 63968, 37952]
    line [60032, 53856, 46688, 33840, 10064]
```

## 8. Sampling

The sampler supports temperature, top-k and top-p per slot. It works by exact Gumbel-max over the
candidates that matter: anything more than 26 nats below the maximum carries under 1.2e-6 of the
probability. The noise is keyed on (seed, position). Two runs with the same seed therefore give the
same text, and speculative decoding gives the same text as plain decoding.

## 9. Server

`server/v2_server.py` is an OpenAI-compatible server (`/v1/chat/completions`, `/v1/completions`,
streaming, `/metrics`). One scheduler thread owns the engine and does continuous batching.

```mermaid
flowchart LR
    C1[client] & C2[client] & C3[client] --> Q[request queue]
    Q -->|admit if prompt + max_tokens fits in free KV pages| P[prefill into free slot<br/>flash attention, 64-token chunks]
    P --> S[speculative round for all busy slots<br/>one graph launch, dynamic k]
    S -->|stream tokens| C1
    S -->|finished: free slot + pages| Q
    S --> S
```

## 10. Accuracy and divergence

**Teacher-forced**: 2,048 WikiText-2 tokens, next-token distributions.

| Source | vs | KL mean | KL p99 | top-1 agree | PPL |
|---|---|---|---|---|---|
| PyTorch fp32 on dequantized GGUF | original bf16 model | 0.0420 | 0.262 | 93.60% | 6.174 |
| engine, bf16 KV | original bf16 model | 0.0421 | 0.257 | 93.55% | 6.175 |
| engine, int8 KV (default) | original bf16 model | 0.0418 | 0.259 | 93.50% | 6.174 |
| engine, bf16 KV | GGUF reference | **0.00006** | 0.0004 | **99.95%** | |
| engine, int8 KV | GGUF reference | **0.00007** | 0.0004 | **99.90%** | |

The original bf16 model scores PPL 6.086. The gap of about 0.04 KL to it comes from the Q4_K_M
weights themselves. The engine adds about 1/600th of that on top.

```mermaid
xychart-beta
    title "KL divergence from the original bf16 model (x 1e-3)"
    x-axis ["GGUF ref (fp32)", "engine bf16 KV", "engine int8 KV"]
    y-axis "KL x 1e-3" 0 --> 50
    bar [42.03, 42.05, 41.84]
```

**End to end**: greedy, non-thinking chat, same prompts.

| Run | GSM8K | MMLU (600) |
|---|---|---|
| engine, bf16 KV | 83.6% (250 q) / 83% on Ollama's 100 | 70.8% |
| engine, bf16 KV, rerun (noise floor) | 82.8% | 70.8% |
| engine, int8 KV | 82.8% | 70.7% |
| Ollama `qwen3.5:9b` (same GGUF) | 77% (100 q) | 70.8% |

Two bf16 runs agree on the final GSM8K answer 98% of the time. bf16 and int8 agree 94% of the
time, and MMLU answers are 99.8% the same.

**Speculative vs plain**:
- Greedy output is token-identical at every batch size tested (1 to 32).
- With sampling, roughly 1 sequence in 8 diverges after about 100 tokens, at a near-tied sample.
- The reason: the per-shape GEMM autotune may pick different split-K for an n-row step than for an
  n×(k+1)-row verify, so logits differ in the last bits. This happened before the latest changes
  too.

## 11. Performance

RTX 4070 Laptop, greedy, short context, measured in one session. Laptop clocks vary by ±15% with
temperature.

| B | plain tok/s | MTP tok/s | MTP k chosen |
|---|---|---|---|
| 1 | 41 | 91 | 3 |
| 2 | 80 | 179 | 3 |
| 4 | 155 | 276 | 3 |
| 8 | 293 | 458 | 3 |
| 16 | 529 | 907 | 2 |
| 32 | 844 | **1100** | 1 |

```mermaid
xychart-beta
    title "Decode throughput: MTP speculative (bars) vs plain (line)"
    x-axis ["B=1", "B=2", "B=4", "B=8", "B=16", "B=32"]
    y-axis "tok/s" 0 --> 1200
    bar [91, 179, 276, 458, 907, 1100]
    line [41, 80, 155, 293, 529, 844]
```

**Server** (`Q35_B=32`, MTP, 256-token replies, streaming):

| Concurrent users | 1 | 8 | 16 | 32 |
|---|---|---|---|---|
| aggregate tok/s | 77 | 487 | 770 | 943 |
| median time to first token | 121 ms | 290 ms | 522 ms | 1056 ms |

**GSM8K + MMLU eval run** (850 questions): the engine took 180 s at about 524 tok/s. Ollama took
1,368 s for 700 questions at about 29 tok/s.

## 12. Where the time goes, and what is left

Eager profile of one B=32 step, which runs about 15% slower than the graph:

```mermaid
pie title B=32 plain step, 37.5 ms eager
    "gate_up GEMM" : 9.65
    "gated delta rule (state r/w)" : 7.65
    "down GEMM" : 5.47
    "LM head + argmax" : 4.27
    "DeltaNet in-proj GEMM" : 4.08
    "out GEMM" : 2.24
    "attention in-proj GEMM" : 1.89
    "attention" : 0.67
    "norms, conv, SwiGLU, embed" : 1.6
```

- **GEMMs are about 72%** of the step and run at about 60% of the weight-bandwidth limit. A faster
  W4 GEMM is the biggest remaining lever.
- **The gated delta rule** reads and writes the 24 MB fp16 state per sequence, and it already runs
  at memory bandwidth. A smaller state format would be the only way to speed it up, and that would
  change the numerics.
- **Fusing the small kernels** (norms, SwiGLU, conv) into GEMM epilogues is worth at most about 3%.
- **Sampling-identical speculation** would need GEMM split-K that does not depend on the row count.

Profile any configuration with `q35_profile(handle, n, k, sample)`.
