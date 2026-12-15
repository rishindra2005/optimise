# Qwen3.5-9B CUDA inference engine for sm_89 (RTX 40xx)

A from-scratch CUDA engine for **Qwen3.5-9B** (hybrid Gated DeltaNet + gated attention) on one
consumer Ada GPU. It runs the **exact Q4_K_M GGUF weights** and reproduces the reference model's
output distribution to KL 6e-5. On an 8 GB RTX 4070 Laptop it reaches **1,100 tok/s at 32
concurrent sequences** and **91 tok/s for a single user**, using speculative decoding with the
model's own MTP head.

- **Converted weights + prebuilt library on Hugging Face:** [risheendra/Qwen3.5-9B-sm89-engine](https://huggingface.co/risheendra/Qwen3.5-9B-sm89-engine)
- **Architecture, techniques, divergence and every chart:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Engine:** [`src/v2/qwen35_v2.cu`](src/v2/qwen35_v2.cu) (C API in [`src/v2/qwen35_v2.h`](src/v2/qwen35_v2.h))
- **Python wrapper, converters, evals:** [`tools/v2/`](tools/v2)
- **OpenAI-compatible server:** [`server/v2_server.py`](server/v2_server.py)

## Results at a glance

RTX 4070 Laptop (8 GB, ~255 GB/s), greedy decoding, short context:

```mermaid
xychart-beta
    title "Decode throughput: MTP speculative (bars) vs plain (line), tok/s"
    x-axis ["B=1", "B=2", "B=4", "B=8", "B=16", "B=32"]
    y-axis "tok/s" 0 --> 1200
    bar [91, 179, 276, 458, 907, 1100]
    line [41, 80, 155, 293, 529, 844]
```

| Batch | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| plain decode, tok/s | 41 | 80 | 155 | 293 | 529 | 844 |
| **MTP speculative, tok/s** | **91** | **179** | **276** | **458** | **907** | **1100** |
| KV context in the shared pool, MTP on | 60k | – | 54k (B=4) | 47k | 34k | 10k |
| KV context in the shared pool, MTP off | 88k | – | 83k (B=4) | 77k | 64k | 38k |

Accuracy: the engine matches the GGUF reference far more closely than the GGUF matches the
original bf16 model.

| | KL mean | top-1 agreement | PPL (WikiText-2, 2k tokens) |
|---|---|---|---|
| engine (int8 KV) vs GGUF fp32 reference | **0.00007** | **99.90%** | 6.174 |
| engine (bf16 KV) vs GGUF fp32 reference | 0.00006 | 99.95% | 6.175 |
| GGUF Q4_K_M itself vs original bf16 model | 0.042 | 93.6% | 6.174 vs 6.086 |

| | GSM8K | MMLU (600) | eval wall time |
|---|---|---|---|
| this engine | 83.6% (250 q) / 83% (Ollama's 100) | 70.8% | 180 s for 850 q (~524 tok/s) |
| Ollama `qwen3.5:9b`, same GGUF | 77% (100 q) | 70.8% | 1,368 s for 700 q (~29 tok/s) |

## Techniques

| Technique | What it does | Effect |
|---|---|---|
| Exact GGUF repack | Q4_K / Q5_K / Q6_K blocks repacked bit-exactly into warp-friendly tiles; mixed formats per row segment | same weights as llama.cpp, no re-quantization error |
| Autotuned W4 tensor-core GEMM | fp16 `mma.sync`, split-K + M-split chosen per shape at start-up, deterministic slice sum fused into the consumer | weight-bandwidth-bound decode |
| Fused LM-head argmax | greedy decoding never writes 248k logits | −1 full logits pass per step |
| One CUDA graph per step | ids, positions, page tables and sampling params live on device; one graph per batch bucket | zero launch overhead |
| Register-resident delta rule | 128×128 fp16 state tile held in registers, read and written once per token | bandwidth-bound recurrent update |
| Paged KV cache | 16-token pages from one shared pool, allocated on demand | few long or many short conversations |
| **int8 KV, scale per 32 dims** | fp16 scale per group, rounded up; applied per lane before the reduction | 2× context, KL 6e-5 vs bf16 KV |
| **Flash-attention prefill** | tensor-core tiles over paged int8/bf16 KV, online softmax, key splits | 32k prompt: 731 → 1,278 tok/s |
| **Split-KV decode** | long rows split over up to 16 blocks; the split depends only on the row length | 24k context: 26 → 36 tok/s, same tokens |
| MTP speculative decoding | the model's MTP head drafts k tokens; one batched verify pass; acceptance on device | 2.2× at B=1, 1.3× at B=32 |
| Dynamic k | timed graphs per (batch, k) + acceptance EMA pick the best expected tokens/ms each round | best k for every load |
| **Lazy state commit** | accepted rows replayed into the DeltaNet state inside the next pass (no snapshots, no extra pass) | −9.5 ms per round at B=32 |
| **4-bit MTP head** | draft layer + 32k-row draft LM head at 4 bits, group 32 | 313 → 218 MB, same acceptance |
| **On-demand round graphs** | LRU cache of 8 speculative graphs, measured into the KV-pool sizing | B=32 + MTP fits with 10k context |
| Exact KV-pool sizing | graphs built, measured and rebuilt; pool = free VRAM − 64 MB | every free MB becomes context |
| Seeded sampling | Gumbel-max keyed on (seed, position) | reproducible sampling; speculation ≈ plain |

Bold rows were added in the latest round. Details, diagrams and the divergence analysis for each
one are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requirements:
- an sm_89 GPU (RTX 40xx, L4);
- CUDA 12/13 `nvcc`;
- Python 3.12 with `numpy`, `torch`, `transformers`, `gguf`, `fastapi` and `uvicorn`;
- `Qwen3.5-9B-Q4_K_M.gguf`;
- for the MTP head, the HF `Qwen/Qwen3.5-9B` safetensors.

```bash
# 1. weights -> data/v2/  (paths are set at the top of each script)
python tools/v2/convert_gguf.py          # exact GGUF repack (weights.bin, embed_bf16.bin)
#    or download them: hf download risheendra/Qwen3.5-9B-sm89-engine --include "data/v2/*" --local-dir .
python tools/v2/convert_mtp.py           # MTP draft head, 4-bit (mtp.bin); MTP_BITS=6 for 6-bit

# 2. build
nvcc -O3 -std=c++17 -arch=sm_89 -shared -Xcompiler -fPIC src/v2/qwen35_v2.cu -o build/v2/libq35v2.so

# 3. run
python server/v2_server.py               # OpenAI-compatible, port 8010
python tools/v2/bench_batch.py 1 8 32    # plain decode step timing per batch size
python tools/v2/eval_kl.py dump engine && python tools/v2/eval_kl.py compare gguf engine
python tools/v2/bench_tasks.py engine    # GSM8K + MMLU
```

```python
import sys; sys.path.insert(0, "tools/v2")
from engine import Engine
E = Engine(B=8, ctx=8192)                # B slots; KV pool sized to free VRAM
nxt = E.prefill(0, prompt_ids)           # slot 0
out = E.spec_step(tokens, positions)     # one speculative round: list of new tokens per slot
```

### Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `Q35_KV` | `int8` | KV cache format: `int8`, `fp8`, `bf16` (exact) |
| `Q35_MTP` | `1` | load the MTP head (speculative decoding) |
| `Q35_SPEC_GRAPHS` | `8` | speculative round graphs kept resident |
| `Q35_KV_RESERVE_MB` | `64` | VRAM left free after sizing the KV pool |
| `Q35_B`, `Q35_CTX`, `Q35_SPEC`, `PORT` | 16, 4096, 1, 8010 | server: slots, per-request context, speculation, port |
| `Q35_NO_FA` | unset | use the scalar prefill attention (for A/B checks) |
| `Q35_VERBOSE` | unset | print autotune, graph memory, KV pool and calibration timings |

### Server profiles (8 GB laptop)

| Profile | Settings | Behaviour |
|---|---|---|
| default | `Q35_B=16` | ~85 tok/s for one user, ~770 tok/s at 16 users, 34k KV tokens |
| short replies, many users | `Q35_B=32` | 943 tok/s at 32 users, 10k KV tokens |
| long conversations | `Q35_B=32 Q35_MTP=0` | 38k KV tokens |
| single user, long context | `Q35_B=1` | ~90 tok/s, 60k context (88k with `Q35_MTP=0`) |

## Repository layout

```text
src/v2/            v2 engine (CUDA, C API)
tools/v2/          engine.py (ctypes wrapper), convert_gguf.py, convert_mtp.py, ref.py (PyTorch reference),
                   mtp_ref.py, eval_kl.py, bench_batch.py, bench_tasks.py, generate.py, fetch_eval_data.py
server/            v2_server.py (OpenAI-compatible, continuous batching)
data/eval/         GSM8K / MMLU results (per-question outputs) for the engine and Ollama
docs/              ARCHITECTURE.md
src/, benchmarks/, tools/ (top level), CAMPAIGN_*.md   legacy v1 engine and micro-benchmarks
```

## Legacy v1 engine

The earlier engine is kept for reference:
- engine: `src/qwen35_sm89_engine.cu` and its `.cuh` kernels;
- micro-benchmarks: `benchmarks/`;
- tools: the top-level `tools/` scripts;
- build: the `Makefile`;
- campaign notes: `CAMPAIGN_*.md`.

Its throughput figures (for example 3,914 tok/s MTP at B=32) were measured on synthetic or
repacked weights. It does not produce correct text on the real checkpoint, which is why v2 was
written. Use v2 for anything that needs real output.
