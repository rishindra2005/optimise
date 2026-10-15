# Bare-Metal Qwen3.5 CUDA Graph Inference Engine (sm_89 / AD106)

High-performance, bare-metal CUDA inference engine and micro-benchmarking suite specifically optimized for Ada Lovelace architecture (`sm_89`, RTX 4060 Ti / AD106). Bypasses framework runtime overheads (PyTorch, vLLM, Ollama) by executing hybrid forward passes inside persistent `cudaGraphExec_t` instances with custom FP8/BF16/W4A16 Tensor Core kernels.

---

## Key Features

- **Bare-Metal CUDA Graph Engine (`src/libqwen35_sm89.so`)**:
  - Full C/C++ engine runtime interfacing via ctypes/C ABI.
  - Zero Python-overhead forward pass inside a persistent CUDA Graph.
  - Layer-level pipelining and L2 cache persistence targeting AD106 (32MB L2 cache).
  - **Speculative MTP K=3 Engine**: Delivers up to **3,914.86 tokens/sec** at $B=32$ (21.86x vs vLLM) and **2,671.82 tokens/sec** at $B=16$ (14.92x vs vLLM).
  - **Standard Autoregressive Decode**: 1,254.72 tok/s at $B=32$ (25.50 ms latency) and 896.87 tok/s at $B=16$ (17.84 ms latency).
  - Single-user $B=1$ decode: 58.88 tok/s standard / 175.76 tok/s MTP (4.06x vs Ollama).
  - **Chunked Prefill**: 72,471 tok/s @ $B=32$, $S=8192$ using Tensor Core `mma.sync`.
  - Detailed telemetry and hardware audit reports: [`bare_metal_cuda_engine_benchmark_report.md`](file:///home/rishi/Desktop/tmp/optimise/benchmarks/bare_metal_cuda_engine_benchmark_report.md), [`speculative_decode_acceptance_report.md`](file:///home/rishi/Desktop/tmp/optimise/benchmarks/speculative_decode_acceptance_report.md), [`CAMPAIGN_9_SHARED_BOARD.md`](file:///home/rishi/Desktop/tmp/optimise/CAMPAIGN_9_SHARED_BOARD.md), [`CAMPAIGN_10_SHARED_BOARD.md`](file:///home/rishi/Desktop/tmp/optimise/CAMPAIGN_10_SHARED_BOARD.md), [`CAMPAIGN_11_SHARED_BOARD.md`](file:///home/rishi/Desktop/tmp/optimise/CAMPAIGN_11_SHARED_BOARD.md) & [`CAMPAIGN_12_SHARED_BOARD.md`](file:///home/rishi/Desktop/tmp/optimise/CAMPAIGN_12_SHARED_BOARD.md).
- **Custom sm_89 Tensor Core & Micro-benchmarks**:
  - `bench_fused_gated_deltanet`: Fused SSM / DeltaNet recurrent state update kernel.
  - `bench_fused_gqa_gate_paged`: Flash-decoding styled fused Grouped Query Attention with paged KV-cache and FP8 dequantization.
  - `bench_layer_pipelining_l2_persistence`: L2 cache set-aside and activation persistence benchmark.
  - `bench_w4a16_ptx_cold_cache`: Single-cycle `lop3.b32` (0xEC) register-resident 4-bit to BF16 unpacking under cold cache conditions.
  - `bench_w4a16_splitk_36sm`: Split-K GEMM implementation optimized for 36 Streaming Multiprocessors (SMs).
  - `bench_w4a16_128tile_gemm`: Double-buffered 128-column tile PTX W4A16 GEMM with padded shared memory to eliminate bank conflicts.
  - `bench_w4a16_lm_head_argmax`: Fused in-register W4A16 vocabulary projection and block-argmax reduction.
  - `bench_fused_epilogues_rmsnorm`: Vectorized uint4 (8 BF16 elements/thread) L2-resident RMSNorm.
  - `bench_ssm_reg_cache`: Register-cached SSM state recurrent step.
  - `bench_prefill_and_long_context`: Chunked prefill & long-context Flash-Decoding benchmark.
  - `bench_w4a16_dynamic_and_prefill`: Dynamic batch/seq-len W4A16 GEMM with stream-K tile decomposition.
- **Repacking & Optimization Tools (`tools/`)**:
  - `generate_mtp_w4a16_bin.py`: Synthesizes and binary-packs ~172 MB MTP weights file (`mtp_w4a16.bin`).
  - `bench_long_context_mtp.cu`: Long-context ($S=128..8192$) speculative MTP benchmark with dynamic Split-KV.
  - `profile_mtp_breakdown.cu` & `profile_mtp_components_b16.cu`: Isolated MTP component latency breakdown.
  - `test_bare_metal_mtp_step.py`: Standalone Python verification of bare-metal MTP step execution.
  - `test_gemm_mtp_64.cu` & `test_new_m64_gemm.cu`: Single-stream $M=64/128$ GEMM weight-reuse verification.
  - `verify_mtp_bit_exactness.cu`: 100% oracle greedy equivalence, causal Conv1D chaining, and state-commit verification.
  - `test_ngram_engine.cu`: Multi-order suffix N-gram predictor with sequential in-SMEM chaining.
  - `test_mtp_layer.cu`: Dedicated HF MTP draft block / Layer-31 weight-tied evaluation harness.
  - `extract_hf_mtp_weights.py`: Extracts and Marlin-quantizes MTP layers from local/remote checkpoints.
  - `profile_speculative_acceptance.cu`: Empirical 9,600-trial speculative acceptance profiler and confusion matrix.
  - `test_lm_head_64.cu`: Quad-M ($M=64$) in-SMEM weight-reuse LM Head tile test harness.
  - `test_mtp_speculative.cu`: Multi-token prediction speculative verification test harness.
  - `test_b32_dual_hmma.cu`: Dual HMMA $M=32$ micro-tile execution test harness.
  - `test_agent3_fused_elementwise.cu`: Multi-operator elementwise fusion benchmark.
  - `test_l2_aliasing.cu`: Persistent L2 memory window aliasing and cache set-aside verification.
  - `repack_gguf_to_marlin.py`: Weight repacking script for Marlin format.
  - `repack_gguf_sm89.cu`: Fast GGUF weight transformation for sm_89 memory layouts.
  - `sweep_shapes.cu`: Performance sweep over M/N/K GEMM tiles.
  - `test_mma.cu`: Direct PTX MMA instruction testing (`mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32`).
  - `test_cp_async.cu`: Asynchronous copy testing (`cp.async`) into shared memory.
  - `test_exact_argmax.cu` & `verify_argmax.py`: Bit-exact vocabulary argmax verification against PyTorch.
  - `test_kernel_fast.cu` & `test_lm_head.cu`: Fast micro-tests for kernel latency and LM head throughput.
  - `profile_engine_breakdown.cu`: Isolated component-by-component profiling breakdown.
- **3D Bottleneck & Speculative Profiling Suite**:
  - `run_production_dynamic_schedule_36point_matrix.py`: Production dynamic schedule matrix evaluating bandwidth-bound vs compute-bound hardware regimes across 36 points.
  - `run_36point_speculative_matrix.py` & `run_real_batch_benchmark.py`: Real-token stream matrix benchmarks.
  - `gpu_bottleneck_3d_viz.html`: Interactive 3D visualization of hardware bottlenecks across batch sizes and context lengths.
  - `run_comprehensive_gpu_sweep.py` & `full_3d_experiment.py`: Automated grid-search profiling scripts.

---

## Directory Structure

```text
.
├── benchmarks/              # Micro-benchmarks for sm_89 kernels
│   ├── bench_fused_gated_deltanet.cu
│   ├── bench_fused_gqa_gate_paged.cu
│   ├── bench_layer_pipelining_l2_persistence.cu
│   ├── bench_w4a16_ptx_cold_cache.cu
│   └── bench_w4a16_splitk_36sm.cu
├── src/                     # Core inference engine
│   ├── qwen35_sm89_engine.cu
│   ├── qwen35_sm89_engine.h
│   ├── qwen35_b32_dual_hmma.cuh
│   ├── qwen35_fused_elementwise.cuh
│   ├── qwen35_l2_aliasing.cuh
│   └── qwen35_sweep_kernels.cuh
├── tools/                   # Weight repacking and test utilities
│   ├── repack_gguf_sm89.cu
│   ├── repack_gguf_to_marlin.py
│   ├── sweep_shapes.cu
│   ├── test_kernel.cu
│   └── test_mma.cu
├── Makefile                 # Build system for engine, benchmarks, and tools
├── benchmark_batch.py       # Batched inference throughput test
├── full_3d_experiment.py    # 3D parameter sweep experiment
├── generate_3d_html.py      # Generates 3D profiling HTML
├── gpu_3d_sweep_results.json# Raw benchmark sweep data
├── gpu_bottleneck_3d_viz.html# Interactive 3D visualization
├── run_comprehensive_gpu_sweep.py
├── test_comprehensive_sweep.py # Grid search matrix over B in [1..32] x S in [128..4096]
├── test_engine_forward.py   # Python benchmark using libqwen35_sm89.so
└── test_vllm.py             # Baseline vLLM comparison
```

---

## Building from Source

Prerequisites:
- NVIDIA CUDA Toolkit 12.x or 13.x with `nvcc`
- NVIDIA GPU with Compute Capability 8.9 (e.g., RTX 4060 Ti, RTX 4070, RTX 4080, RTX 4090, L4)

Compile everything:
```bash
make all
```

Or compile individual targets:
```bash
make engine      # Compiles src/libqwen35_sm89.so
make benchmarks  # Compiles all micro-benchmarks in benchmarks/
make tools       # Compiles all utilities in tools/
```

---

## Pre-compiled Binaries (Releases)

Pre-built binaries compiled for `sm_89` are available as assets under the [GitHub Releases](../../releases) section of this repository:
- `libqwen35_sm89.so` (Dynamic shared library)
- `qwen35_sm89_binaries.tar.gz` (Complete bundle containing the engine library, all benchmarks, and tools)
- Individual benchmark and tool ELF executables
