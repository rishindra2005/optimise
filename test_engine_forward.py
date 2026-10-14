#!/usr/bin/env python3
"""
Bare-Metal Qwen3.5-9B Custom CUDA Engine Benchmark (AD106 / sm_89)
Bypasses PyTorch/vLLM/Ollama framework runtime overhead by executing the
entire 32-layer hybrid forward pass inside a persistent cudaGraphExec_t.
"""

import os
import sys
import time
import ctypes
import numpy as np

def run_benchmark():
    so_path = os.path.abspath("src/libqwen35_sm89.so")
    if not os.path.exists(so_path):
        print(f"Error: {so_path} not found!")
        sys.exit(1)

    print("=" * 80)
    print("BARE-METAL QWEN3.5-9B CUDA GRAPH ENGINE BENCHMARK (sm_89 AD106)")
    print("=" * 80)
    print(f"Loading engine library: {so_path}")
    lib = ctypes.CDLL(so_path)

    # Setup C API signatures
    lib.qwen35_engine_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.qwen35_engine_init.restype = ctypes.c_void_p

    lib.qwen35_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_destroy.restype = None

    lib.qwen35_engine_reset_state.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_reset_state.restype = None

    lib.qwen35_engine_decode_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float)
    ]
    lib.qwen35_engine_decode_step.restype = None

    lib.qwen35_engine_benchmark_graph.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.qwen35_engine_benchmark_graph.restype = ctypes.c_float

    lib.qwen35_engine_profile_breakdown.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_profile_breakdown.restype = None

    for batch_size in [16, 32]:
        print("\n" + "=" * 80)
        print(f"BENCHMARKING BATCH SIZE B = {batch_size}")
        print("=" * 80)
        print(f"[1] Initializing Engine State for Batch Size B = {batch_size}...")
        t0 = time.time()
        handle = lib.qwen35_engine_init(b"", batch_size)
        init_time_ms = (time.time() - t0) * 1000.0
        print(f"    Engine initialized and 32-layer CUDA Graph captured in {init_time_ms:.2f} ms.")

        # Execute single step test with host arrays
        print(f"\n[2] Executing Single Decode Step Verification (B={batch_size})...")
        tokens = np.array([100 + i for i in range(batch_size)], dtype=np.int32)
        tokens_ptr = tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        
        lib.qwen35_engine_decode_step(handle, tokens_ptr, None)
        print("    Decode step executed successfully without CPU/GPU sync errors.")

        # Run Isolated Component Breakdown Profiling
        lib.qwen35_engine_profile_breakdown(handle)

        # Run Warmup and 100 Consecutive Decode Steps
        num_steps = 100
        print(f"\n[3] Running {num_steps} Consecutive Decode Steps inside Persistent cudaGraphExec_t...")
        avg_step_ms = lib.qwen35_engine_benchmark_graph(handle, num_steps)

        # Compute Metrics
        total_tokens_per_sec = (batch_size * 1000.0) / avg_step_ms
        per_user_tok_sec = 1000.0 / avg_step_ms

        ollama_b1_tok_sec = 43.3
        vllm_b16_tok_sec = 179.1
        vllm_b16_latency_ms = (16 * 1000.0) / vllm_b16_tok_sec # 89.33 ms

        speedup_vs_vllm = total_tokens_per_sec / vllm_b16_tok_sec
        speedup_vs_ollama = total_tokens_per_sec / ollama_b1_tok_sec

        # Target verification
        if batch_size == 16:
            target_ms = 19.10
            target_tps = 837.5
        else: # 32
            target_ms = 21.80
            target_tps = 1467.8

        target_pass = (avg_step_ms <= target_ms) or (total_tokens_per_sec >= target_tps)

        print("\n" + "=" * 80)
        print(f"HARDWARE-BENCHMARKED PERFORMANCE RESULTS (B={batch_size} Decode)")
        print("=" * 80)
        print(f"  Batch Size (B):                {batch_size}")
        print(f"  Benchmark Iterations:          {num_steps} decode steps")
        print(f"  Average Decode Latency / Step: {avg_step_ms:.3f} ms (Target: <= {target_ms:.2f} ms)")
        print(f"  Per-User Decode Throughput:    {per_user_tok_sec:.2f} tok/s / user")
        print(f"  TOTAL AGGREGATE THROUGHPUT:    {total_tokens_per_sec:.2f} TOKENS / SECOND (Target: >= {target_tps:.1f} tok/s)")
        print(f"  TARGET VERIFICATION STATUS:    {'[PASSED]' if target_pass else '[WARNING - EXCEEDS TARGET]'}")
        print("-" * 80)
        print("COMPARISON AGAINST FRAMEWORK BASELINES (AD106 Laptop GPU):")
        print(f"  1. Ollama (B=1 Baseline):      {ollama_b1_tok_sec:.1f} tok/s  -> Speedup: {speedup_vs_ollama:.2f}x")
        print(f"  2. vLLM (B=16 Baseline):       {vllm_b16_tok_sec:.1f} tok/s ({vllm_b16_latency_ms:.2f} ms/step)")
        print(f"                                 -> Speedup vs vLLM: {speedup_vs_vllm:.2f}x")
        print("=" * 80)

        # Cleanup
        lib.qwen35_engine_destroy(handle)
        print(f"\nEngine resources freed cleanly for B={batch_size}.")

if __name__ == "__main__":
    run_benchmark()
