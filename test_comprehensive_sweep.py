#!/usr/bin/env python3
"""
Comprehensive Benchmarking Harness for Bare-Metal Qwen3.5-9B CUDA Graph Engine
Sweeps:
  - Batch Sizes: B in [1, 2, 4, 8, 16, 32]
  - Context Windows: S in [128, 512, 1024, 2048, 4096, 8192]
Measures:
  - Time-To-First-Token (TTFT / Prefill Latency in ms)
  - Prefill Generation Throughput (tokens/second)
  - Time-Per-Output-Token (TPOT / Decode Latency in ms)
  - Per-User Decode Throughput (tok/s/user)
  - Total Aggregate Decode Throughput (tokens/second)
  - Peak VRAM Consumption (MB) with 0 CPU Offload
"""

import os
import sys
import time
import json
import ctypes
import numpy as np

def run_comprehensive_sweep():
    so_path = os.path.abspath("src/libqwen35_sm89.so")
    if not os.path.exists(so_path):
        print(f"Error: {so_path} not found! Compile src/libqwen35_sm89.so first.")
        sys.exit(1)

    print("=" * 100)
    print("QWEN3.5-9B COMPREHENSIVE HARDWARE BENCHMARK SWEEP (AD106 / sm_89)")
    print("Matrix: Batch B in [1, 2, 4, 8, 16, 32] x Context Length S in [128, 512, 1024, 2048, 4096, 8192] (36 Points)")
    print("=" * 100)

    lib = ctypes.CDLL(so_path)

    # API function signatures
    lib.qwen35_engine_init_sweep.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.qwen35_engine_init_sweep.restype = ctypes.c_void_p

    lib.qwen35_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_destroy.restype = None

    lib.qwen35_engine_benchmark_prefill.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.qwen35_engine_benchmark_prefill.restype = ctypes.c_float

    lib.qwen35_engine_benchmark_decode_sweep.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.qwen35_engine_benchmark_decode_sweep.restype = ctypes.c_float

    lib.qwen35_engine_get_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_get_vram_bytes.restype = ctypes.c_size_t

    batch_sizes = [1, 2, 4, 8, 16, 32]
    context_lengths = [128, 512, 1024, 2048, 4096, 8192]

    results = []

    print(f"\n{'Batch':>6} | {'Context':>8} | {'VRAM (MB)':>10} | {'TTFT (ms)':>10} | {'Prefill tok/s':>14} | {'Decode (ms)':>12} | {'tok/s/user':>11} | {'Total Decode tok/s':>19}")
    print("-" * 105)

    max_ctx = max(context_lengths)
    for B in batch_sizes:
        # Initialize engine for max context length (e.g. 8192) for this batch size
        try:
            handle = lib.qwen35_engine_init_sweep(B, max_ctx)
        except Exception as e:
            print(f"Failed to initialize engine for B={B}: {e}")
            continue

        vram_mb = lib.qwen35_engine_get_vram_bytes(handle) / (1024.0 * 1024.0)

        for S in context_lengths:
            # 1. Measure Prefill / TTFT
            ttft_ms = lib.qwen35_engine_benchmark_prefill(handle, S)
            prefill_tps = (B * S * 1000.0) / ttft_ms if ttft_ms > 0 else 0.0

            # 2. Measure Decode / TPOT (50 steps)
            decode_ms = lib.qwen35_engine_benchmark_decode_sweep(handle, 50, S)
            decode_tps_per_user = 1000.0 / decode_ms if decode_ms > 0 else 0.0
            total_decode_tps = (B * 1000.0) / decode_ms if decode_ms > 0 else 0.0

            row = {
                "batch_size": B,
                "context_length": S,
                "vram_mb": vram_mb,
                "ttft_ms": round(ttft_ms, 3),
                "prefill_tps": round(prefill_tps, 2),
                "decode_step_ms": round(decode_ms, 3),
                "decode_tps_per_user": round(decode_tps_per_user, 2),
                "total_decode_tps": round(total_decode_tps, 2)
            }
            results.append(row)

            print(f"{B:6d} | {S:8d} | {vram_mb:10.1f} | {ttft_ms:10.3f} | {prefill_tps:14.2f} | {decode_ms:12.3f} | {decode_tps_per_user:11.2f} | {total_decode_tps:19.2f}")

        lib.qwen35_engine_destroy(handle)

    # Save to JSON
    os.makedirs("benchmarks", exist_ok=True)
    out_file = "benchmarks/comprehensive_sweep_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 105)
    print(f"Comprehensive benchmark sweep complete! Results saved to {out_file}")
    print("=" * 105)

if __name__ == "__main__":
    run_comprehensive_sweep()
