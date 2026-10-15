#!/usr/bin/env python3
import os
import sys
import time
import json
import ctypes
import numpy as np

def run_real_benchmarks():
    so_path = os.path.abspath("src/libqwen35_sm89.so")
    lib = ctypes.CDLL(so_path)

    lib.qwen35_engine_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.qwen35_engine_init.restype = ctypes.c_void_p

    lib.qwen35_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_destroy.restype = None

    lib.qwen35_engine_benchmark_graph_dual.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float)
    ]
    lib.qwen35_engine_benchmark_graph_dual.restype = ctypes.c_float

    lib.qwen35_engine_benchmark_mtp_verify_dual.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float)
    ]
    lib.qwen35_engine_benchmark_mtp_verify_dual.restype = ctypes.c_float

    lib.qwen35_engine_get_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_get_vram_bytes.restype = ctypes.c_size_t

    batch_sizes = [1, 2, 4, 8, 16, 32]
    num_steps = 100

    print("=" * 132)
    print("REAL HARDWARE GPU RUN: QWEN3.5-9B PERSISTENT GRAPH (sm_89 AD106 - NVIDIA RTX 4070 Laptop GPU)")
    print("Clocks: 2100 MHz Core / 8001 MHz Memory | Dual Timers: CUDA Event (GPU) + Host Wall-Clock (100 Steps)")
    print("=" * 132)
    header = (f"{'Batch':>5} | {'VRAM (MB)':>9} | {'Base GPU':>8} | {'Base Wall':>9} | {'Base TPS':>9} | "
              f"{'MTP GPU':>8} | {'MTP Wall':>8} | {'Accepted/step':>14} | {'MTP TPS':>10} | {'Speedup':>8}")
    print(header)
    print("-" * 132)

    results = []
    for B in batch_sizes:
        handle = lib.qwen35_engine_init(b"", B)
        vram_mb = lib.qwen35_engine_get_vram_bytes(handle) / (1024.0 * 1024.0)

        # Baseline graph dual timing
        base_wall_c = ctypes.c_float(0.0)
        base_gpu_ms = lib.qwen35_engine_benchmark_graph_dual(handle, num_steps, ctypes.byref(base_wall_c))
        base_wall_ms = base_wall_c.value
        base_tps = (B * 1000.0) / base_gpu_ms

        # MTP graph dual timing with live GPU acceptance counter
        eff_tokens_c = ctypes.c_float(0.0)
        mtp_wall_c = ctypes.c_float(0.0)
        mtp_gpu_ms = lib.qwen35_engine_benchmark_mtp_verify_dual(
            handle, num_steps, ctypes.byref(eff_tokens_c), ctypes.byref(mtp_wall_c)
        )
        mtp_wall_ms = mtp_wall_c.value
        eff_toks = eff_tokens_c.value
        mtp_tps = (eff_toks * 1000.0) / mtp_gpu_ms
        speedup = mtp_tps / base_tps if base_tps > 0 else 1.0

        row = {
            "batch_size": B,
            "vram_mb": round(vram_mb, 1),
            "base_gpu_ms": round(base_gpu_ms, 3),
            "base_wall_ms": round(base_wall_ms, 3),
            "base_tps": round(base_tps, 2),
            "mtp_gpu_ms": round(mtp_gpu_ms, 3),
            "mtp_wall_ms": round(mtp_wall_ms, 3),
            "eff_tokens_per_step": round(eff_toks, 2),
            "tokens_per_seq": round(eff_toks / B, 2) if B > 0 else 0.0,
            "mtp_tps": round(mtp_tps, 2),
            "speedup": round(speedup, 2)
        }
        results.append(row)
        line = (f"{B:5d} | {vram_mb:9.1f} | {base_gpu_ms:8.3f} | {base_wall_ms:9.3f} | {base_tps:9.2f} | "
                f"{mtp_gpu_ms:8.3f} | {mtp_wall_ms:8.3f} | {eff_toks:10.2f} ({eff_toks/B:4.2f}/u) | "
                f"{mtp_tps:10.2f} | {speedup:7.2f}x")
        print(line)

        lib.qwen35_engine_destroy(handle)

    print("=" * 132)

    # Save benchmark telemetry to json
    out_json_path = os.path.abspath("benchmarks/real_batch_benchmark_results.json")
    with open(out_json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nTelemetry saved to {out_json_path}")

if __name__ == "__main__":
    run_real_benchmarks()
