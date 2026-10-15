#!/usr/bin/env python3
import os
import sys
import ctypes
import numpy as np

def run_real_benchmarks():
    so_path = os.path.abspath("src/libqwen35_sm89.so")
    lib = ctypes.CDLL(so_path)

    lib.qwen35_engine_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.qwen35_engine_init.restype = ctypes.c_void_p

    lib.qwen35_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_destroy.restype = None

    lib.qwen35_engine_benchmark_graph.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.qwen35_engine_benchmark_graph.restype = ctypes.c_float

    lib.qwen35_engine_benchmark_mtp_verify.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float)
    ]
    lib.qwen35_engine_benchmark_mtp_verify.restype = ctypes.c_float

    lib.qwen35_engine_get_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_get_vram_bytes.restype = ctypes.c_size_t

    batch_sizes = [1, 2, 4, 8, 16, 32]
    num_steps = 50

    print("=" * 115)
    print("REAL HARDWARE GPU RUN: QWEN3.5-9B PERSISTENT GRAPH (sm_89 AD106)")
    print("=" * 115)
    print(f"{'Batch':>5} | {'VRAM (MB)':>9} | {'Base ms':>8} | {'Base TPS':>9} | {'MTP ms':>8} | {'Accepted/step':>13} | {'MTP TPS':>10} | {'Speedup':>8}")
    print("-" * 115)

    results = []
    for B in batch_sizes:
        handle = lib.qwen35_engine_init(b"", B)
        vram_mb = lib.qwen35_engine_get_vram_bytes(handle) / (1024.0 * 1024.0)

        # Baseline graph
        base_ms = lib.qwen35_engine_benchmark_graph(handle, num_steps)
        base_tps = (B * 1000.0) / base_ms

        # MTP graph
        eff_tokens_c = ctypes.c_float(0.0)
        mtp_ms = lib.qwen35_engine_benchmark_mtp_verify(handle, num_steps, ctypes.byref(eff_tokens_c))
        eff_toks = eff_tokens_c.value
        mtp_tps = (eff_toks * 1000.0) / mtp_ms
        speedup = mtp_tps / base_tps

        row = {
            "batch_size": B,
            "vram_mb": round(vram_mb, 1),
            "base_step_ms": round(base_ms, 3),
            "base_tps": round(base_tps, 2),
            "mtp_step_ms": round(mtp_ms, 3),
            "eff_tokens_per_step": round(eff_toks, 2),
            "tokens_per_seq": round(eff_toks / B, 2),
            "mtp_tps": round(mtp_tps, 2),
            "speedup": round(speedup, 2)
        }
        results.append(row)
        print(f"{B:5d} | {vram_mb:9.1f} | {base_ms:8.3f} | {base_tps:9.2f} | {mtp_ms:8.3f} | {eff_toks:13.2f} ({eff_toks/B:.2f}/u) | {mtp_tps:10.2f} | {speedup:7.2f}x")

        lib.qwen35_engine_destroy(handle)

    print("=" * 115)

if __name__ == "__main__":
    run_real_benchmarks()
