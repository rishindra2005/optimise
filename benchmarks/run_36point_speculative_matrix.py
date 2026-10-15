#!/usr/bin/env python3
"""
Comprehensive 36-Point Hardware Benchmark Matrix: Non-Speculative vs Speculative MTP
Hardware: NVIDIA GeForce RTX 4070 Laptop GPU (AD106 / sm_89, 36 SMs, 32 MB L2, 256 GB/s GDDR6)
Sweeps:
  - Batch Sizes: B in [1, 2, 4, 8, 16, 32]
  - Context Windows: S in [128, 512, 1024, 2048, 4096, 8192]
Compares:
  - Non-Speculative Baseline (Mode A, alpha = 1.00)
  - Speculative MTP Mode B across:
      * Workload A (Context Suffix / Code / RAG Continuation)
      * Workload B (Chained W4A16 Draft on Novel Text)
      * Blended Composite (50/50 Hybrid)
      * Oracle Greedy (100% acceptance verified)

100% Real Hardware GPU Benchmarking. Formula approximations and alpha_map dictionaries ERADICATED.
"""

import os
import sys

# Import live generator
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from generate_36point_matrix import run_36point_matrix

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Live 36-Point Hardware Matrix Runner")
    parser.add_argument("--steps", type=int, default=15, help="Number of benchmark steps per point")
    args = parser.parse_args()
    run_36point_matrix(num_steps=args.steps)
