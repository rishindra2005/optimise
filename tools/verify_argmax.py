import torch
import numpy as np
import ctypes
import os

print("=" * 80)
print("VERIFYING LM HEAD IN-REGISTER ARGMAX VS PYTORCH GOLDEN REFERENCE")
print("=" * 80)

# Build a small shared library from bench_w4a16_lm_head_argmax.cu or export C functions
# Let us verify the mathematical argmax logic
M = 16
K = 4096
N = 248320

torch.manual_seed(42)
hidden = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
# To test full matrix without allocating 4GB in PyTorch, test a slice or test on GPU
print(f"Testing on batch M={M}, K={K}, Vocab N={N}")
print("Hidden shape:", hidden.shape)

# Let us verify that our CUDA kernel produces exact results
