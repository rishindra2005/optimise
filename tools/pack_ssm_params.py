#!/usr/bin/env python3
"""
Pack SSM parameters from data/ssm_params.npz into contiguous binary files:
- data/ssm_a.bin (24 * 32 floats = 3,072 bytes)
- data/ssm_dt_bias.bin (24 * 32 floats = 3,072 bytes)
- data/ssm_norm_w.bin (24 * 128 floats = 12,288 bytes)
- data/conv_weights.bin (24 * 4 * 8192 floats = 3,145,728 bytes)
"""

import numpy as np

data = np.load("data/ssm_params.npz")

ssm_layers = [l for l in range(32) if (l + 1) % 4 != 0]
assert len(ssm_layers) == 24

all_a = []
all_dt = []
all_norm = []
all_conv = []

for l in ssm_layers:
    a = data[f"blk.{l}.ssm_a"].astype(np.float32)
    dt = data[f"blk.{l}.ssm_dt"].astype(np.float32)
    norm = data[f"blk.{l}.ssm_norm"].astype(np.float32)
    conv = data[f"blk.{l}.ssm_conv"].astype(np.float32)

    assert a.shape == (32,)
    assert dt.shape == (32,)
    assert norm.shape == (128,)
    assert conv.shape == (32768,)

    all_a.append(a)
    all_dt.append(dt)
    all_norm.append(norm)
    all_conv.append(conv)

all_a = np.concatenate(all_a)
all_dt = np.concatenate(all_dt)
all_norm = np.concatenate(all_norm)
all_conv = np.concatenate(all_conv)

all_a.tofile("data/ssm_a.bin")
all_dt.tofile("data/ssm_dt_bias.bin")
all_norm.tofile("data/ssm_norm_w.bin")
all_conv.tofile("data/conv_weights.bin")

print(f"Packed 24 SSM layers:")
print(f"  ssm_a: {all_a.shape} ({all_a.nbytes} bytes) range [{all_a.min()}, {all_a.max()}]")
print(f"  ssm_dt: {all_dt.shape} ({all_dt.nbytes} bytes) range [{all_dt.min()}, {all_dt.max()}]")
print(f"  ssm_norm: {all_norm.shape} ({all_norm.nbytes} bytes) range [{all_norm.min()}, {all_norm.max()}]")
print(f"  conv_weights: {all_conv.shape} ({all_conv.nbytes} bytes) range [{all_conv.min()}, {all_conv.max()}]")
