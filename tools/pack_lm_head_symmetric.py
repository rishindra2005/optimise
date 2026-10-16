#!/usr/bin/env python3
"""
Symmetric INT4 Packer for LM Head (output.weight).
Uses symmetric signed quantization centered at 0:
w_signed = clip(round(w_f32 / scale), -8, 7)
w_int = w_signed + 8  (mapped to 0..15)
This guarantees identical mean/bias across all 248,320 vocabulary tokens,
eliminating artificial token argmax skew.
"""

import os
import sys
import time
import numpy as np
import gguf
import gguf.quants as gq

sys.path.append("tools")
from verify_lm_head_pytorch import pack_weights_sm89_fast

GGUF_PATH = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
OUT_PATH = "data/lm_head_w4.bin"

def main():
    print("=" * 80)
    print("REPACKING REAL LM HEAD WITH SYMMETRIC ZERO-BIAS QUANTIZATION")
    print(f"Source: {GGUF_PATH}")
    print(f"Target: {OUT_PATH}")
    print("=" * 80)

    t0 = time.time()
    reader = gguf.GGUFReader(GGUF_PATH)
    t = [x for x in reader.tensors if x.name == "output.weight"][0]
    total_tokens = 248320
    K = 4096
    chunk_size = 4096
    num_chunks = (total_tokens + chunk_size - 1) // chunk_size

    full_packed = np.zeros((64, 1940, 256, 4), dtype=np.uint32)

    t_pack_start = time.time()
    for c in range(num_chunks):
        start_col = c * chunk_size
        end_col = min(total_tokens, (c + 1) * chunk_size)
        curr_n = end_col - start_col
        n_tiles = curr_n // 128
        tile_start = start_col // 128
        tile_end = tile_start + n_tiles

        sub_data = t.data[start_col:end_col]
        w_f32 = gq.dequantize(sub_data, t.tensor_type).T # [4096, curr_n]

        # Symmetric signed quantization:
        # scale = max(|w|) / 7.0
        # w_signed = clip(round(w / scale), -8, 7)
        # w_int = w_signed + 8 in [0..15]
        max_val = np.maximum(np.abs(w_f32).max(axis=0, keepdims=True), 1e-8)
        scale = max_val / 7.0
        w_signed = np.clip(np.round(w_f32 / scale), -8, 7)
        w_int = (w_signed + 8).astype(np.uint8)

        chunk_packed = pack_weights_sm89_fast(w_int, K, curr_n)
        full_packed[:, tile_start:tile_end, :, :] = chunk_packed

        if (c + 1) % 15 == 0 or (c + 1) == num_chunks:
            print(f"  Processed chunk {c+1}/{num_chunks} ({end_col}/{total_tokens} columns)...")

    t_pack_end = time.time()
    print(f"Packed {total_tokens} columns in {t_pack_end - t_pack_start:.2f} seconds!")

    print(f"Writing packed weights to {OUT_PATH}...")
    full_packed.tofile(OUT_PATH)
    file_size_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"Successfully exported {OUT_PATH} ({file_size_mb:.2f} MB) in {time.time() - t0:.2f}s total.")

if __name__ == "__main__":
    main()
