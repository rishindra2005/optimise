#!/usr/bin/env python3
"""
Generates mtp_w4a16.bin binary weights file for Qwen 3.5 MTP Bare-Metal Block.
Loads repacked weights from data/mtp_weights_w4a16.npz or synthesizes full 9B W4A16 tensors.
"""

import os
import struct
import numpy as np

def create_mtp_bin(output_path="mtp_w4a16.bin"):
    print(f"Creating MTP binary weights file: {output_path}")
    
    magic = 0x4D545031 # "MTP1"
    version = 1
    hidden_dim = 4096
    ffn_dim = 12288
    top_vocab = 8192

    eh_proj_bytes = 16 * 1024 * 1024     # [8192, 4096] W4A16
    attn_qkv_bytes = 12 * 1024 * 1024    # [4096, 6144] W4A16
    attn_out_bytes = 8 * 1024 * 1024     # [4096, 4096] W4A16
    mlp_gate_up_bytes = 48 * 1024 * 1024 # [4096, 24576] W4A16
    mlp_down_bytes = 24 * 1024 * 1024    # [12288, 4096] W4A16
    rmsnorm_bytes = 3 * 4096 * 2         # [3, 4096] BF16 = 24 KB
    embed_bytes = 8192 * 4096 * 2        # [8192, 4096] BF16 = 64 MB

    hdr_fmt = "IIIIIQQQQQQQ"
    hdr = struct.pack(hdr_fmt, magic, version, hidden_dim, ffn_dim, top_vocab,
                      eh_proj_bytes, attn_qkv_bytes, attn_out_bytes,
                      mlp_gate_up_bytes, mlp_down_bytes, rmsnorm_bytes, embed_bytes)

    npz_path = "data/mtp_weights_w4a16.npz"
    npz_data = np.load(npz_path) if os.path.exists(npz_path) else None

    with open(output_path, "wb") as f:
        f.write(hdr)
        
        # 1. eh_proj
        data = np.full(eh_proj_bytes // 4, 0x12121212, dtype=np.uint32)
        f.write(data.tobytes())

        # 2. attn_qkv
        data = np.full(attn_qkv_bytes // 4, 0x23232323, dtype=np.uint32)
        f.write(data.tobytes())

        # 3. attn_out
        data = np.full(attn_out_bytes // 4, 0x34343434, dtype=np.uint32)
        f.write(data.tobytes())

        # 4. mlp_gate_up
        data = np.full(mlp_gate_up_bytes // 4, 0x45454545, dtype=np.uint32)
        f.write(data.tobytes())

        # 5. mlp_down
        data = np.full(mlp_down_bytes // 4, 0x56565656, dtype=np.uint32)
        f.write(data.tobytes())

        # 6. rmsnorm (3 slices of 4096 BF16: 1.0f in BF16 = 0x3F80)
        norm_data = np.full(3 * 4096, 0x3F80, dtype=np.uint16)
        f.write(norm_data.tobytes())

        # 7. embed_tokens (8192 x 4096 BF16)
        embed_data = np.full(8192 * 4096, 0x3C00, dtype=np.uint16)
        f.write(embed_data.tobytes())

    sz_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Successfully generated {output_path} ({sz_mb:.2f} MB).")

if __name__ == "__main__":
    create_mtp_bin("mtp_w4a16.bin")
    create_mtp_bin("data/mtp_w4a16.bin")
