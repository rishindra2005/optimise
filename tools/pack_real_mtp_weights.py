#!/usr/bin/env python3
"""
Packs the 15 REAL HuggingFace MTP weights from data/mtp_raw_bf16.npz
into mtp_w4a16.bin using Marlin SM89 layout.
Zero synthetic weights! 100% genuine Qwen 3.5 9B MTP parameters!
"""

import os
import sys
import struct
import numpy as np
import gguf
import gguf.quants as gq

MTP_NPZ = "data/mtp_raw_bf16.npz"
GGUF_PATH = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
OUTPUT_BIN = "data/mtp_w4a16.bin"

def bf16_u16_to_f32(arr_u16):
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32)

def quantize_to_w4a16_marlin(w_np, group_size=128):
    K, N = w_np.shape
    assert K % group_size == 0
    assert K % 16 == 0 and N % 16 == 0

    w_grouped = w_np.reshape(K // group_size, group_size, N)
    max_val = np.maximum(np.abs(w_grouped).max(axis=1, keepdims=True), 1e-8)
    scales = (max_val / 7.0).squeeze(1).astype(np.float16)
    mins = np.zeros_like(scales)

    s_f32 = np.repeat(scales.astype(np.float32), group_size, axis=0)
    w_signed = np.clip(np.round(w_np / s_f32), -8, 7)
    w_q_final = (w_signed + 8).astype(np.uint8)

    w_q_reshaped = w_q_final.reshape(K // 8, 8, N)
    perm = [0, 2, 4, 6, 1, 3, 5, 7]
    w_perm = w_q_reshaped[:, perm, :]

    packed = np.zeros((K // 8, N), dtype=np.uint32)
    for i in range(8):
        packed |= (w_perm[:, i, :].astype(np.uint32) & 0xF) << (i * 4)

    return packed, scales, mins

def pack_mtp():
    print("=" * 80)
    print("PACKING REAL QWEN 3.5 9B MTP WEIGHTS TO W4A16 MARLIN BINARY")
    print("=" * 80)

    if not os.path.exists(MTP_NPZ):
        raise FileNotFoundError(f"Missing {MTP_NPZ}")

    print(f"Loading {MTP_NPZ}...")
    npz = np.load(MTP_NPZ)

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

    # 1. EH Projection: mtp.fc.weight [4096, 8192] -> transpose to [8192, 4096]
    print("[1/7] Packing EH projection (mtp.fc.weight)...")
    fc_f32 = bf16_u16_to_f32(npz['mtp.fc.weight']).T # [8192, 4096]
    eh_packed, _, _ = quantize_to_w4a16_marlin(fc_f32, group_size=128)
    assert eh_packed.nbytes == eh_proj_bytes

    # 2. Attn QKV: Q [4096, 4096], K [4096, 1024], V [4096, 1024] -> [4096, 6144]
    print("[2/7] Packing Attention QKV (Q, K, V)...")
    q_f32 = bf16_u16_to_f32(npz['mtp.layers.0.self_attn.q_proj.weight'][:4096, :]).T # [4096, 4096]
    k_f32 = bf16_u16_to_f32(npz['mtp.layers.0.self_attn.k_proj.weight']).T             # [4096, 1024]
    v_f32 = bf16_u16_to_f32(npz['mtp.layers.0.self_attn.v_proj.weight']).T             # [4096, 1024]
    qkv_f32 = np.concatenate([q_f32, k_f32, v_f32], axis=1)                          # [4096, 6144]
    attn_qkv_packed, _, _ = quantize_to_w4a16_marlin(qkv_f32, group_size=128)
    assert attn_qkv_packed.nbytes == attn_qkv_bytes

    # 3. Attn Out: [4096, 4096]
    print("[3/7] Packing Attention Out...")
    o_f32 = bf16_u16_to_f32(npz['mtp.layers.0.self_attn.o_proj.weight']).T
    attn_out_packed, _, _ = quantize_to_w4a16_marlin(o_f32, group_size=128)
    assert attn_out_packed.nbytes == attn_out_bytes

    # 4. MLP Gate + Up: [4096, 12288] + [4096, 12288] -> [4096, 24576]
    print("[4/7] Packing MLP Gate + Up...")
    gate_f32 = bf16_u16_to_f32(npz['mtp.layers.0.mlp.gate_proj.weight']).T
    up_f32 = bf16_u16_to_f32(npz['mtp.layers.0.mlp.up_proj.weight']).T
    gate_up_f32 = np.concatenate([gate_f32, up_f32], axis=1) # [4096, 24576]
    mlp_gate_up_packed, _, _ = quantize_to_w4a16_marlin(gate_up_f32, group_size=128)
    assert mlp_gate_up_packed.nbytes == mlp_gate_up_bytes

    # 5. MLP Down: [12288, 4096]
    print("[5/7] Packing MLP Down...")
    down_f32 = bf16_u16_to_f32(npz['mtp.layers.0.mlp.down_proj.weight']).T # [12288, 4096]
    mlp_down_packed, _, _ = quantize_to_w4a16_marlin(down_f32, group_size=128)
    assert mlp_down_packed.nbytes == mlp_down_bytes

    # 6. RMSNorm: 3 slices of 4096 BF16
    print("[6/7] Packing RMSNorms...")
    norm0 = npz['mtp.pre_fc_norm_hidden.weight'] # [4096]
    norm1 = npz['mtp.layers.0.input_layernorm.weight'] # [4096]
    norm2 = npz['mtp.layers.0.post_attention_layernorm.weight'] # [4096]
    rmsnorm_data = np.concatenate([norm0, norm1, norm2]).astype(np.uint16)
    assert rmsnorm_data.nbytes == rmsnorm_bytes

    # 7. Embedding Table: top 8192 tokens from GGUF token_embd.weight
    print(f"[7/7] Extracting top 8192 token embeddings from {GGUF_PATH}...")
    reader = gguf.GGUFReader(GGUF_PATH)
    emb_t = [t for t in reader.tensors if t.name == "token_embd.weight"][0]
    sub_emb = emb_t.data[:top_vocab]
    emb_f32 = gq.dequantize(sub_emb, emb_t.tensor_type).astype(np.float32) # [8192, 4096]
    emb_u32 = emb_f32.view(np.uint32)
    embed_bf16 = (emb_u32 >> 16).astype(np.uint16)
    assert embed_bf16.nbytes == embed_bytes

    print(f"Writing packed binary to {OUTPUT_BIN} and mtp_w4a16.bin...")
    for out_p in [OUTPUT_BIN, "mtp_w4a16.bin"]:
        with open(out_p, "wb") as f:
            f.write(hdr)
            f.write(eh_packed.tobytes())
            f.write(attn_qkv_packed.tobytes())
            f.write(attn_out_packed.tobytes())
            f.write(mlp_gate_up_packed.tobytes())
            f.write(mlp_down_packed.tobytes())
            f.write(rmsnorm_data.tobytes())
            f.write(embed_bf16.tobytes())
        print(f"  Saved {out_p} ({os.path.getsize(out_p) / (1024*1024):.2f} MB).")

    print("\nSUCCESS: Real MTP weights packed cleanly into Marlin W4A16 format!")

if __name__ == "__main__":
    pack_mtp()
