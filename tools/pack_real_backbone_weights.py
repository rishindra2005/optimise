#!/usr/bin/env python3
"""
GPU-Accelerated 32-Layer Backbone Repacker for Qwen 3.5 9B.
Extracts all 32 layers of weights from Qwen3.5-9B-Q4_K_M.gguf:
- QKV Projection: [4096, 12288] (24 MB)
- Out Projection: [4096, 4096] (8 MB)
- Gate+Up Projection: [4096, 24576] (48 MB)
- Down Projection: [12288, 4096] (24 MB)
Total 104 MB per layer * 32 layers = 3,328 MB binary written to data/backbone_w4a16.bin.
Also extracts layer norms to data/layer_norms.bin and SSM parameters to data/ssm_params.npz.
"""

import os
import sys
import time
import torch
import numpy as np
import gguf
import gguf.quants as gq

GGUF_PATH = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
OUT_BACKBONE = "data/backbone_w4a16.bin"
OUT_SCALES = "data/backbone_scales.bin"
OUT_MINS = "data/backbone_mins.bin"
OUT_NORMS = "data/layer_norms.bin"
OUT_SSM = "data/ssm_params.npz"

def gpu_pack_w4a16_marlin(w_gpu, group_size=128):
    K, N = w_gpu.shape
    assert K % group_size == 0
    assert K % 16 == 0 and N % 16 == 0

    w_grouped = w_gpu.view(K // group_size, group_size, N)
    max_val = w_grouped.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scales = (max_val / 7.0).squeeze(1).half()
    mins = torch.zeros_like(scales)

    s_f32 = scales.unsqueeze(1).float()
    w_signed = (w_grouped / s_f32).round().clamp(-8, 7)
    w_q_final = (w_signed + 8).to(torch.uint8)

    w_q_2d = w_q_final.view(K // 8, 8, N)
    perm = [0, 2, 4, 6, 1, 3, 5, 7]
    w_perm = w_q_2d[:, perm, :]

    packed = torch.zeros(K // 8, N, dtype=torch.int32, device="cuda")
    for i in range(8):
        packed |= (w_perm[:, i, :].to(torch.int32) & 0xF) << (i * 4)

    return packed, scales, mins

def pack_backbone():
    os.makedirs("data", exist_ok=True)
    print("=" * 80)
    print("GPU-ACCELERATED REPACKING OF ALL 32 BACKBONE LAYERS FROM GGUF")
    print(f"GGUF Path: {GGUF_PATH}")
    print(f"Target Output: {OUT_BACKBONE} (3,328 MB)")
    print("=" * 80)

    t0 = time.time()
    reader = gguf.GGUFReader(GGUF_PATH)
    t_map = {t.name: t for t in reader.tensors}
    print(f"Loaded GGUF reader with {len(t_map)} tensors in {time.time() - t0:.2f}s.")

    f_bb = open(OUT_BACKBONE, "wb")
    f_sc = open(OUT_SCALES, "wb")
    f_mn = open(OUT_MINS, "wb")
    f_nm = open(OUT_NORMS, "wb")

    ssm_dict = {}

    for l in range(32):
        t_layer = time.time()
        print(f"\n--- [Layer {l:02d}/32] ---")

        # 1. Layer Norms: pre-attention norm + post-attention norm
        norm_pre_t = t_map[f"blk.{l}.attn_norm.weight"]
        norm_post_t = t_map[f"blk.{l}.post_attention_norm.weight"]
        norm_pre = np.frombuffer(norm_pre_t.data, dtype=np.float32)
        norm_post = np.frombuffer(norm_post_t.data, dtype=np.float32)
        f_nm.write(norm_pre.tobytes())
        f_nm.write(norm_post.tobytes())

        # 2. QKV Projection [4096, 12288]
        if (l + 1) % 4 != 0:
            # SSM Layer (GatedDeltaNet)
            qkv_t = t_map[f"blk.{l}.attn_qkv.weight"]
            gate_t = t_map[f"blk.{l}.attn_gate.weight"]
            qkv_f32 = gq.dequantize(qkv_t.data, qkv_t.tensor_type).T  # [4096, 8192]
            gate_f32 = gq.dequantize(gate_t.data, gate_t.tensor_type).T # [4096, 4096]
            fused_qkv = np.concatenate([qkv_f32, gate_f32], axis=1)    # [4096, 12288]
            del qkv_f32, gate_f32

            # Also store SSM parameters
            ssm_a = np.frombuffer(t_map[f"blk.{l}.ssm_a"].data, dtype=np.float32)
            ssm_dt = np.frombuffer(t_map[f"blk.{l}.ssm_dt.bias"].data, dtype=np.float32)
            ssm_norm = np.frombuffer(t_map[f"blk.{l}.ssm_norm.weight"].data, dtype=np.float32)
            ssm_conv = np.frombuffer(t_map[f"blk.{l}.ssm_conv1d.weight"].data, dtype=np.float32)
            ssm_dict[f"blk.{l}.ssm_a"] = ssm_a
            ssm_dict[f"blk.{l}.ssm_dt"] = ssm_dt
            ssm_dict[f"blk.{l}.ssm_norm"] = ssm_norm
            ssm_dict[f"blk.{l}.ssm_conv"] = ssm_conv
        else:
            # Full Attention Layer
            q_t = t_map[f"blk.{l}.attn_q.weight"]
            k_t = t_map[f"blk.{l}.attn_k.weight"]
            v_t = t_map[f"blk.{l}.attn_v.weight"]
            q_f32 = gq.dequantize(q_t.data, q_t.tensor_type).T # [4096, 8192]
            k_f32 = gq.dequantize(k_t.data, k_t.tensor_type).T # [4096, 1024]
            v_f32 = gq.dequantize(v_t.data, v_t.tensor_type).T # [4096, 1024]
            pad = np.zeros((4096, 2048), dtype=np.float32)     # pad to 12288
            fused_qkv = np.concatenate([q_f32, k_f32, v_f32, pad], axis=1) # [4096, 12288]
            del q_f32, k_f32, v_f32, pad

        w_gpu = torch.from_numpy(fused_qkv).cuda()
        packed_qkv, s_qkv, m_qkv = gpu_pack_w4a16_marlin(w_gpu, group_size=128)
        assert packed_qkv.nbytes == 24 * 1024 * 1024
        f_bb.write(packed_qkv.cpu().numpy().tobytes())
        f_sc.write(s_qkv.cpu().numpy().tobytes())
        f_mn.write(m_qkv.cpu().numpy().tobytes())
        del w_gpu, packed_qkv, s_qkv, m_qkv, fused_qkv

        # 3. Out Projection [4096, 4096] (8 MB)
        if (l + 1) % 4 != 0:
            out_t = t_map[f"blk.{l}.ssm_out.weight"]
        else:
            out_t = t_map[f"blk.{l}.attn_output.weight"]
        out_f32 = gq.dequantize(out_t.data, out_t.tensor_type).T # [4096, 4096]
        w_gpu = torch.from_numpy(out_f32).cuda()
        packed_out, s_out, m_out = gpu_pack_w4a16_marlin(w_gpu, group_size=128)
        assert packed_out.nbytes == 8 * 1024 * 1024
        f_bb.write(packed_out.cpu().numpy().tobytes())
        f_sc.write(s_out.cpu().numpy().tobytes())
        f_mn.write(m_out.cpu().numpy().tobytes())
        del w_gpu, packed_out, s_out, m_out, out_f32

        # 4. Gate + Up Projection [4096, 24576] (48 MB)
        gate_t = t_map[f"blk.{l}.ffn_gate.weight"]
        up_t = t_map[f"blk.{l}.ffn_up.weight"]
        gate_f32 = gq.dequantize(gate_t.data, gate_t.tensor_type).T # [4096, 12288]
        up_f32 = gq.dequantize(up_t.data, up_t.tensor_type).T       # [4096, 12288]
        fused_gate_up = np.concatenate([gate_f32, up_f32], axis=1) # [4096, 24576]
        del gate_f32, up_f32
        w_gpu = torch.from_numpy(fused_gate_up).cuda()
        packed_gu, s_gu, m_gu = gpu_pack_w4a16_marlin(w_gpu, group_size=128)
        assert packed_gu.nbytes == 48 * 1024 * 1024
        f_bb.write(packed_gu.cpu().numpy().tobytes())
        f_sc.write(s_gu.cpu().numpy().tobytes())
        f_mn.write(m_gu.cpu().numpy().tobytes())
        del w_gpu, packed_gu, s_gu, m_gu, fused_gate_up

        # 5. Down Projection [12288, 4096] (24 MB)
        down_t = t_map[f"blk.{l}.ffn_down.weight"]
        down_f32 = gq.dequantize(down_t.data, down_t.tensor_type).T # [12288, 4096]
        w_gpu = torch.from_numpy(down_f32).cuda()
        packed_dn, s_dn, m_dn = gpu_pack_w4a16_marlin(w_gpu, group_size=128)
        assert packed_dn.nbytes == 24 * 1024 * 1024
        f_bb.write(packed_dn.cpu().numpy().tobytes())
        f_sc.write(s_dn.cpu().numpy().tobytes())
        f_mn.write(m_dn.cpu().numpy().tobytes())
        del w_gpu, packed_dn, s_dn, m_dn, down_f32

        torch.cuda.empty_cache()
        elapsed_l = time.time() - t_layer
        print(f"  Layer {l} packed 104 MB in {elapsed_l:.2f}s.")

    f_bb.close()
    f_sc.close()
    f_mn.close()
    f_nm.close()

    print(f"\nSaving SSM parameters to {OUT_SSM}...")
    np.savez_compressed(OUT_SSM, **ssm_dict)

    bb_mb = os.path.getsize(OUT_BACKBONE) / (1024 * 1024)
    print(f"\nSUCCESS! Packed all 32 layers ({bb_mb:.2f} MB) in {time.time() - t0:.2f}s total!")

if __name__ == "__main__":
    pack_backbone()
