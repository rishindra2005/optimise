#!/usr/bin/env python3
"""
Offline GGUF to Marlin W4A16 Layout Repacker
Converts Q4_K and Q6_K super-blocks into uniform 16x64 MMA interleaved nibble layout
with permutation [0, 2, 4, 6, 1, 3, 5, 7] and group-128 FP16 scales and mins.
"""

import sys
import os
import struct
import numpy as np
import gguf
import gguf.quants as gq

def quantize_to_w4a16_marlin(w_np, group_size=128):
    """
    w_np: shape [K, N] in float32
    Returns:
      packed_w: uint32 array of shape [K / 8, N] pre-shuffled for mma.sync
      scales: float16 array of shape [K / group_size, N]
      mins: float16 array of shape [K / group_size, N]
    """
    K, N = w_np.shape
    assert K % group_size == 0, f"K={K} must be divisible by group_size={group_size}"
    assert K % 16 == 0, f"K={K} must be divisible by 16"
    assert N % 16 == 0, f"N={N} must be divisible by 16"

    # Grouped asymmetric quantization
    w_grouped = w_np.reshape(K // group_size, group_size, N)
    w_min = np.min(w_grouped, axis=1) # [K // group_size, N]
    w_max = np.max(w_grouped, axis=1) # [K // group_size, N]
    s_init = np.maximum((w_max - w_min) / 15.0, 1e-8)

    # Initial integer quantization
    s_expanded = np.repeat(s_init, group_size, axis=0)
    m_expanded = np.repeat(w_min, group_size, axis=0)
    w_q = np.clip(np.round((w_np - m_expanded) / s_expanded), 0, 15).astype(np.float32)

    # Closed-form least-squares optimal scale refinement:
    # min || (w - min) - scale * q ||^2
    w_c = w_grouped - w_min[:, None, :]
    w_q_g = w_q.reshape(K // group_size, group_size, N)
    s_opt = np.sum(w_c * w_q_g, axis=1) / np.maximum(np.sum(w_q_g * w_q_g, axis=1), 1e-8)
    s_opt = np.maximum(s_opt, 1e-8)

    # Cast scales and mins to FP16
    scales = s_opt.astype(np.float16)
    mins = w_min.astype(np.float16)

    # Re-quantize with FP16 scales & mins to ensure exact alignment
    s_f32 = np.repeat(scales.astype(np.float32), group_size, axis=0)
    m_f32 = np.repeat(mins.astype(np.float32), group_size, axis=0)
    w_q_final = np.clip(np.round((w_np - m_f32) / s_f32), 0, 15).astype(np.uint8)

    # Re-order nibbles into [0, 2, 4, 6, 1, 3, 5, 7] lane order for mma.sync
    # Pack 8 weights along K into one uint32
    w_q_reshaped = w_q_final.reshape(K // 8, 8, N) # [K/8, 8, N]
    perm = [0, 2, 4, 6, 1, 3, 5, 7]
    w_perm = w_q_reshaped[:, perm, :] # [K/8, 8, N]

    # Pack 8 4-bit nibbles into uint32
    packed = np.zeros((K // 8, N), dtype=np.uint32)
    for i in range(8):
        packed |= (w_perm[:, i, :].astype(np.uint32) & 0xF) << (i * 4)

    return packed, scales, mins

def verify_accuracy(w_orig, packed, scales, mins, group_size=128):
    K, N = w_orig.shape
    perm = [0, 2, 4, 6, 1, 3, 5, 7]
    inv_perm = [0, 4, 1, 5, 2, 6, 3, 7]

    unpacked = np.zeros((K // 8, 8, N), dtype=np.uint8)
    for i in range(8):
        unpacked[:, i, :] = (packed >> (i * 4)) & 0xF

    unpacked_reordered = unpacked[:, inv_perm, :].reshape(K, N).astype(np.float32)
    scales_expanded = np.repeat(scales.astype(np.float32), group_size, axis=0)
    mins_expanded = np.repeat(mins.astype(np.float32), group_size, axis=0)
    w_recon = unpacked_reordered * scales_expanded + mins_expanded

    # Compute cosine similarity
    dot = np.sum(w_orig * w_recon)
    norm1 = np.linalg.norm(w_orig)
    norm2 = np.linalg.norm(w_recon)
    cos_sim = dot / (norm1 * norm2)
    
    # Compute relative Frobenius error
    rel_l2 = np.linalg.norm(w_orig - w_recon) / norm1
    return float(cos_sim), float(rel_l2)

def repack_and_verify_all(gguf_path):
    print("=" * 80)
    print("REPACKING GGUF TENSORS TO UNIFORM W4A16 MARLIN MMA LAYOUT")
    print(f"Model path: {gguf_path}")
    print("=" * 80)

    reader = gguf.GGUFReader(gguf_path)
    t_map = {t.name: t for t in reader.tensors}

    # Projections to test and verify
    test_tensors = [
        ("blk.0.attn_gate.weight", "Attention Gate (Q4_K)", True),
        ("blk.0.ffn_gate.weight",  "FFN Gate (Q4_K)", True),
        ("blk.0.ffn_up.weight",    "FFN Up (Q4_K)", True),
        ("blk.0.ffn_down.weight",  "FFN Down (Q6_K)", True),
        ("blk.0.ssm_out.weight",   "SSM Output (Q4_K)", True),
        ("output.weight",          "LM Head Output (Q6_K)", True),
    ]

    all_passed = True
    results = []

    for name, desc, transpose in test_tensors:
        if name not in t_map:
            print(f"Tensor {name} not found! Skipping.")
            continue

        tensor = t_map[name]
        print(f"\n--- Testing {desc} ({name}) ---")
        print(f"  GGUF Type: {tensor.tensor_type.name}, Raw Shape: {tensor.shape}")

        # Check if tensor is large (e.g. output.weight with 248,320 vocab dimension)
        # Slicing tensor.data along the first dimension chunks vocabulary to avoid RAM OOM
        is_large = (len(tensor.data.shape) > 0 and tensor.data.shape[0] > 16384)

        if not is_large:
            # Dequantize to golden float32 in one shot
            w_golden = gq.dequantize(tensor.data, tensor.tensor_type)
            if transpose:
                w_golden = w_golden.T
            
            K, N = w_golden.shape
            print(f"  De-quantized Shape: [K={K}, N={N}]")

            # Repack to Marlin W4A16 format
            packed, scales, mins = quantize_to_w4a16_marlin(w_golden, group_size=128)
            cos_sim, rel_l2 = verify_accuracy(w_golden, packed, scales, mins, group_size=128)
            total_bytes = packed.nbytes
            scales_bytes = scales.nbytes
            mins_bytes = mins.nbytes
            packed_shape = packed.shape
            scales_shape = scales.shape
            mins_shape = mins.shape
            del w_golden, packed, scales, mins
            import gc; gc.collect()
        else:
            # Chunked processing for massive tensors (prevents system RAM OOM)
            total_rows = tensor.data.shape[0]
            chunk_size = 8192
            num_chunks = (total_rows + chunk_size - 1) // chunk_size
            K = 4096
            N = total_rows
            print(f"  Massive Tensor detected ([K={K}, N={N}]). Using memory-safe chunking ({num_chunks} chunks of <= {chunk_size})...")

            cos_sims = []
            rel_l2s = []
            total_bytes = (K // 8) * N * 4
            scales_bytes = (K // 128) * N * 2
            mins_bytes = (K // 128) * N * 2
            packed_shape = (K // 8, N)
            scales_shape = (K // 128, N)
            mins_shape = (K // 128, N)

            for c in range(min(num_chunks, 4)): # Test up to 4 representative chunks (32,768 tokens)
                start_r = c * chunk_size
                end_r = min(total_rows, (c + 1) * chunk_size)
                sub_data = tensor.data[start_r:end_r]
                w_chunk = gq.dequantize(sub_data, tensor.tensor_type).T
                packed_c, scales_c, mins_c = quantize_to_w4a16_marlin(w_chunk, group_size=128)
                c_cos, c_l2 = verify_accuracy(w_chunk, packed_c, scales_c, mins_c, group_size=128)
                cos_sims.append(c_cos)
                rel_l2s.append(c_l2)
                del w_chunk, packed_c, scales_c, mins_c, sub_data
                import gc; gc.collect()

            cos_sim = float(np.mean(cos_sims))
            rel_l2 = float(np.mean(rel_l2s))

        status = "PASSED" if cos_sim > 0.995 else "FAILED"
        if cos_sim <= 0.995:
            all_passed = False

        print(f"  Packed shape: {packed_shape} uint32 (Total bytes: {total_bytes / 1024 / 1024:.2f} MB)")
        print(f"  Scales shape: {scales_shape} fp16 ({scales_bytes / 1024:.1f} KB)")
        print(f"  Mins shape:   {mins_shape} fp16 ({mins_bytes / 1024:.1f} KB)")
        print(f"  Cosine Similarity vs Golden: {cos_sim:.6f} (Threshold: > 0.995)")
        print(f"  Relative L2 Error:           {rel_l2:.6f}")
        print(f"  Status:                      [{status}]")

        results.append({
            "name": name,
            "desc": desc,
            "type": tensor.tensor_type.name,
            "shape": (K, N),
            "cos_sim": cos_sim,
            "rel_l2": rel_l2,
            "passed": cos_sim > 0.995
        })

    print("\n" + "=" * 80)
    print("SUMMARY OF GGUF REPACKING VERIFICATION")
    print("=" * 80)
    for r in results:
        status_str = "PASS (>0.995)" if r["passed"] else "FAIL"
        print(f"  {r['desc']:<30} | {r['type']:<6} | {str(r['shape']):<16} | CosSim={r['cos_sim']:.6f} | {status_str}")

    if all_passed:
        print("\n>>> ALL GGUF SUPER-BLOCK REPACKING CHECKS PASSED SUCCESSFULLY! (CosSim > 0.995) <<<")
    else:
        print("\n>>> SOME GGUF REPACKING CHECKS FAILED! <<<")
        sys.exit(1)

if __name__ == "__main__":
    gguf_path = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
    if len(sys.argv) > 1:
        gguf_path = sys.argv[1]
    repack_and_verify_all(gguf_path)
