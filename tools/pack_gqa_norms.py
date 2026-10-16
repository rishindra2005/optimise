#!/usr/bin/env python3
import gguf
import numpy as np

GGUF_PATH = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
reader = gguf.GGUFReader(GGUF_PATH)
t_map = {t.name: t for t in reader.tensors}

gqa_layers = [3, 7, 11, 15, 19, 23, 27, 31]
all_q = []
all_k = []

for l in gqa_layers:
    q_data = np.frombuffer(t_map[f"blk.{l}.attn_q_norm.weight"].data, dtype=np.float32)
    k_data = np.frombuffer(t_map[f"blk.{l}.attn_k_norm.weight"].data, dtype=np.float32)
    all_q.append(q_data)
    all_k.append(k_data)

all_q = np.concatenate(all_q)
all_k = np.concatenate(all_k)

all_q.tofile("data/gqa_q_norm.bin")
all_k.tofile("data/gqa_k_norm.bin")

print(f"Packed 8 GQA layers:")
print(f"  q_norm: {all_q.shape} range [{all_q.min()}, {all_q.max()}]")
print(f"  k_norm: {all_k.shape} range [{all_k.min()}, {all_k.max()}]")
