#!/usr/bin/env python3
"""
Convert Qwen3.5-9B Q4_K_M GGUF -> v2 engine format (data/v2/).

Weight format ("W4G32"): every projection matrix W[N out][K in] is stored as
    w = d[n][sb] * sc[n][g] * q[n][k] - dmin[n][sb] * m[n][g]
with q in [0,15], groups of 32 along K (g), superblocks of 256 along K (sb),
sc/m uint8 and d/dmin fp16.  Q4_K tensors are repacked losslessly; Q5_K/Q6_K
tensors are re-quantized (asymmetric RTN, 8-bit group scales).

Packed GEMM layout (see src/v2/qwen35_v2.cu, w4g32 GEMM):
  qw  : [N/32][K/32][32 lanes][4 x u32]                      (512 B per tile-group)
  sm  : [N/32][K/32][r=8][t=4][sc,m]  uint8                  (64 B per tile-group)
  dd  : [N/32][K/256][r=8][t=4][d,dmin] fp16                 (128 B per tile-superblock)
  lane l -> column n = T*32 + t*8 + l//4, k = g*32 + (l%4)*8 + j,
  nibble position of j: (j//2) + 4*(j%2)
"""
import os, sys, time, json
import numpy as np
import gguf
from gguf.quants import Q4_K
import gguf.quants as gq

GGUF_PATH = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
OUT_DIR = "data/v2"

NIB_POS = np.array([(j // 2) + 4 * (j % 2) for j in range(8)], dtype=np.uint32)


def q4k_parts(raw, N, K):
    nb = K // 256
    blocks = np.ascontiguousarray(raw).reshape(N * nb, 144)
    d = blocks[:, 0:2].copy().view(np.float16).reshape(N, nb)
    dmin = blocks[:, 2:4].copy().view(np.float16).reshape(N, nb)
    sc, m = Q4_K.get_scale_min(blocks[:, 4:16].copy())
    qs = blocks[:, 16:144].reshape(N * nb, 4, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    q = (qs & np.uint8(0x0F)).reshape(N, K)
    return q, sc.reshape(N, K // 32).astype(np.uint8), m.reshape(N, K // 32).astype(np.uint8), d, dmin


def requant(w):
    """w: float32 [N, K] -> (q, sc, m, d, dmin) asymmetric g32, 8-bit group scales."""
    N, K = w.shape
    g = w.reshape(N, K // 32, 32)
    lo = np.minimum(g.min(-1), 0.0)
    hi = np.maximum(g.max(-1), 0.0)
    s = (hi - lo) / 15.0
    o = -lo
    s_sb = s.reshape(N, K // 256, 8)
    o_sb = o.reshape(N, K // 256, 8)
    d = (s_sb.max(-1) / 255.0).astype(np.float16)
    dmin = (o_sb.max(-1) / 255.0).astype(np.float16)
    df = d.astype(np.float32)[..., None]
    dmf = dmin.astype(np.float32)[..., None]
    sc = np.where(df > 0, np.rint(s_sb / np.where(df > 0, df, 1)), 0).clip(0, 255)
    mm = np.where(dmf > 0, np.rint(o_sb / np.where(dmf > 0, dmf, 1)), 0).clip(0, 255)
    sq = (df * sc).reshape(N, K // 32, 1)
    oq = (dmf * mm).reshape(N, K // 32, 1)
    q = np.where(sq > 0, np.rint((g + oq) / np.where(sq > 0, sq, 1)), 0).clip(0, 15)
    return (q.reshape(N, K).astype(np.uint8), sc.reshape(N, K // 32).astype(np.uint8),
            mm.reshape(N, K // 32).astype(np.uint8), d, dmin)


def get_parts(t):
    N = int(t.shape[1]); K = int(t.shape[0])
    if t.tensor_type == gguf.GGMLQuantizationType.Q4_K:
        return q4k_parts(t.data, N, K)
    w = gq.dequantize(t.data, t.tensor_type).astype(np.float32).reshape(N, K)
    return requant(w)


def cat_parts(parts):
    return tuple(np.concatenate([p[i] for p in parts], axis=0) for i in range(5))


def pack(q, sc, m, d, dmin):
    N, K = q.shape
    assert N % 32 == 0 and K % 256 == 0, (N, K)
    T, G, SB = N // 32, K // 32, K // 256
    qq = q.reshape(T, 4, 8, G, 4, 8).transpose(0, 3, 2, 4, 1, 5).astype(np.uint32)  # T,G,r,q4,t,j
    qw = np.zeros(qq.shape[:-1], dtype=np.uint32)
    for j in range(8):
        qw |= qq[..., j] << (4 * NIB_POS[j])
    qw = np.ascontiguousarray(qw.reshape(T, G, 32, 4))
    smv = np.stack([sc, m], axis=-1).reshape(T, 4, 8, G, 2).transpose(0, 3, 2, 1, 4)    # T,G,r,t,2
    ddv = np.stack([d, dmin], axis=-1).reshape(T, 4, 8, SB, 2).transpose(0, 3, 2, 1, 4)  # T,SB,r,t,2
    return qw, np.ascontiguousarray(smv), np.ascontiguousarray(ddv.astype(np.float16))


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.index = []
        self.off = 0

    def add(self, name, arr):
        arr = np.ascontiguousarray(arr)
        pad = (-self.off) % 256
        if pad:
            self.f.write(b"\0" * pad)
            self.off += pad
        self.f.write(arr.tobytes())
        self.index.append((name, self.off, arr.nbytes))
        self.off += arr.nbytes

    def add_matrix(self, name, parts):
        qw, smv, ddv = pack(*parts)
        self.add(name + ".qw", qw)
        self.add(name + ".sm", smv)
        self.add(name + ".dd", ddv)

    def close(self, index_path):
        self.f.close()
        with open(index_path, "w") as fi:
            for name, off, nb in self.index:
                fi.write(f"{name} {off} {nb}\n")


def f32(t):
    return np.asarray(t.data, dtype=np.float32).copy()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    r = gguf.GGUFReader(GGUF_PATH)
    tm = {t.name: t for t in r.tensors}
    w = Writer(os.path.join(OUT_DIR, "weights.bin"))

    norms_attn, norms_post = [], []
    for l in range(32):
        tl = time.time()
        p = f"blk.{l}."
        is_attn = (l + 1) % 4 == 0
        norms_attn.append(f32(tm[p + "attn_norm.weight"]))
        norms_post.append(f32(tm[p + "post_attention_norm.weight"]))
        if is_attn:
            inp = cat_parts([get_parts(tm[p + "attn_q.weight"]), get_parts(tm[p + "attn_k.weight"]),
                             get_parts(tm[p + "attn_v.weight"])])
            w.add_matrix(f"L{l}.in", inp)
            w.add_matrix(f"L{l}.out", get_parts(tm[p + "attn_output.weight"]))
            w.add(f"L{l}.q_norm", f32(tm[p + "attn_q_norm.weight"]))
            w.add(f"L{l}.k_norm", f32(tm[p + "attn_k_norm.weight"]))
        else:
            inp = cat_parts([get_parts(tm[p + "attn_qkv.weight"]), get_parts(tm[p + "attn_gate.weight"]),
                             get_parts(tm[p + "ssm_beta.weight"]), get_parts(tm[p + "ssm_alpha.weight"])])
            w.add_matrix(f"L{l}.in", inp)
            w.add_matrix(f"L{l}.out", get_parts(tm[p + "ssm_out.weight"]))
            w.add(f"L{l}.conv_w", f32(tm[p + "ssm_conv1d.weight"]))     # [8192][4]
            w.add(f"L{l}.ssm_a", f32(tm[p + "ssm_a"]))                   # [32]  (= -exp(A_log))
            w.add(f"L{l}.dt_bias", f32(tm[p + "ssm_dt.bias"]))           # [32]
            w.add(f"L{l}.ssm_norm", f32(tm[p + "ssm_norm.weight"]))      # [128]
        w.add_matrix(f"L{l}.gate_up", cat_parts([get_parts(tm[p + "ffn_gate.weight"]),
                                                  get_parts(tm[p + "ffn_up.weight"])]))
        w.add_matrix(f"L{l}.down", get_parts(tm[p + "ffn_down.weight"]))
        print(f"layer {l:2d} {'attn' if is_attn else 'ssm '} done in {time.time() - tl:.1f}s", flush=True)

    w.add("norm_attn", np.stack(norms_attn))
    w.add("norm_post", np.stack(norms_post))
    w.add("norm_out", f32(tm["output_norm.weight"]))

    # LM head (Q6_K -> requant) in row chunks
    t = tm["output.weight"]
    N, K = int(t.shape[1]), int(t.shape[0])
    chunks = []
    CH = 8192 * 4
    for s in range(0, N, CH):
        e = min(N, s + CH)
        wf = gq.dequantize(t.data[s:e], t.tensor_type).astype(np.float32).reshape(e - s, K)
        chunks.append(requant(wf))
        print(f"lm_head rows {e}/{N}", flush=True)
    w.add_matrix("lm_head", cat_parts(chunks))
    del chunks
    w.close(os.path.join(OUT_DIR, "index.txt"))

    # Embedding table -> bf16 [248320][4096] (host-resident, read via zero-copy)
    t = tm["token_embd.weight"]
    with open(os.path.join(OUT_DIR, "embed_bf16.bin"), "wb") as fe:
        for s in range(0, N, CH):
            e = min(N, s + CH)
            ef = gq.dequantize(t.data[s:e], t.tensor_type).astype(np.float32).reshape(e - s, K)
            fe.write((ef.view(np.uint32) + 0x7FFF + ((ef.view(np.uint32) >> 16) & 1) >> 16).astype(np.uint16).tobytes())
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
