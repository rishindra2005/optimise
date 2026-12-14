#!/usr/bin/env python3
"""
Convert Qwen3.5-9B Q4_K_M GGUF -> v2 engine format (data/v2/).

Weight format ("W4G32"): every projection matrix W[N out][K in] is stored as
    w = d[n][sb] * sc[n][g] * q[n][k] - dmin[n][sb] * m[n][g]
with q in [0,15], groups of 32 along K (g), superblocks of 256 along K (sb),
sc/m uint8 and d/dmin fp16.  Q4_K tensors are repacked losslessly; Q5_K/Q6_K
tensors are stored exactly in 5/6-bit variants (see below): the packed weights are bit-identical
to the GGUF.

Packed GEMM layout (see src/v2/qwen35_v2.cu, w4g32 GEMM):
  qw  : [N/32][K/32][32 lanes][4 x u32]                      (512 B per tile-group)
  sm  : [N/32][K/32][r=8][t=4][sc,m]  uint8                  (64 B per tile-group)
  dd  : [N/32][K/256][r=8][t=4][d,dmin] fp16                 (128 B per tile-superblock)
  lane l -> column n = T*32 + t*8 + l//4, k = g*32 + (l%4)*8 + j,
  nibble position of j: (j//2) + 4*(j%2)
A matrix is a list of row segments (.segs = [n, (fmt, end_tile)...]); fmt 5/6 segments add a
high-bit plane .hp<i>: fmt 5 u32 per lane per group, fmt 6 2 x u32. fmt 6 (Q6_K) stores signed int8
scales per 16 weights in .sm ([T][G][r][t][half]) and (d, 0) in .dd: w = d*sc*(q-32).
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


def q5k_parts(raw, N, K):
    """Exact Q5_K -> (q 0..31, sc, m, d, dmin), same scale structure as Q4_K."""
    nb = K // 256
    blocks = np.ascontiguousarray(raw).reshape(N * nb, 176)
    d = blocks[:, 0:2].copy().view(np.float16).reshape(N, nb)
    dmin = blocks[:, 2:4].copy().view(np.float16).reshape(N, nb)
    sc, m = Q4_K.get_scale_min(blocks[:, 4:16].copy())
    qh = blocks[:, 16:48]
    qs = blocks[:, 48:176]
    ql = qs.reshape(N * nb, -1, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    qhb = qh.reshape(N * nb, -1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)
    ql = (ql & np.uint8(0x0F)).reshape(N * nb, -1, 32)
    qhb = (qhb & np.uint8(0x01)).reshape(N * nb, -1, 32)
    q = (ql | (qhb << np.uint8(4))).reshape(N, K)
    return q, sc.reshape(N, K // 32).astype(np.uint8), m.reshape(N, K // 32).astype(np.uint8), d, dmin


def q6k_parts(raw, N, K):
    """Exact Q6_K -> (q 0..63 [w = d*sc*(q-32)], sc int8 per 16, d)."""
    nb = K // 256
    blocks = np.ascontiguousarray(raw).reshape(N * nb, 210)
    ql, rest = blocks[:, :128], blocks[:, 128:]
    qh, rest = rest[:, :64], rest[:, 64:]
    scales, d = rest[:, :16], rest[:, 16:18]
    sc = scales.copy().view(np.int8).reshape(N, K // 16)
    d = d.copy().view(np.float16).reshape(N, nb)
    ql = ql.reshape(N * nb, -1, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    ql = (ql & np.uint8(0x0F)).reshape(N * nb, -1, 32)
    qh = qh.reshape(N * nb, -1, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    qh = (qh & np.uint8(0x03)).reshape(N * nb, -1, 32)
    q = (ql | (qh << np.uint8(4))).reshape(N, K)
    return q, sc, d


def get_parts(t):
    """-> (fmt, parts) with fmt 4/5 parts=(q, sc, m, d, dmin) or fmt 6 parts=(q, sc16, d)."""
    N = int(t.shape[1]); K = int(t.shape[0])
    if t.tensor_type == gguf.GGMLQuantizationType.Q4_K:
        return 4, q4k_parts(t.data, N, K)
    if t.tensor_type == gguf.GGMLQuantizationType.Q5_K:
        return 5, q5k_parts(t.data, N, K)
    if t.tensor_type == gguf.GGMLQuantizationType.Q6_K:
        return 6, q6k_parts(t.data, N, K)
    raise ValueError(f"unsupported type {t.tensor_type} for {t.name}")


def segments(parts_list):
    """Merge consecutive row blocks of the same format -> list of (fmt, parts)."""
    segs = []
    for fmt, parts in parts_list:
        if segs and segs[-1][0] == fmt:
            segs[-1] = (fmt, tuple(np.concatenate([a, b], axis=0) for a, b in zip(segs[-1][1], parts)))
        else:
            segs.append((fmt, parts))
    return segs


def pack_q(q):
    """low nibbles [T][G][32 lanes][4 x u32] and per-lane high bits (or None)."""
    N, K = q.shape
    T, G = N // 32, K // 32
    qq = q.reshape(T, 4, 8, G, 4, 8).transpose(0, 3, 2, 4, 1, 5).astype(np.uint32)  # T,G,r,q4,t,j
    lo = qq & 0xF
    qw = np.zeros(qq.shape[:-1], dtype=np.uint32)
    for j in range(8):
        qw |= lo[..., j] << (4 * NIB_POS[j])
    return np.ascontiguousarray(qw.reshape(T, G, 32, 4)), qq >> 4


def pack_seg(fmt, parts):
    q = parts[0]
    N, K = q.shape
    assert N % 32 == 0 and K % 256 == 0, (N, K)
    T, G, SB = N // 32, K // 32, K // 256
    qw, hi = pack_q(q)  # hi: T,G,r,q4,t,j
    if fmt in (4, 5):
        _, sc, m, d, dmin = parts
        smv = np.stack([sc, m], axis=-1).reshape(T, 4, 8, G, 2).transpose(0, 3, 2, 1, 4)      # T,G,r,t,2 u8
        ddv = np.stack([d, dmin], axis=-1).reshape(T, 4, 8, SB, 2).transpose(0, 3, 2, 1, 4)  # T,SB,r,t,2 f16
    else:
        _, sc16, d = parts
        smv = sc16.view(np.uint8).reshape(T, 4, 8, G, 2).transpose(0, 3, 2, 1, 4)              # T,G,r,t,half (int8 bits)
        ddv = np.stack([d, np.zeros_like(d)], axis=-1).reshape(T, 4, 8, SB, 2).transpose(0, 3, 2, 1, 4)
    hp = None
    if fmt == 5:   # u32 per lane: byte t: bit k = j=2k, bit 4+k = j=2k+1
        h = np.zeros(hi.shape[:-2], dtype=np.uint32)
        for t in range(4):
            for k in range(4):
                h |= hi[..., t, 2 * k] << (8 * t + k)
                h |= hi[..., t, 2 * k + 1] << (8 * t + 4 + k)
        hp = h.reshape(T, G, 32)
    elif fmt == 6:  # 2 x u32 per lane: 16-bit word t: bits 2k.. = j=2k, bits 8+2k.. = j=2k+1
        h = np.zeros(hi.shape[:-2] + (2,), dtype=np.uint32)
        for t in range(4):
            for k in range(4):
                h[..., t // 2] |= hi[..., t, 2 * k] << (16 * (t % 2) + 2 * k)
                h[..., t // 2] |= hi[..., t, 2 * k + 1] << (16 * (t % 2) + 8 + 2 * k)
        hp = h.reshape(T, G, 32, 2)
    return qw, np.ascontiguousarray(smv), np.ascontiguousarray(ddv.astype(np.float16)), hp


def dequant_seg(fmt, parts):
    """Reference float32 [N, K] for verification."""
    if fmt in (4, 5):
        q, sc, m, d, dmin = parts
        s = np.repeat(d.astype(np.float32), 8, 1) * sc
        o = np.repeat(dmin.astype(np.float32), 8, 1) * m
        return (q.reshape(q.shape[0], -1, 32) * s[..., None] - o[..., None]).reshape(q.shape)
    q, sc16, d = parts
    s = np.repeat(d.astype(np.float32), 16, 1) * sc16
    return ((q.astype(np.float32) - 32).reshape(q.shape[0], -1, 16) * s[..., None]).reshape(q.shape)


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

    def add_matrix(self, name, parts_list):
        """parts_list: [(fmt, parts), ...] row blocks in order. Writes .qw/.sm/.dd for the whole matrix,
        .segs = int32 [nseg, (fmt, end_tile) * nseg] and .hp<i> high-bit planes for 5/6-bit segments."""
        segs = segments(parts_list)
        qws, sms, dds, meta = [], [], [], [len(segs)]
        tile = 0
        hps = []
        for fmt, parts in segs:
            qw, smv, ddv, hp = pack_seg(fmt, parts)
            qws.append(qw); sms.append(smv); dds.append(ddv); hps.append(hp)
            tile += qw.shape[0]
            meta += [fmt, tile]
        self.add(name + ".qw", np.concatenate(qws))
        self.add(name + ".sm", np.concatenate(sms))
        self.add(name + ".dd", np.concatenate(dds))
        self.add(name + ".segs", np.array(meta, dtype=np.int32))
        for i, hp in enumerate(hps):
            if hp is not None:
                self.add(f"{name}.hp{i}", hp)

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
            w.add_matrix(f"L{l}.in", [get_parts(tm[p + "attn_q.weight"]), get_parts(tm[p + "attn_k.weight"]),
                                      get_parts(tm[p + "attn_v.weight"])])
            w.add_matrix(f"L{l}.out", [get_parts(tm[p + "attn_output.weight"])])
            w.add(f"L{l}.q_norm", f32(tm[p + "attn_q_norm.weight"]))
            w.add(f"L{l}.k_norm", f32(tm[p + "attn_k_norm.weight"]))
        else:
            w.add_matrix(f"L{l}.in", [get_parts(tm[p + "attn_qkv.weight"]), get_parts(tm[p + "attn_gate.weight"]),
                                      get_parts(tm[p + "ssm_beta.weight"]), get_parts(tm[p + "ssm_alpha.weight"])])
            w.add_matrix(f"L{l}.out", [get_parts(tm[p + "ssm_out.weight"])])
            w.add(f"L{l}.conv_w", f32(tm[p + "ssm_conv1d.weight"]))     # [8192][4]
            w.add(f"L{l}.ssm_a", f32(tm[p + "ssm_a"]))                   # [32]  (= -exp(A_log))
            w.add(f"L{l}.dt_bias", f32(tm[p + "ssm_dt.bias"]))           # [32]
            w.add(f"L{l}.ssm_norm", f32(tm[p + "ssm_norm.weight"]))      # [128]
        w.add_matrix(f"L{l}.gate_up", [get_parts(tm[p + "ffn_gate.weight"]), get_parts(tm[p + "ffn_up.weight"])])
        w.add_matrix(f"L{l}.down", [get_parts(tm[p + "ffn_down.weight"])])
        print(f"layer {l:2d} {'attn' if is_attn else 'ssm '} done in {time.time() - tl:.1f}s", flush=True)

    w.add("norm_attn", np.stack(norms_attn))
    w.add("norm_post", np.stack(norms_post))
    w.add("norm_out", f32(tm["output_norm.weight"]))

    # LM head (Q6_K, exact)
    w.add_matrix("lm_head", [get_parts(tm["output.weight"])])
    print("lm_head done", flush=True)
    w.close(os.path.join(OUT_DIR, "index.txt"))

    # Embedding table -> bf16 [248320][4096] (host-resident, read via zero-copy)
    t = tm["token_embd.weight"]
    N, K = int(t.shape[1]), int(t.shape[0])
    CH = 32768
    with open(os.path.join(OUT_DIR, "embed_bf16.bin"), "wb") as fe:
        for s in range(0, N, CH):
            e = min(N, s + CH)
            ef = gq.dequantize(t.data[s:e], t.tensor_type).astype(np.float32).reshape(e - s, K)
            fe.write((ef.view(np.uint32) + 0x7FFF + ((ef.view(np.uint32) >> 16) & 1) >> 16).astype(np.uint16).tobytes())
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
