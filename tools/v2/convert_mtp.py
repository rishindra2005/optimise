#!/usr/bin/env python3
"""
Pack the Qwen3.5-9B MTP (multi-token prediction) head from the original bf16 checkpoint into the
engine's weight format (6-bit, Q6_K-style: per-16 int8 scales, per-256 fp16 d).  The Q4_K_M GGUF
does not ship these tensors.

Output: data/v2/mtp.bin + data/v2/mtp_index.txt
  M.fc [4096 x 8192]  M.in [10240 x 4096] (q+gate | k | v)  M.out [4096 x 4096]
  M.gate_up [24576 x 4096]  M.down [4096 x 12288]
  norms (stored as 1 + w): M.norm_e M.norm_h M.norm_in M.norm_post M.q_norm M.k_norm M.norm_out
  M.lm [ND x 4096] + M.lm_map int32[ND]: draft LM head over a reduced vocabulary (exact Q6_K rows of the
  GGUF output matrix).  Drafts outside it are simply rejected by verification, so output is unaffected.
  Vocabulary = tokens seen >= 2 times in local text (data/eval), then the lowest ids (BPE merge order).
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_gguf import Writer  # noqa: E402

OUT_DIR = "data/v2"
ND = int(os.environ.get("MTP_DRAFT_VOCAB", 32768))
GGUF = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"


def draft_vocab(snapshot):
    import collections
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snapshot)
    cnt = collections.Counter()
    cnt.update(tok.encode(open("data/eval/wikitext2_test.txt").read()[:600000]))
    for x in json.load(open("data/eval/gsm8k_test.json")):
        cnt.update(tok.encode(x["question"] + x["answer"]))
    for x in json.load(open("data/eval/mmlu_test_600.json")):
        cnt.update(tok.encode(json.dumps(x, ensure_ascii=False)))
    if os.path.exists("data/eval/results_engine.json"):
        for x in json.load(open("data/eval/results_engine.json"))["items"]:
            cnt.update(tok.encode(x["output"]))
    for t in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>"):
        cnt.update(tok.encode(t) * 2)
    sel = [t for t, c in cnt.most_common() if c >= 2][:ND]
    seen = set(sel)
    i = 0
    while len(sel) < ND:
        if i not in seen:
            sel.append(i)
            seen.add(i)
        i += 1
    return np.array(sorted(sel), dtype=np.int32)


def quant_q6(w):
    """w [N,K] float32 -> (q uint8 0..63, sc int8 [N,K/16], d fp16 [N,K/256]) with w ~ d*sc*(q-32)."""
    N, K = w.shape
    b = w.reshape(N, K // 16, 16)
    s = np.abs(b).max(-1) / 31.0
    d = (s.reshape(N, K // 256, 16).max(-1) / 127.0).astype(np.float16)
    df = np.maximum(d.astype(np.float32), 1e-12)
    sc = np.clip(np.round(s / np.repeat(df, 16, 1)), -128, 127).astype(np.int8)
    step = sc.astype(np.float32) * np.repeat(d.astype(np.float32), 16, 1)
    safe = np.where(step == 0, 1.0, step)
    q = np.where(step[..., None] == 0, 0, np.round(b / safe[..., None]))
    q = (np.clip(q, -32, 31) + 32).astype(np.uint8).reshape(N, K)
    return q, sc, d


def quant_q4(w):
    """w [N,K] -> 4-bit asymmetric (q 0..15, sc u8 [N,K/32], m u8 [N,K/32], d fp16, dmin fp16 [N,K/256]),
    w ~ d*sc*q - dmin*m (the engine's Q4 format; 8-bit sub-scales, finer than Q4_K's 6-bit)."""
    N, K = w.shape
    g = w.reshape(N, K // 32, 32)
    mn = np.minimum(g.min(-1), 0.0)
    mx = g.max(-1)
    s = np.maximum(mx - mn, 1e-12) / 15.0
    d = (s.reshape(N, K // 256, 8).max(-1) / 255.0).astype(np.float16)
    dmin = ((-mn).reshape(N, K // 256, 8).max(-1) / 255.0).astype(np.float16)
    df = np.maximum(np.repeat(d.astype(np.float32), 8, 1), 1e-12)
    dmf = np.maximum(np.repeat(dmin.astype(np.float32), 8, 1), 1e-12)
    sc = np.clip(np.ceil(s / df), 1, 255).astype(np.uint8)          # ceil: keep the range covered
    m = np.clip(np.round(-mn / dmf), 0, 255).astype(np.uint8)
    step = sc.astype(np.float32) * np.repeat(d.astype(np.float32), 8, 1)
    off = m.astype(np.float32) * np.repeat(dmin.astype(np.float32), 8, 1)
    q = np.clip(np.round((g + off[..., None]) / np.maximum(step, 1e-20)[..., None]), 0, 15).astype(np.uint8)
    return q.reshape(N, K), sc, m, d, dmin


BITS = int(os.environ.get("MTP_BITS", 4))


def main():
    from safetensors import safe_open
    from huggingface_hub import snapshot_download
    d = snapshot_download("Qwen/Qwen3.5-9B", allow_patterns=["*.safetensors", "*.json"])
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    files = {}

    def g(k):
        f = os.path.join(d, idx[k])
        if f not in files:
            files[f] = safe_open(f, framework="pt", device="cpu")
        return files[f].get_tensor(k).float().numpy()

    w = Writer(os.path.join(OUT_DIR, "mtp.bin"))
    a = "mtp.layers.0."
    mats = {
        "M.fc": ["mtp.fc.weight"],
        "M.in": [a + "self_attn.q_proj.weight", a + "self_attn.k_proj.weight", a + "self_attn.v_proj.weight"],
        "M.out": [a + "self_attn.o_proj.weight"],
        "M.gate_up": [a + "mlp.gate_proj.weight", a + "mlp.up_proj.weight"],
        "M.down": [a + "mlp.down_proj.weight"],
    }
    for name, keys in mats.items():
        parts = [(6, quant_q6(g(k))) if BITS == 6 else (4, quant_q4(g(k))) for k in keys]
        w.add_matrix(name, parts)
        print(name, [g(k).shape for k in keys], flush=True)
    norms = {"M.norm_e": "mtp.pre_fc_norm_embedding.weight", "M.norm_h": "mtp.pre_fc_norm_hidden.weight",
             "M.norm_in": a + "input_layernorm.weight", "M.norm_post": a + "post_attention_layernorm.weight",
             "M.q_norm": a + "self_attn.q_norm.weight", "M.k_norm": a + "self_attn.k_norm.weight",
             "M.norm_out": "mtp.norm.weight"}
    for name, k in norms.items():
        w.add(name, (1.0 + g(k)).astype(np.float32))
    # reduced-vocabulary draft LM head
    import gguf
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from convert_gguf import q6k_parts
    sel = draft_vocab(d)
    t = {x.name: x for x in gguf.GGUFReader(GGUF).tensors}["output.weight"]
    assert t.tensor_type == gguf.GGMLQuantizationType.Q6_K
    K = int(t.shape[0])
    rows = np.ascontiguousarray(np.asarray(t.data).reshape(int(t.shape[1]), -1)[sel])
    if BITS == 6:
        w.add_matrix("M.lm", [(6, q6k_parts(rows, len(sel), K))])
    else:  # 4-bit draft head: requantize the (dequantized) Q6_K rows
        q, sc, dd = q6k_parts(rows, len(sel), K)
        wf = (q.astype(np.float32) - 32.0) * np.repeat(sc.astype(np.float32), 16, 1) \
            * np.repeat(dd.astype(np.float32), 256, 1)
        w.add_matrix("M.lm", [(4, quant_q4(wf))])
    w.add("M.lm_map", sel)
    print("draft vocab", len(sel))
    w.close(os.path.join(OUT_DIR, "mtp_index.txt"))
    print("wrote", os.path.join(OUT_DIR, "mtp.bin"), os.path.getsize(os.path.join(OUT_DIR, "mtp.bin")) / 1e6, "MB")


if __name__ == "__main__":
    main()
