#!/usr/bin/env python3
"""
Teacher-forced output-distribution comparison on WikiText-2 (test).

  python tools/v2/eval_kl.py dump <source>      # source: engine[_bf16|_fp8|_int8] | conv | gguf | hf
  python tools/v2/eval_kl.py compare <ref> <a> [<b> ...]

dump    : runs the source over the first NTOK tokens (one sequence) and saves next-token
          log-probabilities (fp16, [NTOK, vocab]) to $EVAL_DIR/<source>.npy
compare : KL(ref || x), top-1 agreement with ref, and perplexity of each source.

Sources
  engine : the CUDA engine (build/v2/libq35v2.so) on data/v2 weights
  conv   : fp32 PyTorch reference on data/v2 weights (isolates engine numerics from conversion)
  gguf   : fp32 PyTorch reference on exact dequantized GGUF Q4_K_M weights (what llama.cpp/Ollama run)
  hf     : fp32/bf16 PyTorch reference on the original Qwen/Qwen3.5-9B bf16 safetensors
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref as R  # noqa: E402

NTOK = int(os.environ.get("NTOK", 2048))
EVAL_DIR = os.environ.get("EVAL_DIR", "data/eval/kl")
GGUF = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
dev = "cuda"
V = 248320


def tokens():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(R.HF_SNAPSHOT)
    text = open("data/eval/wikitext2_test.txt").read()
    ids = tok.encode(text[:200000])
    return ids[:NTOK]


# ---------------------------------------------------------------------------------------------
# Weight sources for the reference model (same interface as ref.Weights: f32, linear, embed)
# ---------------------------------------------------------------------------------------------
class GGUFWeights:
    def __init__(self):
        import gguf
        self.gq = gguf.quants
        self.r = gguf.GGUFReader(GGUF)
        self.t = {t.name: t for t in self.r.tensors}

    def _deq(self, name, rows=None):
        t = self.t[name]
        N, K = int(t.shape[1]), int(t.shape[0]) if len(t.shape) > 1 else 1
        data = t.data if rows is None else t.data[rows[0]:rows[1]]
        w = self.gq.dequantize(data, t.tensor_type).astype(np.float32)
        return w.reshape(-1, K) if len(t.shape) > 1 else w

    def _parts(self, name):
        l, kind = name.split(".", 1)
        p = f"blk.{int(l[1:])}."
        attn = (int(l[1:]) + 1) % 4 == 0
        return {"in": ["attn_q", "attn_k", "attn_v"] if attn else ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"],
                "out": ["attn_output"] if attn else ["ssm_out"],
                "gate_up": ["ffn_gate", "ffn_up"], "down": ["ffn_down"]}[kind], p

    def f32(self, name):
        m = {"norm_out": "output_norm.weight"}
        if name in ("norm_attn", "norm_post"):
            k = "attn_norm" if name == "norm_attn" else "post_attention_norm"
            return torch.from_numpy(np.stack([np.asarray(self.t[f"blk.{l}.{k}.weight"].data, np.float32)
                                              for l in range(32)])).to(dev).view(-1)
        if name in m:
            return torch.from_numpy(np.asarray(self.t[m[name]].data, np.float32).copy()).to(dev)
        l, kind = name.split(".", 1)
        g = {"conv_w": "ssm_conv1d.weight", "ssm_a": "ssm_a", "dt_bias": "ssm_dt.bias", "ssm_norm": "ssm_norm.weight",
             "q_norm": "attn_q_norm.weight", "k_norm": "attn_k_norm.weight"}[kind]
        return torch.from_numpy(np.asarray(self.t[f"blk.{int(l[1:])}.{g}"].data, np.float32).copy()).to(dev).view(-1)

    def linear(self, h, name, N, K, CT=None):
        if name == "lm_head":
            outs = []
            for s in range(0, V, 16384):
                w = torch.from_numpy(self._deq("output.weight", (s, min(V, s + 16384)))).to(dev)
                outs.append(h @ w.T)
                del w
            return torch.cat(outs, -1)
        parts, p = self._parts(name)
        outs = []
        for part in parts:
            w = torch.from_numpy(self._deq(p + part + ".weight")).to(dev)
            outs.append(h @ w.T)
            del w
        return torch.cat(outs, -1)

    def embed(self, toks):
        t = self.t["token_embd.weight"]
        rows = np.stack([self.gq.dequantize(t.data[i:i + 1], t.tensor_type).reshape(-1) for i in toks])
        return torch.from_numpy(rows.astype(np.float32)).to(dev)


class HFWeights:
    """Original bf16 checkpoint. Converted on the fly to the GGUF conventions ref.Model expects:
    norms stored as 1+w, ssm_a = -exp(A_log), conv weight [8192][4]. V heads stay in HF (grouped) order."""

    def __init__(self):
        from safetensors import safe_open
        from huggingface_hub import snapshot_download
        d = snapshot_download("Qwen/Qwen3.5-9B", allow_patterns=["*.safetensors", "*.json"])
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.files = {}
        self.where = {}
        for k, f in idx.items():
            self.where[k] = os.path.join(d, f)
        self.open = lambda path: self.files.setdefault(path, safe_open(path, framework="pt", device="cpu"))
        pre = [k for k in idx if k.endswith("embed_tokens.weight")][0]
        self.prefix = pre[: -len("embed_tokens.weight")]

    def g(self, key):
        k = self.prefix + key
        return self.open(self.where[k]).get_tensor(k)

    def f32(self, name):
        if name in ("norm_attn", "norm_post"):
            k = "input_layernorm" if name == "norm_attn" else "post_attention_layernorm"
            return torch.stack([1 + self.g(f"layers.{l}.{k}.weight").float() for l in range(32)]).to(dev).view(-1)
        if name == "norm_out":
            return (1 + self.g("norm.weight").float()).to(dev)
        l, kind = name.split(".", 1)
        L = int(l[1:])
        if kind == "conv_w":
            return self.g(f"layers.{L}.linear_attn.conv1d.weight").float().reshape(8192, 4).to(dev).view(-1)
        if kind == "ssm_a":
            return (-torch.exp(self.g(f"layers.{L}.linear_attn.A_log").float())).to(dev)
        if kind == "dt_bias":
            return self.g(f"layers.{L}.linear_attn.dt_bias").float().to(dev)
        if kind == "ssm_norm":
            return self.g(f"layers.{L}.linear_attn.norm.weight").float().to(dev)
        if kind in ("q_norm", "k_norm"):
            return (1 + self.g(f"layers.{L}.self_attn.{kind}.weight").float()).to(dev)
        raise KeyError(name)

    def _mats(self, name):
        if name == "lm_head":
            return ["lm_head.weight"] if (self.prefix + "lm_head.weight") in self.where or "lm_head.weight" in self.where \
                else ["embed_tokens.weight"]
        l, kind = name.split(".", 1)
        L = int(l[1:])
        attn = (L + 1) % 4 == 0
        b = f"layers.{L}."
        return {"in": [b + "self_attn.q_proj.weight", b + "self_attn.k_proj.weight", b + "self_attn.v_proj.weight"]
                if attn else [b + "linear_attn.in_proj_qkv.weight", b + "linear_attn.in_proj_z.weight",
                              b + "linear_attn.in_proj_b.weight", b + "linear_attn.in_proj_a.weight"],
                "out": [b + ("self_attn.o_proj.weight" if attn else "linear_attn.out_proj.weight")],
                "gate_up": [b + "mlp.gate_proj.weight", b + "mlp.up_proj.weight"],
                "down": [b + "mlp.down_proj.weight"]}[kind]

    def get_any(self, key):
        if key == "lm_head.weight" and "lm_head.weight" in self.where:
            return self.open(self.where["lm_head.weight"]).get_tensor("lm_head.weight")
        return self.g(key)

    def linear(self, h, name, N, K, CT=None):
        outs = []
        for key in self._mats(name):
            w = self.get_any(key)
            for s in range(0, w.shape[0], 32768):
                ww = w[s:s + 32768].to(dev).float()
                outs.append(h @ ww.T)
                del ww
        return torch.cat(outs, -1)

    def embed(self, toks):
        e = self.g("embed_tokens.weight")
        return e[torch.tensor(toks)].float().to(dev)


class FullModel(R.Model):
    @torch.no_grad()
    def forward_all(self, toks):
        """Returns final-norm hidden states for all positions."""
        W = self.W
        x = W.embed(toks)
        for l in range(32):
            t0 = time.time()
            h = R.rms(x, self.norm_attn[l])
            x = x + (self.attn(l, h) if (l + 1) % 4 == 0 else self.ssm(l, h))
            h = R.rms(x, self.norm_post[l])
            gu = W.linear(h, f"L{l}.gate_up", 24576, 4096)
            x = x + W.linear(F.silu(gu[:, :12288]) * gu[:, 12288:], f"L{l}.down", 4096, 12288, CT=64)
            print(f"  layer {l} {time.time() - t0:.1f}s", flush=True)
        return R.rms(x, self.norm_out)


def dump(source):
    os.makedirs(EVAL_DIR, exist_ok=True)
    toks = tokens()
    out = np.lib.format.open_memmap(os.path.join(EVAL_DIR, f"{source}.npy"), mode="w+", dtype=np.float16,
                                    shape=(len(toks), V))
    t0 = time.time()
    if source.startswith("engine"):  # engine, engine_bf16, engine_fp8, engine_int8 (KV cache format)
        if "_" in source:
            os.environ["Q35_KV"] = source.split("_", 1)[1]
        from engine import Engine
        E = Engine(B=1, ctx=len(toks) + 8)
        E.reset(0)
        for s in range(0, len(toks), 256):
            chunk = toks[s:s + 256]
            _, lg = E.prefill_logits(0, chunk, s)
            out[s:s + len(chunk)] = torch.log_softmax(torch.from_numpy(lg).to(dev), -1).half().cpu().numpy()
        E.close()
    else:
        W = {"conv": lambda: R.Weights(), "gguf": GGUFWeights, "hf": HFWeights}[source]()
        m = FullModel(W, headmap="grouped" if source == "hf" else "tiled")
        hN = m.forward_all(toks)
        for s in range(0, len(toks), 256):
            lg = W.linear(hN[s:s + 256], "lm_head", V, 4096, CT=256)
            out[s:s + lg.shape[0]] = torch.log_softmax(lg.float(), -1).half().cpu().numpy()
    out.flush()
    print(f"{source}: dumped {len(toks)} positions in {time.time() - t0:.0f}s")


def compare(refname, others):
    toks = np.array(tokens())
    ref = np.load(os.path.join(EVAL_DIR, f"{refname}.npy"), mmap_mode="r")
    n = len(toks) - 1
    tgt = torch.from_numpy(toks[1:]).to(dev)
    res = {}
    for name in [refname] + others:
        x = np.load(os.path.join(EVAL_DIR, f"{name}.npy"), mmap_mode="r")
        kl, agree, nll, kls = 0.0, 0, 0.0, []
        for s in range(0, n, 128):
            e = min(n, s + 128)
            lr = torch.from_numpy(np.asarray(ref[s:e])).to(dev).float()
            lx = torch.from_numpy(np.asarray(x[s:e])).to(dev).float()
            k = (lr.exp() * (lr - lx)).sum(-1).clamp_min(0)
            kls.append(k.cpu())
            agree += (lr.argmax(-1) == lx.argmax(-1)).sum().item()
            nll += -lx.gather(1, tgt[s:e, None]).sum().item()
        kls = torch.cat(kls)
        res[name] = {"ppl": math.exp(nll / n), "kl_mean": kls.mean().item(), "kl_p99": kls.quantile(0.99).item(),
                     "top1_agree": agree / n}
    print(f"reference = {refname}, {n} positions of WikiText-2 test")
    print(f"{'source':10s} {'PPL':>8s} {'KL mean':>10s} {'KL p99':>10s} {'top-1 agree':>12s}")
    for k, v in res.items():
        print(f"{k:10s} {v['ppl']:8.3f} {v['kl_mean']:10.5f} {v['kl_p99']:10.4f} {100 * v['top1_agree']:11.2f}%")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3:])
