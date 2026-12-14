#!/usr/bin/env python3
"""
PyTorch reference for Qwen3.5-9B on the v2 converted weights (data/v2).
Follows transformers' modeling_qwen3_5.py math exactly (fp32 compute), with
GGUF conventions (norm weights already +1, ssm_a = -exp(A_log)).

Usage: python tools/v2/ref.py "prompt" [n_tokens]
Env:   V2_HEADMAP=tiled|grouped  (k-head used by v-head h: h%16 or h//2)
"""
import os, sys, math, time
import numpy as np
import torch
import torch.nn.functional as F

DATA = os.environ.get("V2_DATA", "data/v2")
HF_SNAPSHOT = "/home/rishi/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
NIB_POS = [(j // 2) + 4 * (j % 2) for j in range(8)]
dev = "cuda"


class Weights:
    def __init__(self, path=DATA):
        self.idx = {}
        for line in open(os.path.join(path, "index.txt")):
            n, o, b = line.split()
            self.idx[n] = (int(o), int(b))
        self.mm = np.memmap(os.path.join(path, "weights.bin"), dtype=np.uint8, mode="r")
        self.emb = np.memmap(os.path.join(path, "embed_bf16.bin"), dtype=np.uint16, mode="r").reshape(248320, 4096)

    def raw(self, name, dtype):
        o, b = self.idx[name]
        return np.frombuffer(self.mm[o:o + b], dtype=dtype)

    def f32(self, name):
        return torch.from_numpy(self.raw(name, np.float32).copy()).to(dev)

    def segs(self, name):
        m = self.raw(name + ".segs", np.int32)
        return [(int(m[1 + 2 * i]), int(m[2 + 2 * i])) for i in range(int(m[0]))]

    def dequant_tiles(self, name, N, K, t0, t1):
        """fp32 [rows of tiles t0..t1) on GPU, decoded exactly as the engine kernel does."""
        T, G, SB = N // 32, K // 32, K // 256
        nt = t1 - t0
        n = nt * 32
        qw = torch.from_numpy(self.raw(name + ".qw", np.int32).reshape(T, G, 32, 4)[t0:t1].copy()).to(dev)
        lo = torch.stack([(qw >> (4 * NIB_POS[j])) & 0xF for j in range(8)], dim=-1)  # nt,G,32(lane),4(t),8(j)
        sm_u8 = self.raw(name + ".sm", np.uint8).reshape(T, G, 8, 4, 2)[t0:t1]
        dd_all = torch.from_numpy(self.raw(name + ".dd", np.float16).reshape(T, SB, 8, 4, 2)[t0:t1].copy()).to(dev).float()
        out = torch.empty(n, K, device=dev)
        start = 0
        for i, (fmt, end) in enumerate(self.segs(name)):
            a, b = max(start, t0), min(end, t1)
            if a < b:
                sl = slice(a - t0, b - t0)
                q = lo[sl].clone()
                if fmt == 5:
                    hp = torch.from_numpy(self.raw(f"{name}.hp{i}", np.int32).reshape(-1, G, 32)[a - start:b - start].copy()).to(dev)
                    for t in range(4):
                        for k in range(4):
                            q[..., t, 2 * k] += 16 * ((hp >> (8 * t + k)) & 1)
                            q[..., t, 2 * k + 1] += 16 * ((hp >> (8 * t + 4 + k)) & 1)
                elif fmt == 6:
                    hp = torch.from_numpy(self.raw(f"{name}.hp{i}", np.int32).reshape(-1, G, 32, 2)[a - start:b - start].copy()).to(dev)
                    for t in range(4):
                        w = hp[..., t // 2]
                        for k in range(4):
                            q[..., t, 2 * k] += 16 * ((w >> (16 * (t % 2) + 2 * k)) & 3)
                            q[..., t, 2 * k + 1] += 16 * ((w >> (16 * (t % 2) + 8 + 2 * k)) & 3)
                ns = (b - a) * 32
                qf = q.reshape(b - a, G, 8, 4, 4, 8).permute(0, 4, 2, 1, 3, 5).reshape(ns, K).float()
                dd = dd_all[sl].permute(0, 3, 2, 1, 4).reshape(ns, SB, 2)
                if fmt in (4, 5):
                    sm = torch.from_numpy(sm_u8[a - t0:b - t0].copy()).to(dev).float().permute(0, 3, 2, 1, 4).reshape(ns, G, 2)
                    sc = dd[:, :, 0].repeat_interleave(8, 1) * sm[:, :, 0]
                    of = dd[:, :, 1].repeat_interleave(8, 1) * sm[:, :, 1]
                    w = (qf.view(ns, G, 32) * sc[..., None] - of[..., None]).view(ns, K)
                else:
                    sm = torch.from_numpy(sm_u8[a - t0:b - t0].copy().view(np.int8)).to(dev).float().permute(0, 3, 2, 1, 4).reshape(ns, G * 2)
                    sc = dd[:, :, 0].repeat_interleave(16, 1) * sm
                    w = ((qf - 32).view(ns, G * 2, 16) * sc[..., None]).view(ns, K)
                out[(a - t0) * 32:(b - t0) * 32] = w
            start = end
        return out

    def linear(self, h, name, N, K, CT=128):
        """h @ W^T for a packed matrix W[N, K], dequantized on GPU in chunks of CT tiles."""
        T = N // 32
        outs = []
        for t0 in range(0, T, CT):
            w = self.dequant_tiles(name, N, K, t0, min(T, t0 + CT))
            outs.append(h @ w.T)
            del w
        return torch.cat(outs, -1)

    def embed(self, toks):
        e = torch.from_numpy(self.emb[toks].astype(np.int32) << 16).to(dev)
        return e.view(torch.float32)


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


class Model:
    def __init__(self, W, headmap="tiled"):
        self.W = W
        self.headmap = headmap
        self.norm_attn = W.f32("norm_attn").view(32, 4096)
        self.norm_post = W.f32("norm_post").view(32, 4096)
        self.norm_out = W.f32("norm_out")
        self.reset()

    def reset(self):
        self.pos = 0
        self.conv = {}
        self.S = {}
        self.K = {}
        self.V = {}

    def kh_index(self):
        h = torch.arange(32, device=dev)
        return h % 16 if self.headmap == "tiled" else h // 2

    def ssm(self, l, h):
        W, T = self.W, h.shape[0]
        Y = W.linear(h, f"L{l}.in", 12352, 4096)
        qkv, z, b, a = Y[:, :8192], Y[:, 8192:12288], Y[:, 12288:12320], Y[:, 12320:12352]
        conv_w = W.f32(f"L{l}.conv_w").view(8192, 4)
        st = self.conv.get(l, torch.zeros(3, 8192, device=dev))
        seq = torch.cat([st, qkv], 0)
        out = sum(seq[i:i + T] * conv_w[:, i] for i in range(4))
        out = F.silu(out)
        self.conv[l] = seq[-3:].clone()
        q = out[:, :2048].view(T, 16, 128)
        k = out[:, 2048:4096].view(T, 16, 128)
        v = out[:, 4096:].view(T, 32, 128)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        kh = self.kh_index()
        q, k = q[:, kh], k[:, kh]
        beta = torch.sigmoid(b)
        g = W.f32(f"L{l}.ssm_a") * F.softplus(a + W.f32(f"L{l}.dt_bias"))
        S = self.S.get(l, torch.zeros(32, 128, 128, device=dev))
        outs = []
        for t in range(T):
            S = S * torch.exp(g[t])[:, None, None]
            kv = (S * k[t][:, :, None]).sum(1)
            delta = (v[t] - kv) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            outs.append((S * q[t][:, :, None]).sum(1))
        self.S[l] = S
        o = torch.stack(outs)  # T,32,128
        o = rms(o, W.f32(f"L{l}.ssm_norm")) * F.silu(z.view(T, 32, 128))
        return W.linear(o.reshape(T, 4096), f"L{l}.out", 4096, 4096)

    def attn(self, l, h):
        W, T = self.W, h.shape[0]
        Y = W.linear(h, f"L{l}.in", 10240, 4096)
        qg = Y[:, :8192].view(T, 16, 512)
        q, gate = qg[..., :256], qg[..., 256:].reshape(T, 4096)
        k = Y[:, 8192:9216].view(T, 4, 256)
        v = Y[:, 9216:10240].view(T, 4, 256)
        q = rms(q, W.f32(f"L{l}.q_norm"))
        k = rms(k, W.f32(f"L{l}.k_norm"))
        pos = torch.arange(self.pos, self.pos + T, device=dev).float()
        inv = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, device=dev).float() / 64))
        fr = torch.outer(pos, inv)
        cos = torch.cat([fr.cos(), fr.cos()], -1)[:, None, :]
        sin = torch.cat([fr.sin(), fr.sin()], -1)[:, None, :]

        def rope(x):
            xr, xp = x[..., :64], x[..., 64:]
            rh = torch.cat([-xr[..., 32:], xr[..., :32]], -1)
            return torch.cat([xr * cos + rh * sin, xp], -1)

        q, k = rope(q), rope(k)
        Kc = torch.cat([self.K[l], k], 0) if l in self.K else k
        Vc = torch.cat([self.V[l], v], 0) if l in self.V else v
        self.K[l], self.V[l] = Kc, Vc
        S = Kc.shape[0]
        kk = Kc.repeat_interleave(4, 1)  # S,16,256
        vv = Vc.repeat_interleave(4, 1)
        sc = torch.einsum("thd,shd->hts", q, kk) / 16.0
        qpos = torch.arange(self.pos, self.pos + T, device=dev)[:, None]
        kpos = torch.arange(S, device=dev)[None, :]
        sc = sc.masked_fill((kpos > qpos)[None], float("-inf"))
        p = torch.softmax(sc, -1)
        o = torch.einsum("hts,shd->thd", p, vv).reshape(T, 4096)
        o = o * torch.sigmoid(gate)
        return W.linear(o, f"L{l}.out", 4096, 4096)

    @torch.no_grad()
    def forward(self, toks, return_hidden=False):
        W = self.W
        x = W.embed(toks)
        hiddens = []
        for l in range(32):
            h = rms(x, self.norm_attn[l])
            x = x + (self.attn(l, h) if (l + 1) % 4 == 0 else self.ssm(l, h))
            h = rms(x, self.norm_post[l])
            gu = W.linear(h, f"L{l}.gate_up", 24576, 4096)
            x = x + W.linear(F.silu(gu[:, :12288]) * gu[:, 12288:], f"L{l}.down", 4096, 12288, CT=64)
            hiddens.append(x[-1].clone())
        self.pos += len(toks)
        hN = rms(x[-1:], self.norm_out)
        lm = self.lm_head_logits(hN)
        return (lm, hiddens) if return_hidden else lm

    def lm_head_logits(self, hN):
        return self.W.linear(hN, "lm_head", 248320, 4096, CT=256)[0]


def chat_prompt(user):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_SNAPSHOT)
    user = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France?"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    raw = os.environ.get("V2_RAW") == "1"
    prompt = user if raw else chat_prompt(user)
    ids = tok.encode(prompt)
    m = Model(Weights(), os.environ.get("V2_HEADMAP", "tiled"))
    t0 = time.time()
    logits = m.forward(ids)
    out = []
    for i in range(n):
        nxt = int(torch.argmax(logits))
        out.append(nxt)
        if nxt in (248044, 248046):
            break
        logits = m.forward([nxt])
    print(f"[{time.time() - t0:.1f}s] ids={out}")
    print(repr(tok.decode(out)))


if __name__ == "__main__":
    main()
