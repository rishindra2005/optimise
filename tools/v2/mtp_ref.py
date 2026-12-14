#!/usr/bin/env python3
"""
PyTorch reference for the Qwen3.5 MTP (multi-token prediction) draft head, used to pin down its
semantics and measure draft acceptance before implementing it in the CUDA engine.

MTP at position t:  e = rms(embed(tok[t+1]), pre_fc_norm_embedding), h = rms(H[t], pre_fc_norm_hidden)
                    x = fc([e | h]);  one full-attention decoder layer (own KV cache, rope pos t)
                    logits = lm_head(rms(x, mtp.norm))  -> predicts tok[t+2]
H[t] is the main model's final hidden state at t (after the output norm, i.e. the lm_head input).

  python tools/v2/mtp_ref.py [n_seq]      # acceptance of 1..3-step drafts on engine GSM8K outputs
"""
import json, math, os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref as R  # noqa: E402
import eval_kl as K  # noqa: E402

dev = "cuda"


class MTP:
    def __init__(self, hf, quant=None):
        self.hf = hf
        g = lambda k: hf.open(hf.where[k]).get_tensor(k)
        p = "mtp."
        self.w = {}
        for k in hf.where:
            if k.startswith(p):
                self.w[k[len(p):]] = g(k)
        n1 = lambda k: (1 + self.w[k].float()).to(dev)
        self.norm_e = n1("pre_fc_norm_embedding.weight")
        self.norm_h = n1("pre_fc_norm_hidden.weight")
        self.norm_in = n1("layers.0.input_layernorm.weight")
        self.norm_post = n1("layers.0.post_attention_layernorm.weight")
        self.q_norm = n1("layers.0.self_attn.q_norm.weight")
        self.k_norm = n1("layers.0.self_attn.k_norm.weight")
        self.norm_out = n1("norm.weight")
        L = lambda k: self.w[k].to(dev).float()
        self.fc = L("fc.weight")
        self.qkv = torch.cat([L("layers.0.self_attn.q_proj.weight"), L("layers.0.self_attn.k_proj.weight"),
                              L("layers.0.self_attn.v_proj.weight")])
        self.o = L("layers.0.self_attn.o_proj.weight")
        self.gu = torch.cat([L("layers.0.mlp.gate_proj.weight"), L("layers.0.mlp.up_proj.weight")])
        self.down = L("layers.0.mlp.down_proj.weight")
        if quant:
            for k in ("fc", "qkv", "o", "gu", "down"):
                setattr(self, k, quant(getattr(self, k)))

    def layer(self, x, pos):
        """x [T,4096] residual input at positions pos (consecutive, causal over the T rows)."""
        T = x.shape[0]
        h = R.rms(x, self.norm_in)
        Y = h @ self.qkv.T
        qg = Y[:, :8192].view(T, 16, 512)
        q, gate = qg[..., :256], qg[..., 256:].reshape(T, 4096)
        k = Y[:, 8192:9216].view(T, 4, 256)
        v = Y[:, 9216:].view(T, 4, 256)
        q, k = R.rms(q, self.q_norm), R.rms(k, self.k_norm)
        inv = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, device=dev).float() / 64))
        fr = torch.outer(pos.float(), inv)
        cos = torch.cat([fr.cos(), fr.cos()], -1)[:, None, :]
        sin = torch.cat([fr.sin(), fr.sin()], -1)[:, None, :]

        def rope(t):
            tr, tp = t[..., :64], t[..., 64:]
            rh = torch.cat([-tr[..., 32:], tr[..., :32]], -1)
            return torch.cat([tr * cos + rh * sin, tp], -1)

        q, k = rope(q), rope(k)
        kk, vv = k.repeat_interleave(4, 1), v.repeat_interleave(4, 1)
        sc = torch.einsum("thd,shd->hts", q, kk) / 16.0
        mask = torch.arange(T, device=dev)[None, :] > torch.arange(T, device=dev)[:, None]
        sc = sc.masked_fill(mask[None], float("-inf"))
        o = torch.einsum("hts,shd->thd", torch.softmax(sc, -1), vv).reshape(T, 4096) * torch.sigmoid(gate)
        x = x + o @ self.o.T
        h = R.rms(x, self.norm_post)
        gu = h @ self.gu.T
        x = x + (F.silu(gu[:, :12288]) * gu[:, 12288:]) @ self.down.T
        return R.rms(x, self.norm_out)

    def step_input(self, emb, hid):
        return torch.cat([R.rms(emb, self.norm_e), R.rms(hid, self.norm_h)], -1) @ self.fc.T


def q6(w):
    """Simulate the engine's Q6 packing of MTP weights (per-16 int8 scales, per-256 fp16 d)."""
    N, Kd = w.shape
    b = w.view(N, Kd // 16, 16)
    s = b.abs().amax(-1) / 31.0
    d = (s.view(N, Kd // 256, 16).amax(-1) / 127.0).clamp_min(1e-12).half().float()
    sc = torch.round(s / d.repeat_interleave(16, 1)).clamp(-128, 127)
    step = (sc * d.repeat_interleave(16, 1)).clamp_min(1e-20)
    q = torch.round(b / step[..., None]).clamp(-32, 31)
    return (q * step[..., None]).view(N, Kd)


@torch.no_grad()
def main():
    from transformers import AutoTokenizer
    nseq = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    quant = q6 if os.environ.get("MTP_Q6") == "1" else None
    tok = AutoTokenizer.from_pretrained(R.HF_SNAPSHOT)
    res = json.load(open("data/eval/results_engine.json"))["items"]
    items = [x for x in res if x["task"] == "gsm8k"][:nseq]
    import bench_tasks
    prompts = {t["id"]: t["prompt"] for t in bench_tasks.tasks() if t["task"] == "gsm8k"}
    W = R.Weights()
    model = K.FullModel(W)
    hf = K.HFWeights()
    mtp = MTP(hf, quant)
    E = W  # embed / lm_head from the engine's weights
    stats = {k: [0, 0] for k in (1, 2, 3)}
    for it in items:
        p_ids = tok.encode(prompts[it["id"]])
        o_ids = tok.encode(it["output"])
        ids = p_ids + o_ids
        model.reset()
        H = model.forward_all(ids)                            # [T,4096] normed
        logits = torch.cat([E.linear(H[s:s + 256], "lm_head", 248320, 4096, CT=256) for s in range(0, len(ids), 256)])
        g = logits.argmax(-1)                                 # main-model greedy next token at each t
        T = len(ids)
        tt = torch.tensor(ids, device=dev)
        # draft step 1 over all positions: input (embed tok[t+1], H[t]) -> predicts tok[t+2]
        x = mtp.step_input(E.embed(ids[1:]), H[:-1])
        pos = torch.arange(T - 1, device=dev)
        h1 = mtp.layer(x, pos)
        d1 = E.linear(h1, "lm_head", 248320, 4096, CT=256).argmax(-1)
        lo = len(p_ids)  # evaluate on generated region only
        # chain: step k uses previous draft token and previous MTP hidden. Approximate the chain's KV context
        # by recomputing the layer over the true prefix + chained rows (exact for the last row).
        for t in range(lo, T - 4):
            ok = True
            if d1[t] != g[t + 1]:
                ok = False
            stats[1][0] += ok; stats[1][1] += 1
            if not ok:
                continue
            # step 2: input (embed d1[t], h1[t]) at position t+1, context = MTP rows 0..t + this row
            x2 = torch.cat([x[:t + 1], mtp.step_input(E.embed([int(d1[t])]), h1[t:t + 1])])
            h2 = mtp.layer(x2, torch.arange(t + 2, device=dev))[-1:]
            d2 = E.linear(h2, "lm_head", 248320, 4096, CT=256).argmax(-1)[0]
            ok2 = bool(d2 == g[t + 2])
            stats[2][0] += ok2; stats[2][1] += 1
            if not ok2:
                continue
            x3 = torch.cat([x2, mtp.step_input(E.embed([int(d2)]), h2)])
            h3 = mtp.layer(x3, torch.arange(t + 3, device=dev))[-1:]
            d3 = E.linear(h3, "lm_head", 248320, 4096, CT=256).argmax(-1)[0]
            stats[3][0] += bool(d3 == g[t + 3]); stats[3][1] += 1
        print(f"seq {it['id']}: T={T} gen={T - lo}  step1 {stats[1][0]}/{stats[1][1]}", flush=True)
    a1 = stats[1][0] / stats[1][1]
    a2 = stats[2][0] / max(1, stats[2][1])
    a3 = stats[3][0] / max(1, stats[3][1])
    print(f"acceptance: step1 {a1:.3f}  step2|1 {a2:.3f}  step3|2 {a3:.3f}")
    for k in (1, 2, 3):
        e = 1 + sum(a1 * (a2 if j >= 2 else 1) * (a3 if j >= 3 else 1) for j in range(1, k + 1))
        print(f"  k={k}: expected tokens per verify = {e:.2f}")


if __name__ == "__main__":
    main()
