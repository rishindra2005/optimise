#!/usr/bin/env python3
"""
Task benchmarks (greedy, non-thinking chat): GSM8K and MMLU, on the v2 engine or on Ollama.

  python tools/v2/bench_tasks.py engine     # continuous batching, B=32
  python tools/v2/bench_tasks.py ollama     # qwen3.5:9b (llama.cpp, original Q4_K_M GGUF)
  python tools/v2/bench_tasks.py report

Results: data/eval/results_<backend>.json (per-question outputs) ; report compares the two.
"""
import json, os, re, sys, time, urllib.request
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HF_SNAPSHOT = "/home/rishi/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
EOS = {248044, 248046}
N_GSM = int(os.environ.get("N_GSM", 250))
N_MMLU = int(os.environ.get("N_MMLU", 600))


def chat(user):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def tasks():
    gsm = json.load(open("data/eval/gsm8k_test.json"))[:N_GSM]
    mmlu = json.load(open("data/eval/mmlu_test_600.json"))[:N_MMLU]
    out = []
    for i, g in enumerate(gsm):
        out.append({"task": "gsm8k", "id": i, "max_new": 512,
                    "prompt": chat(g["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."),
                    "gold": g["answer"].split("####")[-1].strip().replace(",", "")})
    for i, m in enumerate(mmlu):
        opts = "\n".join(f"{L}. {c}" for L, c in zip("ABCD", m["choices"]))
        out.append({"task": "mmlu", "id": i, "max_new": 8,
                    "prompt": chat(f"{m['question']}\n\n{opts}\n\nAnswer with only the letter of the correct option."),
                    "gold": "ABCD"[m["answer"]]})
    return out


def num(s):
    try:
        return float(s.replace(",", "").replace("$", "").strip().rstrip("."))
    except ValueError:
        return None


def grade(t, text):
    if t["task"] == "gsm8k":
        b = re.findall(r"\\boxed\{([^{}]*)\}", text)
        cand = b[-1] if b else (re.findall(r"-?\d[\d,]*\.?\d*", text) or [""])[-1]
        cand = re.sub(r"[^\d.\-]", "", cand.replace(",", ""))
        v, g = num(cand) if cand else None, num(t["gold"])
        return cand, v is not None and g is not None and abs(v - g) < 1e-6
    m = re.search(r"\b([ABCD])\b", text)
    pred = m.group(1) if m else ""
    return pred, pred == t["gold"]


def run_engine(ts):
    import numpy as np
    from engine import Engine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_SNAPSHOT)
    B = 32
    E = Engine(B=B, ctx=1024)
    q = deque(range(len(ts)))
    slots = [None] * B
    outs = {}
    cur = np.zeros(B, np.int32)
    pos = np.zeros(B, np.int32)
    gen = 0
    t0 = time.time()
    enc = {}
    reserved = [0] * B          # worst-case KV tokens per slot (prompt + max_new), rounded to pages
    budget = E.kv_total()
    page = lambda n: -(-n // 16) * 16
    while q or any(s is not None for s in slots):
        for b in range(B):
            if slots[b] is None and q:
                i = q[0]
                ids = enc.setdefault(i, tok.encode(ts[i]["prompt"]))
                need = page(min(1024, len(ids) + ts[i]["max_new"]))
                if sum(reserved) + need > budget:
                    break  # wait for running requests to free KV pages
                q.popleft()
                reserved[b] = need
                E.reset(b)
                E.prefill(b, ids[:-1], 0)
                cur[b], pos[b] = ids[-1], len(ids) - 1
                slots[b] = (i, [])
        nxt = E.step(cur, pos)
        for b in range(B):
            if slots[b] is None:
                continue
            i, o = slots[b]
            t = int(nxt[b])
            if t not in EOS:
                o.append(t)
                gen += 1
            if t in EOS or len(o) >= ts[i]["max_new"] or pos[b] + 1 >= 1024:
                outs[i] = tok.decode(o)
                slots[b] = None
                reserved[b] = 0
            else:
                cur[b], pos[b] = t, pos[b] + 1
    dt = time.time() - t0
    E.close()
    return [outs[i] for i in range(len(ts))], {"seconds": dt, "generated_tokens": gen}


def run_ollama(ts):
    outs = []
    gen = 0
    t0 = time.time()
    for k, t in enumerate(ts):
        body = {"model": "qwen3.5:9b", "prompt": t["prompt"], "raw": True, "stream": False,
                "options": {"temperature": 0, "top_k": 1, "num_predict": t["max_new"], "num_ctx": 2048, "seed": 0}}
        req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        outs.append(r["response"])
        gen += r.get("eval_count", 0)
        if k % 50 == 0:
            print(f"  ollama {k}/{len(ts)} {time.time() - t0:.0f}s", flush=True)
    dt = time.time() - t0
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(
        {"model": "qwen3.5:9b", "keep_alive": 0}).encode(), headers={"Content-Type": "application/json"}))
    return outs, {"seconds": dt, "generated_tokens": gen}


def report():
    res = {b: json.load(open(f"data/eval/results_{b}.json")) for b in ("engine", "ollama")
           if os.path.exists(f"data/eval/results_{b}.json")}
    for task in ("gsm8k", "mmlu"):
        rows = {b: {x["id"]: x for x in r["items"] if x["task"] == task} for b, r in res.items()}
        common = sorted(set.intersection(*(set(v) for v in rows.values()))) if rows else []
        line = [f"{task:6s} n={len(common):3d}"]
        for b, xs in rows.items():
            ok = sum(xs[i]["correct"] for i in common)
            line.append(f"{b}: {100 * ok / max(1, len(common)):5.1f}% ({ok}/{len(common)})")
        if len(rows) == 2 and common:
            e, o = rows["engine"], rows["ollama"]
            same_pred = sum(e[i]["pred"] == o[i]["pred"] for i in common) / len(common)
            same_text = sum(e[i]["output"].strip() == o[i]["output"].strip() for i in common) / len(common)
            line.append(f"same answer: {100 * same_pred:.1f}%  identical text: {100 * same_text:.1f}%")
        print("  ".join(line))
    for b, r in res.items():
        print(f"{b}: {r['stats']['generated_tokens']} tokens in {r['stats']['seconds']:.0f}s "
              f"({r['stats']['generated_tokens'] / r['stats']['seconds']:.0f} tok/s)")


if __name__ == "__main__":
    backend = sys.argv[1]
    if backend == "report":
        report()
        sys.exit()
    ts = tasks()
    outs, stats = (run_engine if backend == "engine" else run_ollama)(ts)
    items = []
    for t, o in zip(ts, outs):
        pred, ok = grade(t, o)
        items.append({"task": t["task"], "id": t["id"], "gold": t["gold"], "pred": pred, "correct": ok, "output": o})
    json.dump({"stats": stats, "items": items}, open(f"data/eval/results_{backend}.json", "w"), indent=1)
    report()
