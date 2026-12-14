#!/usr/bin/env python3
"""Download evaluation sets via the Hugging Face datasets-server JSON API into data/eval/ (no extra deps)."""
import json, os, urllib.request, urllib.parse, time

OUT = "data/eval"
API = "https://datasets-server.huggingface.co/rows"


def rows(dataset, config, split, n, start=0):
    out = []
    while len(out) < n:
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                    "offset": start + len(out), "length": min(100, n - len(out))})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                    d = json.load(r)
                break
            except Exception as e:
                time.sleep(2 + 3 * attempt)
        else:
            raise RuntimeError(f"failed to fetch {dataset}")
        got = [x["row"] for x in d["rows"]]
        if not got:
            break
        out += got
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f"{OUT}/gsm8k_test.json"):
        wt = []
    else:
        wt = rows("Salesforce/wikitext", "wikitext-2-raw-v1", "test", 2000)
    if wt:
        with open(f"{OUT}/wikitext2_test.txt", "w") as f:
            f.write("".join(r["text"] for r in wt))
        json.dump(rows("openai/gsm8k", "main", "test", 250), open(f"{OUT}/gsm8k_test.json", "w"))
    gsm = json.load(open(f"{OUT}/gsm8k_test.json"))
    # 600 MMLU questions: 6 pages of 100 at fixed offsets spread over the 14042-question test set
    mmlu = []
    for off in (0, 2400, 4800, 7200, 9600, 12000):
        mmlu += rows("cais/mmlu", "all", "test", 100, start=off)
        time.sleep(1)
    json.dump(mmlu, open(f"{OUT}/mmlu_test_600.json", "w"))
    print(len(wt), len(gsm), len(mmlu))
