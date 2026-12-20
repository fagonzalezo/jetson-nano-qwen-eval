"""Build the quality-check question sets (fixed seeds) in two forms:
  <task>.jsonl          one item per line: id, messages, gold answer (llama.cpp client, BF16 baseline, scorer)
  edgellm_<task>.json   Edge-LLM llm_inference input (same messages, greedy, thinking off)
MMLU: zero-shot, 1,000 test questions sampled per subject in proportion to its size; a system message asks
for a single letter (without it, Edge-LLM INT4 AWQ models explained instead of answering; smoke test 2026-12-19).
GSM8K: zero-shot step-by-step, 200 test problems; gold = the number after '####'."""
import json, random, re, sys
from collections import defaultdict
from datasets import load_dataset

OUT = sys.argv[1]
LETTERS = "ABCD"
MMLU_SYSTEM = "You are taking a multiple choice test. Reply with a single letter: A, B, C or D. Do not explain."

def mmlu(n=1000, seed=0):
    ds = load_dataset("cais/mmlu", "all", split="test")
    by = defaultdict(list)
    for i, r in enumerate(ds):
        by[r["subject"]].append(i)
    total = len(ds)
    quota = {s: max(1, round(n * len(ix) / total)) for s, ix in by.items()}
    while sum(quota.values()) > n:   # trim the largest subjects until exactly n
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        quota[max(by, key=lambda s: len(by[s]) - quota[s])] += 1
    rng = random.Random(seed)
    items = []
    for s in sorted(by):
        for i in sorted(rng.sample(by[s], quota[s])):
            r = ds[i]
            subj = s.replace("_", " ")
            opts = "\n".join(f"{LETTERS[k]}. {c}" for k, c in enumerate(r["choices"]))
            prompt = (f"The following is a multiple choice question about {subj}.\n\n{r['question'].strip()}\n{opts}\n\n"
                      "Answer with only the letter (A, B, C or D) of the correct option.")
            items.append({"id": f"mmlu-{i}", "subject": s, "gold": LETTERS[r["answer"]],
                          "messages": [{"role": "system", "content": MMLU_SYSTEM},
                                       {"role": "user", "content": prompt}]})
    return items

def gsm8k(n=200, seed=0):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = sorted(random.Random(seed).sample(range(len(ds)), n))
    items = []
    for i in idx:
        r = ds[i]
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        prompt = (f"{r['question'].strip()}\n\nSolve this step by step. "
                  "End with a final line of the form \"The answer is N\", where N is a number.")
        items.append({"id": f"gsm8k-{i}", "gold": gold, "messages": [{"role": "user", "content": prompt}]})
    return items

for task, items, max_len in (("mmlu", mmlu(), 16), ("gsm8k", gsm8k(), 512)):
    with open(f"{OUT}/{task}.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    edge = {"batch_size": 1, "temperature": 0.0, "top_k": 1, "max_generate_length": max_len,
            "apply_chat_template": True, "enable_thinking": False,
            "requests": [{"messages": it["messages"]} for it in items]}
    json.dump(edge, open(f"{OUT}/edgellm_{task}.json", "w"))
    print(task, len(items), "items; max_generate_length", max_len)
