"""Build the generic calibration text for llama.cpp's importance matrix (llama-imatrix).

Mix (shares of Qwen3.5 tokens; fixed seed):
  40% chat   HuggingFaceH4/ultrachat_200k, train_sft: whole conversations rendered with the Qwen3.5 chat
             template, thinking off (the way the evaluation prompts the models)
  40% wiki   Salesforce/wikitext, wikitext-2-raw-v1, train: whole articles (llama.cpp's classic calibration text)
  10% code   C++ and Python source files of vendor/llama.cpp
  10% multi  wikimedia/wikipedia 20231101 in es, fr, de, zh: article openings
Nothing comes from MMLU or GSM8K. Any document sharing a 13-word sequence with the 1,200 evaluated
questions (eval/mmlu.jsonl, eval/gsm8k.jsonl) is dropped. Documents are shuffled and joined with blank lines.

Usage: make_calibration.py <tokenizer dir> <repo root> <out dir> [total tokens, default 150000]
Writes <out>/calibration.txt and <out>/calibration.json (token counts, dropped documents, dataset revisions).
Run llama-imatrix on it with --parse-special so the chat template's special tokens are read as such."""
import glob, json, os, random, re, sys
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoTokenizer

TOK_DIR, ROOT, OUT = sys.argv[1:4]
TOTAL = int(sys.argv[4]) if len(sys.argv) > 4 else 150_000
SHARE = {"chat": 0.40, "wiki": 0.40, "code": 0.10, "multi": 0.10}
SEED = 0
tok = AutoTokenizer.from_pretrained(TOK_DIR)
ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
rng = random.Random(SEED)

# 13-word shingles of the evaluated questions (question text + choices)
words = lambda s: re.findall(r"\w+", s.lower())
def shingles(s, n=13):
    w = words(s); return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
EVAL = set()
for task in ("mmlu", "gsm8k"):
    for line in open(f"{ROOT}/eval/{task}.jsonl"):
        for m in json.loads(line)["messages"]:
            if m["role"] == "user": EVAL |= shingles(m["content"])
dropped = {k: 0 for k in SHARE}

def take(name, docs, cap_tokens=None):
    """Add documents from an iterator until the source's token budget is met."""
    budget, got, out = int(TOTAL * SHARE[name]), 0, []
    for d in docs:
        if got >= budget: break
        if cap_tokens:                                   # long documents: keep the opening only
            ids = tok(d, add_special_tokens=False)["input_ids"]
            if len(ids) > cap_tokens: d = tok.decode(ids[:cap_tokens])
        if shingles(d) & EVAL: dropped[name] += 1; continue
        n = ntok(d); out.append(d); got += n
    return out, got

def chat_docs():
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    for i in rng.sample(range(len(ds)), len(ds)):
        msgs = [{"role": m["role"], "content": m["content"]} for m in ds[i]["messages"]]
        yield tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)

def wiki_docs():
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    arts, cur = [], []
    for line in ds["text"]:
        if re.match(r"^ = [^=].* = \n$", line) and cur: arts.append("".join(cur).strip()); cur = []
        cur.append(line)
    arts.append("".join(cur).strip())
    rng.shuffle(arts)
    yield from (a for a in arts if len(a) > 500)

def code_docs():
    files = sorted(glob.glob(f"{ROOT}/vendor/llama.cpp/src/*.cpp") + glob.glob(f"{ROOT}/vendor/llama.cpp/gguf-py/gguf/*.py"))
    rng.shuffle(files)
    yield from (open(f, encoding="utf-8").read() for f in files)

def multi_docs():
    its = [iter(load_dataset("wikimedia/wikipedia", f"20231101.{l}", split="train", streaming=True)) for l in ("es", "fr", "de", "zh")]
    while True:
        for it in its:
            yield next(it)["text"]

parts, stats = [], {}
for name, gen, cap in (("chat", chat_docs(), None), ("wiki", wiki_docs(), 2000), ("code", code_docs(), 1500), ("multi", multi_docs(), 600)):
    docs, n = take(name, gen, cap)
    parts += docs; stats[name] = {"documents": len(docs), "tokens": n, "dropped_for_overlap": dropped[name]}
    print(name, stats[name], flush=True)
rng.shuffle(parts)
text = "\n\n".join(parts)
os.makedirs(OUT, exist_ok=True)
open(f"{OUT}/calibration.txt", "w", encoding="utf-8").write(text)
api = HfApi()
revs = {r: api.dataset_info(r).sha for r in ("HuggingFaceH4/ultrachat_200k", "Salesforce/wikitext", "wikimedia/wikipedia")}
json.dump({"seed": SEED, "target_tokens": TOTAL, "total_tokens": ntok(text), "sources": stats,
           "dataset_revisions": revs, "tokenizer": TOK_DIR}, open(f"{OUT}/calibration.json", "w"), indent=1)
print("total tokens", ntok(text))
