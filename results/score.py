"""Score the answer-quality check.  Usage: score.py <runs dir> <baseline dir> <eval dir> [--md]
Runs: <runs>/<model>__<config>__<mmlu|gsm8k>/out.json (Edge-LLM llm_inference or lcpp_eval.py format);
baseline: <baseline>/<model>__bf16__<task>.json (gamma, transformers BF16).
MMLU answer = leading letter (else "answer is X", else first standalone A-D); "compliant" = a bare letter.
GSM8K answer = number after the last "answer is", else the last number; exact numeric match with the gold.
Paired comparison with BF16 on the same items: delta, 95% CI (normal approx. of the paired difference),
and the two discordant counts (BF16 right/config wrong, BF16 wrong/config right)."""
import json, glob, math, os, re, sys

RUNS, BASE, EVAL = sys.argv[1:4]
NAMES = {"trt-int4awq-h4": "Edge-LLM INT4 AWQ + INT4 head", "trt-int4awq": "Edge-LLM INT4 AWQ, FP16 head",
         "trt-fp16": "Edge-LLM FP16", "lcpp-Q4_0_imat": "llama.cpp Q4_0 + imatrix", "lcpp-Q4_0": "llama.cpp Q4_0",
         "lcpp-Q4_K_M_imat": "llama.cpp Q4_K_M + imatrix", "lcpp-Q4_K_M": "llama.cpp Q4_K_M",
         "lcpp-F16": "llama.cpp F16", "bf16": "BF16 reference (transformers)"}
ORDER = list(NAMES)[::-1]

def load(path, items):
    d = json.load(open(path))["responses"]
    if d and "request_idx" in d[0]:          # Edge-LLM: in request order
        d = sorted(d, key=lambda r: r["request_idx"])
        return {it["id"]: {"text": r["output_text"], "prompt": r.get("formatted_complete_request"),
                           "trunc": r.get("finish_reason") == "max-length"} for it, r in zip(items, d)}
    return {r["id"]: {"text": r["output_text"], "prompt": r.get("formatted_prompt"),
                      "trunc": r.get("finish_reason") == "length"} for r in d}

def mmlu_ans(t):
    t = t.strip()
    m = re.match(r"^\W*([ABCD])\b", t) or re.search(r"answer is\W*([ABCD])\b", t) or re.search(r"\b([ABCD])\b", t)
    return m.group(1) if m else None

NUM = r"-?\d[\d,]*(?:\.\d+)?"
def gsm_ans(t):
    m = re.findall(r"answer is\D{0,12}?(" + NUM + ")", t, flags=re.I) or re.findall(NUM, t)
    if not m: return None
    try: return float(m[-1].replace(",", "").rstrip("."))
    except ValueError: return None

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

rows, outs = [], {}
for task in ("mmlu", "gsm8k"):
    items = [json.loads(l) for l in open(f"{EVAL}/{task}.jsonl")]
    files = {tuple(os.path.basename(os.path.dirname(f)).split("__")[:2]): f for f in glob.glob(f"{RUNS}/*__{task}/out.json")}
    files.update({tuple(os.path.basename(f).split("__")[:2]): f for f in glob.glob(f"{BASE}/*__bf16__{task}.json")})
    for (model, cfg), f in files.items():
        try: o = load(f, items)
        except Exception as e: print("skip", f, e, file=sys.stderr); continue
        res = {}
        for it in items:
            r = o.get(it["id"])
            if r is None: continue
            if task == "mmlu":
                a = mmlu_ans(r["text"]); ok = a == it["gold"]
                res[it["id"]] = (ok, a is None, bool(re.fullmatch(r"\W*[ABCD]\W*", r["text"].strip())), r["trunc"])
            else:
                a = gsm_ans(r["text"]); ok = a is not None and abs(a - float(it["gold"])) < 1e-6
                res[it["id"]] = (ok, a is None, True, r["trunc"])
        outs[(task, model, cfg)] = (res, o)

def prompt_parity(task, model, cfg):
    a = outs.get((task, model, cfg)); b = outs.get((task, model, "bf16"))
    if not a or not b: return ""
    same = sum(a[1][i]["prompt"] == b[1][i]["prompt"] for i in a[1] if i in b[1] and a[1][i]["prompt"] is not None)
    return f"{same}/{len(a[1])}"

for (task, model, cfg), (res, o) in sorted(outs.items(), key=lambda x: (x[0][0], x[0][1], ORDER.index(x[0][2]) if x[0][2] in ORDER else 99)):
    n = len(res); k = sum(v[0] for v in res.values()); lo, hi = wilson(k, n)
    row = {"task": task, "model": model, "config": NAMES.get(cfg, cfg), "n": n, "acc": 100 * k / n,
           "ci": f"{100 * lo:.1f}-{100 * hi:.1f}", "unparsed": sum(v[1] for v in res.values()),
           "compliant": sum(v[2] for v in res.values()), "truncated": sum(v[3] for v in res.values()),
           "prompt_same_as_bf16": prompt_parity(task, model, cfg), "delta": "", "delta_ci": "", "b_c": ""}
    base = outs.get((task, model, "bf16"))
    if base and cfg != "bf16":
        common = [i for i in res if i in base[0]]; m = len(common)
        b = sum(base[0][i][0] and not res[i][0] for i in common); c = sum(res[i][0] and not base[0][i][0] for i in common)
        d = (c - b) / m; se = math.sqrt(max(b + c - (c - b) ** 2 / m, 0)) / m
        row.update(delta=f"{100 * d:+.1f}", delta_ci=f"{100 * (d - 1.96 * se):+.1f} to {100 * (d + 1.96 * se):+.1f}", b_c=f"{b}/{c}")
    rows.append(row)

cols = ["task", "model", "config", "n", "acc", "ci", "delta", "delta_ci", "b_c", "unparsed", "compliant", "truncated", "prompt_same_as_bf16"]
if "--md" in sys.argv:
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows: print("| " + " | ".join(f"{r[c]:.1f}" if c == "acc" else str(r[c]) for c in cols) + " |")
else:
    print(",".join(cols))
    for r in rows: print(",".join(f"{r[c]:.1f}" if c == "acc" else str(r[c]) for c in cols))
# Harness check: identical outputs between the two FP16 runtimes
for task in ("mmlu", "gsm8k"):
    a, b = outs.get((task, "qwen3.5-0.8b", "trt-fp16")), outs.get((task, "qwen3.5-0.8b", "lcpp-F16"))
    if a and b:
        same = sum(a[1][i]["text"].strip() == b[1][i]["text"].strip() for i in a[1] if i in b[1])
        print(f"\nharness check {task} 0.8B: Edge-LLM FP16 and llama.cpp F16 give identical output on {same}/{len(a[1])} items", file=sys.stderr)
