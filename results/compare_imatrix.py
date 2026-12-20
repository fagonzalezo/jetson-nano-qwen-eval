#!/usr/bin/env python3
"""llama.cpp Q4_0 and Q4_K_M with and without an importance matrix (imatrix), side by side.

Usage: compare_imatrix.py <runs dir> <baseline dir> <eval dir> <runs.csv> <kld logs dir> [--csv out.csv]
Prints markdown tables; --csv also writes one long table (model, format, metric, without, with, change, ci_low, ci_high).
- Accuracy: the same questions answered by both GGUFs, compared question by question (paired); 95% interval of the
  difference by the normal approximation, as in score.py. Answer parsing is the same as score.py's.
- Agreement with BF16: share of questions where the GGUF gives the same final answer (letter or number) as the
  unquantized BF16 model, paired the same way. Unlike accuracy it does not reward an error that happens to land on the
  right answer: at 0.8B, MMLU accuracy moves mostly with how strongly a model favours answer A.
- Speed: prefill of 2,048 tokens and decode at 2k context from runs.csv (tok/s); change in %.
- KL divergence from the F16 model (homesrvr/kld.sh logs): mean KLD, top-token agreement with F16, perplexity."""
import csv, json, math, os, re, sys

RUNS, BASE, EVAL, RUNS_CSV, KLD = sys.argv[1:6]
MODELS = ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b"]
FORMATS = ["Q4_0", "Q4_K_M"]

def mmlu_ans(t):  # same as score.py
    t = t.strip()
    m = re.match(r"^\W*([ABCD])\b", t) or re.search(r"answer is\W*([ABCD])\b", t) or re.search(r"\b([ABCD])\b", t)
    return m.group(1) if m else None
NUM = r"-?\d[\d,]*(?:\.\d+)?"
def gsm_ans(t):  # same as score.py
    m = re.findall(r"answer is\D{0,12}?(" + NUM + ")", t, flags=re.I) or re.findall(NUM, t)
    if not m: return None
    try: return float(m[-1].replace(",", "").rstrip("."))
    except ValueError: return None

def answers(f, task):
    if not os.path.exists(f): return None
    return {r["id"]: (mmlu_ans if task == "mmlu" else gsm_ans)(r["output_text"]) for r in json.load(open(f))["responses"]}

def same(a, g):
    return a is not None and g is not None and (a == g if isinstance(a, str) else abs(a - float(g)) < 1e-6)

def paired(a, b):
    """a, b: {id: bool} on the same questions -> rate a, rate b, difference b - a and its 95% interval (points)."""
    ids = [i for i in a if i in b]; n = len(ids)
    gain = sum(b[i] and not a[i] for i in ids); loss = sum(a[i] and not b[i] for i in ids)
    d = (gain - loss) / n; se = math.sqrt(max(gain + loss - (gain - loss) ** 2 / n, 0)) / n
    return (round(100 * sum(a[i] for i in ids) / n, 1), round(100 * sum(b[i] for i in ids) / n, 1), round(100 * d, 1),
            round(100 * (d - 1.96 * se), 1), round(100 * (d + 1.96 * se), 1))

rows = []
def add(model, fmt, metric, without, with_, change, lo="", hi=""):
    rows.append({"model": model, "format": fmt, "metric": metric, "without": without, "with": with_,
                 "change": change, "ci_low": lo, "ci_high": hi})

for task in ("mmlu", "gsm8k"):
    gold = {json.loads(l)["id"]: json.loads(l)["gold"] for l in open(f"{EVAL}/{task}.jsonl")}
    for m in MODELS:
        for f in FORMATS:
            a = answers(f"{RUNS}/{m}__lcpp-{f}__{task}/out.json", task)
            b = answers(f"{RUNS}/{m}__lcpp-{f}_imat__{task}/out.json", task)
            ref = answers(f"{BASE}/{m}__bf16__{task}.json", task)
            if not a or not b: continue
            add(m, f, f"{task} accuracy %", *paired({i: same(v, gold[i]) for i, v in a.items()},
                                                    {i: same(v, gold[i]) for i, v in b.items()}))
            if ref:
                add(m, f, f"{task} same answer as BF16 %", *paired({i: same(v, ref.get(i)) for i, v in a.items()},
                                                                   {i: same(v, ref.get(i)) for i, v in b.items()}))

speed = {}
for r in csv.DictReader(open(RUNS_CSV)):
    if r["runtime"] != "lcpp" or r["exit"] != "0": continue
    for c in ("tps_pp2048", "tps_tg128@d2048"):
        if r.get(c): speed[(r["model"], r["variant"], c)] = float(r[c])
for m in MODELS:
    for f in FORMATS:
        for c, name in (("tps_pp2048", "prefill 2048 tok/s"), ("tps_tg128@d2048", "decode @2k tok/s")):
            a, b = speed.get((m, f, c)), speed.get((m, f + "_imat", c))
            if a and b: add(m, f, name, a, b, round(100 * (b / a - 1), 1))

def kld(model, v):
    p = f"{KLD}/{model}-{v}.log"
    if not os.path.exists(p): return None
    t = open(p, encoding="utf-8", errors="replace").read(); out = {}
    for key, pat in (("kld", r"Mean    KLD:\s+([\d.]+) ±\s+([\d.]+)"), ("top", r"Same top p:\s+([\d.]+) ±\s+([\d.]+)"),
                     ("ppl", r"Mean PPL\(Q\)\s+:\s+([\d.]+) ±\s+([\d.]+)"), ("ppl_base", r"Mean PPL\(base\)\s+:\s+([\d.]+)")):
        x = re.search(pat, t)
        if x: out[key] = float(x.group(1)); out[key + "_unc"] = float(x.group(2)) if x.lastindex > 1 else None
    return out if "kld" in out else None
for m in MODELS:
    for f in FORMATS:
        a, b = kld(m, f), kld(m, f + "_imat")
        if not (a and b): continue
        add(m, f, "mean KLD vs F16", a["kld"], b["kld"], round(100 * (b["kld"] / a["kld"] - 1), 1))
        add(m, f, "same top token as F16 %", a["top"], b["top"], round(b["top"] - a["top"], 2))
        add(m, f, "perplexity (F16 = %.3f)" % a["ppl_base"], a["ppl"], b["ppl"], round(100 * (b["ppl"] / a["ppl"] - 1), 2))

print("| Model | Format | Metric | Without imatrix | With imatrix | Change | 95% interval |\n|---|---|---|---|---|---|---|")
for r in rows:
    ci = f'{r["ci_low"]:+} to {r["ci_high"]:+}' if r["ci_low"] != "" else ""
    unit = " pts" if "%" in r["metric"] and "tok/s" not in r["metric"] else " %"
    print(f'| {r["model"]} | {r["format"]} | {r["metric"]} | {r["without"]} | {r["with"]} | {r["change"]:+}{unit} | {ci} |')
if "--csv" in sys.argv:
    with open(sys.argv[sys.argv.index("--csv") + 1], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["model"]); w.writeheader(); w.writerows(rows)
