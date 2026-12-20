#!/usr/bin/env python3
"""Pivot parse.py's CSV into one row per (model, runtime-variant).

Usage: parse.py runs > runs.csv; summary.py runs.csv [--md]
Columns: prefill tok/s at 2048 and 128 tokens, decode tok/s at 2k context and
short context, peak RAM above idle during the three benchmark tests (not the
engine build or output check), mean board power (VDD_IN) while the GPU is busy
in the decode-at-2k test, and engine build time.
"""
import collections
import csv
import sys

LABELS = {
    "trt-int4awq": "Edge-LLM INT4 AWQ (FP16 head)",
    "trt-int4awq-h4": "Edge-LLM INT4 AWQ + INT4 head",
    "trt-fp16": "Edge-LLM FP16",
    "lcpp-Q4_K_M": "llama.cpp Q4_K_M",
    "lcpp-Q4_0": "llama.cpp Q4_0",
    "lcpp-Q4_K_M_imat": "llama.cpp Q4_K_M + imatrix",
    "lcpp-Q4_0_imat": "llama.cpp Q4_0 + imatrix",
    "lcpp-F16": "llama.cpp F16",
}
ORDER = list(LABELS)
MODELS = ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b"]


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    agg = collections.defaultdict(dict)
    for r in rows:
        if r["exit"] != "0":
            continue
        a = agg[(r["model"], f'{r["runtime"]}-{r["variant"]}')]
        for c in ("tps_pp2048", "tps_pp128", "tps_tg128@d2048", "tps_tg128"):
            if r.get(c):
                a[c] = float(r[c])
        if r["test"] in ("pp2048", "tg128-d2048", "short") and r.get("ram_delta_mb"):
            a["ram"] = max(a.get("ram", 0), float(r["ram_delta_mb"]))
        if r["test"] == "tg128-d2048" and r.get("power_busy_w"):
            a["watts"] = float(r["power_busy_w"])
        if r["test"] == "build":
            a["build"] = r.get("duration_s")
    head = ["Model", "Runtime", "Prefill 2048 (tok/s)", "Prefill 128 (tok/s)",
            "Decode @2k ctx (tok/s)", "Decode short (tok/s)", "Peak RAM above idle (GB)",
            "Power decoding (W)", "Decode tok/J"]
    out = []
    for m in MODELS:
        for k in ORDER:
            a = agg.get((m, k))
            if not a:
                continue
            tj = a["tps_tg128@d2048"] / a["watts"] if a.get("watts") and a.get("tps_tg128@d2048") else None
            out.append([m, LABELS[k],
                        f'{a["tps_pp2048"]:.0f}' if "tps_pp2048" in a else "",
                        f'{a["tps_pp128"]:.0f}' if "tps_pp128" in a else "",
                        f'{a["tps_tg128@d2048"]:.1f}' if "tps_tg128@d2048" in a else "",
                        f'{a["tps_tg128"]:.1f}' if "tps_tg128" in a else "",
                        f'{a["ram"] / 1024:.2f}' if "ram" in a else "",
                        f'{a["watts"]:.1f}' if "watts" in a else "",
                        f"{tj:.2f}" if tj else ""])
    if "--md" in sys.argv:
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for o in out:
            print("| " + " | ".join(o) + " |")
    else:
        w = csv.writer(sys.stdout)
        w.writerow(head)
        w.writerows(out)


if __name__ == "__main__":
    main()
