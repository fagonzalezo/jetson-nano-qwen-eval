#!/usr/bin/env python3
"""Collect Jetson benchmark runs into one table.

Reads <runs>/<model>__<runtime>-<variant>__<test>/ directories written by
jetson/run_one.sh: llama-bench JSON on stdout (llama.cpp) or llm_bench
report.json (Edge-LLM), plus a tegrastats log sampled every 200 ms.
Usage: parse.py <runs-dir> [--csv out.csv]
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

TEGRA = re.compile(r"RAM (\d+)/\d+MB.*?GR3D_FREQ (\d+)%.*?tj@([\d.]+)C.*?VDD_IN (\d+)mW")


def tegrastats(path):
    """Peak RAM above the idle baseline, mean power while the GPU is busy, max tj."""
    rows = []
    try:
        for line in open(path):
            m = TEGRA.search(line)
            if m:
                rows.append(tuple(float(x) for x in m.groups()))
    except FileNotFoundError:
        return {}
    if not rows:
        return {}
    base = min(r[0] for r in rows[:4])
    busy = [r for r in rows if r[1] >= 50]
    return {
        "ram_base_mb": base,
        "ram_peak_mb": max(r[0] for r in rows),
        "ram_delta_mb": max(r[0] for r in rows) - base,
        "power_busy_w": statistics.mean(r[3] for r in busy) / 1000 if busy else None,
        "gpu_busy_samples": len(busy),
        "tj_max_c": max(r[2] for r in rows),
    }


def llama_bench(path):
    """llama-bench -o json: one entry per test; returns {test_name: (avg_ts, stddev_ts)}."""
    txt = open(path).read()
    start = txt.find("[")
    if start < 0:
        return {}
    out = {}
    for e in json.loads(txt[start:]):
        p, g, d = e.get("n_prompt", 0), e.get("n_gen", 0), e.get("n_depth", 0)
        name = f"pp{p}" if g == 0 else f"tg{g}"
        if d:
            name += f"@d{d}"
        out[name] = (e["avg_ts"], e.get("stddev_ts"))
    return out


def edgellm_bench(path):
    """llm_bench report.json (schema 2): GPU-timed prefill and per-step decode.

    Prefill tok/s = prompt tokens / mean llm_prefill time; decode tok/s =
    1000 / mean llm_generation step time. Names match llama_bench()."""
    d = json.load(open(path))
    st = d["statistics"]["invocation_gpu_ms"]
    isl = d["samples"][0]["input_token_counts"][0]
    out = {}
    pre = st.get("llm_prefill")
    gen = st.get("llm_generation")
    if d["mode"] == "fixed_round" and pre:
        out[f"pp{isl}"] = (isl / pre["mean"] * 1000, isl / pre["mean"] * 1000 * pre["stddev"] / pre["mean"])
    elif d["mode"] == "generate":
        osl = d["samples"][0]["output_token_counts"][0]
        if isl <= 512 and pre:
            out[f"pp{isl}"] = (isl / pre["mean"] * 1000, isl / pre["mean"] * 1000 * pre["stddev"] / pre["mean"])
        if gen:
            name = f"tg{osl}" + (f"@d{isl}" if isl > 512 else "")
            out[name] = (1000 / gen["mean"], 1000 / gen["mean"] * gen["stddev"] / gen["mean"])
    return out


def find_numbers(obj, path=""):
    """Flatten a JSON report into {dotted.path: number} for inspection."""
    flat = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flat.update(find_numbers(v, f"{path}.{k}" if path else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:3]):
            flat.update(find_numbers(v, f"{path}[{i}]"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        flat[path] = obj
    return flat


def main():
    runs = sys.argv[1]
    rows = []
    for d in sorted(glob.glob(os.path.join(runs, "*__*__*"))):
        label = os.path.basename(d)
        model, rtv, test = label.split("__")
        runtime, variant = rtv.split("-", 1)
        rc = open(os.path.join(d, "exit_code")).read().strip() if os.path.exists(os.path.join(d, "exit_code")) else "?"
        row = {"model": model, "runtime": runtime, "variant": variant, "test": test, "exit": rc}
        try:
            t0, t1 = (float(open(os.path.join(d, f)).read()) for f in ("t_start", "t_end"))
            row["duration_s"] = round(t1 - t0, 1)
        except (OSError, ValueError):
            pass
        row.update(tegrastats(os.path.join(d, "tegrastats.log")))
        if runtime == "lcpp" and test != "sanity" and rc == "0":
            for name, (ts, sd) in llama_bench(os.path.join(d, "stdout.txt")).items():
                row[f"tps_{name}"] = round(ts, 1)
                row[f"sd_{name}"] = round(sd, 1) if sd is not None else None
        if runtime == "trt" and rc == "0" and test != "sanity":
            rep = os.path.join(d, "report", "report.json")
            if os.path.exists(rep):
                for name, (ts, sd) in edgellm_bench(rep).items():
                    row[f"tps_{name}"] = round(ts, 1)
                    row[f"sd_{name}"] = round(sd, 1) if sd is not None else None
        rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    w = csv.DictWriter(sys.stdout, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main()
