# Qwen3.5 on Jetson Orin Nano: llama.cpp vs TensorRT Edge-LLM

Speed, memory, power and answer quality of Qwen3.5 0.8B, 2B and 4B on a Jetson Orin Nano 8 GB,
run with two runtimes:

- **TensorRT Edge-LLM** v0.12.2: INT4 AWQ with an INT4 LM head, INT4 AWQ with an FP16 head, and FP16 (0.8B only).
- **llama.cpp** at commit `8f3abef`: Q4_0, Q4_K_M, and F16 (0.8B only); Q4_0 and Q4_K_M also with an importance matrix (imatrix).

This repository holds the scripts, the evaluation question sets and every raw result. Model files,
ONNX exports and TensorRT engines are not tracked. The scripts rebuild them from the pinned checkpoints.

## Results in brief

- **Speed:** with an INT4 LM head, Edge-LLM generates tokens fastest at every size: 96.5 / 56.2 / 28.1 tok/s
  for 0.8B / 2B / 4B, against 79.0 / 48.9 / 19.0 for llama.cpp Q4_K_M. On a 2,048-token prompt its prefill is
  5–20% faster than llama.cpp's fastest format (Q4_0).
- **Why:** decode is limited by memory bandwidth. Edge-LLM's INT4 head reads fewer bytes per token; it doesn't
  move them faster (see `results/bytes_per_token.csv`).
- **Quality:** llama.cpp Q4_K_M is the most accurate 4-bit format. On MMLU it matches the BF16 model at 0.8B and 4B,
  while Q4_0 and Edge-LLM INT4 lose 2–13 points. GSM8K shows no clear difference between the 4-bit formats.
- **Importance matrix:** quantizing with an imatrix from 150k tokens of generic text leaves speed and file size
  unchanged and cuts KL divergence from F16 by 20–25% (Q4_0) and 37–41% (Q4_K_M). MMLU answers match BF16's
  2–15 points more often; accuracy changes are within noise except at 0.8B (Q4_0 +8.3, Q4_K_M −6.4, see below).
- **Pick:** Q4_K_M with an imatrix for accuracy at every size. At 4B, Edge-LLM with an INT4 head if speed matters
  most (28.1 tok/s), or Q4_0 with an imatrix (24.4 tok/s, 1.4 MMLU points below BF16).

### Speed, memory and power

Decode is 128 generated tokens after a 2,048-token context. RAM is the peak above idle during the benchmarks.
Power is the board input (VDD_IN) while decoding.

| Model | Configuration | Prefill 2,048 tok (tok/s) | Decode (tok/s) | Peak RAM (GB) | Power (W) |
|---|---|---|---|---|---|
| 0.8B | Edge-LLM INT4 AWQ + INT4 head | 2241 | 96.5 | 0.81 | 16.3 |
| 0.8B | Edge-LLM INT4 AWQ, FP16 head | 2226 | 75.0 | 1.16 | 16.8 |
| 0.8B | Edge-LLM FP16 | 2170 | 51.9 | 2.00 | 18.6 |
| 0.8B | llama.cpp Q4_0 | 2129 | 91.4 | 1.16 | 16.7 |
| 0.8B | llama.cpp Q4_K_M | 1866 | 79.0 | 0.75 | 16.6 |
| 0.8B | llama.cpp F16 | 2181 | 24.1 | 2.02 | 15.7 |
| 2B | Edge-LLM INT4 AWQ + INT4 head | 1529 | 56.2 | 1.93 | 19.3 |
| 2B | Edge-LLM INT4 AWQ, FP16 head | 1522 | 41.1 | 2.60 | 19.5 |
| 2B | llama.cpp Q4_0 | 1383 | 58.2 | 1.56 | 20.4 |
| 2B | llama.cpp Q4_K_M | 1168 | 48.9 | 1.67 | 20.4 |
| 4B | Edge-LLM INT4 AWQ + INT4 head | 688 | 28.1 | 3.45 | 21.2 |
| 4B | Edge-LLM INT4 AWQ, FP16 head | 689 | 22.8 | 4.32 | 21.1 |
| 4B | llama.cpp Q4_0 | 571 | 24.4 | 3.09 | 19.5 |
| 4B | llama.cpp Q4_K_M | 482 | 19.0 | 3.28 | 19.0 |

All columns, including prefill at 128 tokens and short-context decode: `python3 results/summary.py results/runs.csv --md`.

### Answer quality

Zero-shot, greedy, thinking off. MMLU: 1,000 test questions sampled across subjects. GSM8K: 200 test problems,
step by step. BF16 is the unquantized model run with Hugging Face transformers on a server GPU.
95% intervals and per-question comparisons are in `results/quality.md`.

| Model | Configuration | MMLU % | GSM8K % |
|---|---|---|---|
| 0.8B | BF16 reference | 46.4 | 53.0 |
| 0.8B | llama.cpp Q4_K_M | 47.1 | 49.5 |
| 0.8B | llama.cpp Q4_0 | 33.3 | 49.0 |
| 0.8B | Edge-LLM INT4 AWQ + INT4 head | 36.8 | 39.0 |
| 0.8B | Edge-LLM INT4 AWQ, FP16 head | 33.7 | not run |
| 0.8B | Edge-LLM FP16 / llama.cpp F16 | 47.7 / 46.8 | not run |
| 2B | BF16 reference | 61.9 | 80.0 |
| 2B | llama.cpp Q4_K_M | 58.6 | 69.5 |
| 2B | llama.cpp Q4_0 | 55.8 | 67.5 |
| 2B | Edge-LLM INT4 AWQ + INT4 head | 53.3 | 68.0 |
| 2B | Edge-LLM INT4 AWQ, FP16 head | 56.2 | not run |
| 4B | BF16 reference | 72.5 | 87.0 |
| 4B | llama.cpp Q4_K_M | 73.0 | 84.0 |
| 4B | llama.cpp Q4_0 | 69.6 | 85.5 |
| 4B | Edge-LLM INT4 AWQ + INT4 head | 68.5 | 86.0 |
| 4B | Edge-LLM INT4 AWQ, FP16 head | 70.2 | not run |

### With and without the importance matrix

Paired on the same questions; 95% intervals in brackets. "Same as BF16" is the share of MMLU questions where the
quantized model gives the BF16 model's answer. KLD is the mean KL divergence from the F16 model's next-token
distribution on WikiText-2 test (40 × 512 tokens). Full table: `results/imatrix_compare.md`.

| Model | Format | KLD without → with | MMLU % without → with | Same as BF16 % without → with | GSM8K % without → with |
|---|---|---|---|---|---|
| 0.8B | Q4_0 | 0.119 → 0.089 | 33.3 → 41.6 (+5.9…+10.7) | 59.4 → 74.2 | 49.0 → 50.5 |
| 0.8B | Q4_K_M | 0.060 → 0.036 | 47.1 → 40.7 (−9.1…−3.7) | 74.2 → 78.7 | 49.5 → 47.0 |
| 2B | Q4_0 | 0.078 → 0.059 | 55.8 → 56.7 | 77.9 → 80.8 | 67.5 → 71.5 |
| 2B | Q4_K_M | 0.042 → 0.027 | 58.6 → 59.3 | 79.8 → 84.6 | 69.5 → 76.5 (+0.3…+13.7) |
| 4B | Q4_0 | 0.061 → 0.049 | 69.6 → 71.1 | 88.4 → 90.7 | 85.5 → 88.0 |
| 4B | Q4_K_M | 0.040 → 0.024 | 73.0 → 72.2 | 89.8 → 92.2 | 84.0 → 87.0 |

The 0.8B model answers "A" far too often (BF16: 457 of 1,000; correct 222). Plain Q4_K_M weakened that bias
(298 "A" answers) and scored above BF16 by luck; with the imatrix it follows the original more closely (602) and
loses those points. Speed with the imatrix is within 1% of the same format without it.

## Setup

| | |
|---|---|
| Board | Jetson Orin Nano 8 GB module on a Seeed reComputer J401 carrier, NVMe drive |
| OS | Seeed JetPack 7.2 image (L4T R39.2.0, Ubuntu 24.04), power mode MAXN_SUPER |
| CUDA / TensorRT | 13.2 / 10.16.2 from JetPack, mounted read-only into an Ubuntu 24.04 build container |
| Models | Qwen3.5 0.8B, 2B, 4B at the Hugging Face revisions in `models.tsv` |
| Edge-LLM | v0.12.2 (`vendor/TensorRT-Edge-LLM`); quantized and exported with torch 2.14.0+cu126 on an x86 GPU server |
| llama.cpp | `8f3abef` (`vendor/llama.cpp`); GGUFs made on an x86 host, runtime built on the Jetson for sm_87 |
| Benchmark shapes | batch 1; Edge-LLM engines with max input 2,048 and KV capacity 2,200; llama.cpp with flash attention, all layers on the GPU |

## Repository layout

| Path | What it is |
|---|---|
| `models.tsv` | Model short names, Hugging Face repos and pinned revisions |
| `homesrvr/gguf.sh` | x86 host: download checkpoints, convert to F16 GGUF, quantize to Q4_K_M and Q4_0 |
| `gamma/setup.sh`, `gamma/export.sh` | x86 GPU server: Edge-LLM INT4 AWQ quantization and ONNX export for sm_87 (`LMH4=1` for the INT4 LM head) |
| `eval/calib/` | `make_calibration.py`, which builds the imatrix calibration text, and its manifest `calibration.json` |
| `homesrvr/imatrix.sh`, `homesrvr/kld.sh` | x86 host: compute the importance matrices and the `*_imat` GGUFs; KL divergence of every 4-bit GGUF against F16 |
| `colab/q4b_h4.sh` | The 4B INT4-head export, which needs more than 24 GB of GPU memory (see step 2) |
| `gamma/baseline.sh`, `gamma/baseline.py` | BF16 reference answers with transformers |
| `eval/` | Question sets (`mmlu.jsonl`, `gsm8k.jsonl`, Edge-LLM `edgellm_*.json`, smoke subsets) and `prepare_eval.py`, which builds them |
| `jetson/` | Everything that runs on the board: container (`Dockerfile.llm`, `gcllm`, `trt-mounts.args`), build, benchmark and evaluation scripts |
| `results/runs/` | One directory per run: command, stdout/stderr, exit code, timestamps, 200 ms tegrastats log, model outputs |
| `results/baseline/` | BF16 reference outputs |
| `results/*.py` | Analysis: `parse.py` → `runs.csv`, `summary.py`, `score.py` → `quality.md`, `bytes_per_token.py` → `bytes_per_token.csv`, `compare_imatrix.py` → `imatrix_compare.md` / `.csv` |
| `logs/`, `logs-gguf.txt` | Download, conversion, imatrix and quantization logs for the GGUFs (tensor types per layer); `logs/kld/` KL-divergence runs |
| `vendor/` | llama.cpp and TensorRT-Edge-LLM as git submodules at the exact commits used |

## Reproducing

Clone with the submodules:

```bash
git clone --recurse-submodules https://github.com/fagonzalezo/jetson-nano-qwen-eval.git
```

### 1. Make the llama.cpp GGUFs (any x86 Linux host)

Build llama.cpp for the CPU in `vendor/llama.cpp/build-cpu`, create `venv-gguf` with the requirements of
`vendor/llama.cpp/convert_hf_to_gguf.py` and the `hf` CLI, then:

```bash
homesrvr/gguf.sh qwen3.5-0.8b qwen3.5-2b qwen3.5-4b     # writes models/gguf/<model>-{F16,Q4_K_M,Q4_0}.gguf
```

### 2. Make the Edge-LLM ONNX exports (x86 host with an NVIDIA GPU)

The scripts work in `~/llm-bench` on that host; copy `models.tsv` there first.

```bash
gamma/setup.sh                                         # Edge-LLM v0.12.2 Python frontend
gamma/export.sh qwen3.5-0.8b qwen3.5-2b qwen3.5-4b     # INT4 AWQ, FP16 head (+ FP16 exports for 0.8B and 2B)
LMH4=1 gamma/export.sh qwen3.5-0.8b qwen3.5-2b         # INT4 AWQ + INT4 head
```

The 4B INT4-head quantization runs out of memory on a 24 GB GPU. The published engine was exported on a 48 GB L40S
(Slurm cluster, site-specific scripts not included) with the same versions and commands as `colab/q4b_h4.sh`,
which does it on a Colab A100.
The INT4 AWQ quantizer downloads its calibration set (`abisee/cnn_dailymail`) at run time.

### 3. Prepare the Jetson

Expected layout on the board (the scripts use these paths):

```
~/gc/llm/gcllm, ~/gc/llm/trt-mounts.args          from jetson/
~/gc/runs/llm-bench/scripts/                      the rest of jetson/
~/gc/runs/llm-bench/eval/                         eval/*.jsonl and eval/edgellm_*.json
~/gc/runs/llm-bench/src/{llama.cpp,TensorRT-Edge-LLM}   the two submodules
~/gc/data/llm/gguf/, ~/gc/data/llm/onnx/          outputs of steps 1 and 2
```

`trt-mounts.args` lists the TensorRT headers and libraries from the JetPack packages that the container
mounts read-only. Then:

```bash
docker build -t gc-llm:1 -f Dockerfile.llm .                       # in jetson/
mkdir -p ~/gc/runs/llm-bench/out
~/gc/llm/gcllm build bash /job/scripts/build_all.sh               # builds Edge-LLM and llama.cpp (CUDA, sm_87)
```

### 4. Benchmark speed, memory and power (on the Jetson)

```bash
S=~/gc/runs/llm-bench/scripts
$S/bench_model.sh qwen3.5-0.8b trt int4awq int4awq-h4 fp16      # builds each engine on first use
$S/bench_model.sh qwen3.5-0.8b lcpp Q4_K_M Q4_0 F16
$S/bench_model.sh qwen3.5-2b all                                 # and so on for 2B and 4B
```

Each step runs alone (it refuses if another benchmark container is running), waits for the board to cool
below 63 °C, and records tegrastats every 200 ms. A finished step is skipped on rerun.

### 5. Evaluate answer quality

```bash
$S/run_eval_all.sh                                    # MMLU for all formats, GSM8K for Edge-LLM INT4 head and Q4_0
for m in qwen3.5-0.8b qwen3.5-2b qwen3.5-4b; do $S/eval_model.sh $m gsm8k lcpp-Q4_K_M; done
```

The BF16 reference answers come from `gamma/baseline.sh` on a server GPU.

### 6. Analyse

Copy `~/gc/runs/llm-bench/out/runs/` from the board to `results/runs/` and the BF16 outputs to `results/baseline/`, then:

```bash
cd results
python3 parse.py runs > runs.csv
python3 summary.py runs.csv --md
python3 score.py runs baseline ../eval --md > quality.md 2> quality.stderr
python3 bytes_per_token.py ../models runs.csv > bytes_per_token.csv   # needs onnx, numpy and vendor/llama.cpp/gguf-py
```

For the importance-matrix comparison (after step 7):

```bash
python3 compare_imatrix.py runs baseline ../eval runs.csv ../logs/kld --csv imatrix_compare.csv > imatrix_compare.md
```

`parse.py`, `summary.py`, `score.py` and `compare_imatrix.py` use only the Python standard library.

### 7. Importance-matrix variants (x86 host, then the Jetson)

```bash
python3 eval/calib/make_calibration.py      # ~150k-token calibration.txt; needs datasets, transformers; checks no overlap with eval/
homesrvr/imatrix.sh                         # per size: llama-imatrix on F16 (15/37/85 min on 6 threads), then Q4_0_imat and Q4_K_M_imat; copies to the Jetson
homesrvr/kld.sh                             # KL divergence vs F16 on WikiText-2 test, all 4-bit GGUFs
# on the Jetson:
jetson/run_imat_all.sh                      # speed and MMLU/GSM8K for the *_imat files, as in steps 4 and 5
```

Requantizing with the same llama.cpp commit reproduces the original GGUFs byte for byte, so the only difference
between a file and its `_imat` twin is the importance matrix.

## Caveats

- One board, one session per configuration. llama-bench repeats each test 5 times and Edge-LLM's benchmark 10 times;
  the standard deviations are in `results/runs.csv` (at most 6% of the mean, mostly under 3%).
- The importance matrices come from one generic calibration text; another mix could move results by a few points.
- KL divergence is measured on WikiText-2 (English prose) only.
- Quality covers short-answer knowledge (MMLU) and step-by-step math (GSM8K) only, zero-shot.
