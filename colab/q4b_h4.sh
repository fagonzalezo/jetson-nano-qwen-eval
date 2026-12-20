#!/bin/bash
# On a Colab A100 VM (user-approved exception, 2026-12-19): Qwen3.5-4B INT4 AWQ with
# INT4 LM head (NVIDIA's benchmark recipe), exported to ONNX for Jetson Orin.
# Same versions as the gamma exports: Edge-LLM v0.12.2, torch 2.14.0+cu126, pinned checkpoint.
set -euo pipefail
export JE_ARROW_MALLOC_CONF=background_thread:false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/content/hf PYTHONUNBUFFERED=1
cd /content
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q uv
[ -d TensorRT-Edge-LLM ] || git clone -q --branch v0.12.2 --depth 1 https://github.com/NVIDIA/TensorRT-Edge-LLM.git
[ -d venv ] || uv venv -q -p 3.12 venv
. venv/bin/activate
uv pip install -q torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install -q -e "./TensorRT-Edge-LLM[quantize,onnx]"
python -c "import torch, modelopt; print('torch', torch.__version__, torch.cuda.get_device_name(0), '| modelopt', modelopt.__version__)"
python -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])" \
  Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a ckpt > download.log 2>&1
t0=$(date +%s)
trtedge quantize llm --model-dir ckpt --output-dir quant --quantization int4_awq --lm-head-quantization int4_awq > quantize.log 2>&1 \
  || { echo QUANTIZE_FAILED; tail -20 quantize.log; exit 1; }
t1=$(date +%s)
trtedge export quant onnx/qwen3.5-4b-int4awq-h4 --externalize-weights int4_ffn --target-sm 87 --skip-visual > export.log 2>&1 \
  || { echo EXPORT_FAILED; tail -20 export.log; exit 1; }
echo "quantize $((t1-t0))s export $(( $(date +%s)-t1 ))s; $(grep -o 'Loaded [0-9]* tensors, skipped [0-9]*' export.log | sort -u | tr '\n' ' ')"
python -c "
import json,struct,glob,collections
c=collections.Counter()
for f in glob.glob('quant/*.safetensors'):
    fh=open(f,'rb'); h=json.loads(fh.read(struct.unpack('<Q',fh.read(8))[0]))
    for k in h:
        if k!='__metadata__': p=k.split('.'); c['.'.join(p[:2]) if p[0]=='model' else p[0]]+=1
print('quant tensors by prefix:', dict(c))"
grep -m1 -i 'cuda_ext\|falling back' quantize.log || true
tar cf q4b-h4.tar -C onnx qwen3.5-4b-int4awq-h4
tar rf q4b-h4.tar quantize.log export.log
du -sh onnx/qwen3.5-4b-int4awq-h4 q4b-h4.tar
echo ALL_OK
