#!/bin/bash
# Export host setup on gamma: Edge-LLM v0.12.2 Python frontend (quantize + onnx extras).
# torch 2.14.0 is the version Edge-LLM pins; cu126 build because gamma's driver is 550 (CUDA 12.4).
set -euo pipefail
B=~/llm-bench; UV=~/.local/bin/uv
mkdir -p $B && cd $B
[ -d TensorRT-Edge-LLM ] || git clone -q --branch v0.12.2 --depth 1 https://github.com/NVIDIA/TensorRT-Edge-LLM.git
[ -d venv-edgellm ] || $UV venv -q -p 3.12 venv-edgellm
. venv-edgellm/bin/activate
$UV pip install -q torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
$UV pip install -q -e "./TensorRT-Edge-LLM[quantize,onnx]"
python -c "import torch, modelopt, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| modelopt', modelopt.__version__, '| transformers', transformers.__version__)"
trtedge --version 2>&1 | tail -1
echo SETUP_OK
