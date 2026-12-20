#!/usr/bin/env python3
"""Weight bytes read per generated token, split into LM head and the rest.

Decode is memory-bound: each new token reads every weight once, except the
embedding table, which is only looked up one row at a time. So
bytes/token ~= all weights the forward pass reads, and the effective
bandwidth a runtime reaches = decode tok/s x bytes/token.

Edge-LLM exports: ONNX initializers (lm_head included, embedding excluded:
it lives in embedding.safetensors) + external_int4_ffn_weights.safetensors.
llama.cpp GGUFs: all tensors. Qwen3.5 ties the embedding to the LM head, so
token_embd.weight (stored as Q6_K) is what the output matmul reads.

KV cache and recurrent state reads are not counted (tens of MB at 2k context).

Needs onnx + numpy; gguf-py comes from vendor/llama.cpp.
Usage: bytes_per_token.py ../models runs.csv > bytes_per_token.csv
"""
import csv, os, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'vendor', 'llama.cpp', 'gguf-py'))
import onnx  # noqa: E402
from onnx import TensorProto  # noqa: E402
from gguf import GGUFReader  # noqa: E402

DT = {TensorProto.FLOAT16: 2, TensorProto.FLOAT: 4, TensorProto.INT8: 1, TensorProto.UINT8: 1,
      TensorProto.INT4: 0.5, TensorProto.UINT4: 0.5, TensorProto.BFLOAT16: 2,
      TensorProto.INT32: 4, TensorProto.INT64: 8}


def onnx_bytes(d):
    m = onnx.load(os.path.join(d, 'model.onnx'), load_external_data=False)
    head = rest = 0
    for t in m.graph.initializer:
        ext = {e.key: e.value for e in t.external_data}
        n = 1
        for s in t.dims:
            n *= s
        b = int(ext['length']) if 'length' in ext else int(n * DT.get(t.data_type, 0))
        if 'embed' in t.name.lower() and 'lm_head' not in t.name.lower():
            continue
        if 'lm_head' in t.name.lower():
            head += b
        else:
            rest += b
    ffn = os.path.join(d, 'external_int4_ffn_weights.safetensors')
    if os.path.exists(ffn):
        rest += os.path.getsize(ffn)
    return head, rest


def gguf_bytes(f):
    r = GGUFReader(f)
    names = {t.name for t in r.tensors}
    tied = 'output.weight' not in names
    head = rest = 0
    for t in r.tensors:
        b = int(t.n_bytes)
        if t.name == 'output.weight' or (tied and t.name == 'token_embd.weight'):
            head += b
        elif t.name == 'token_embd.weight':
            continue
        else:
            rest += b
    return head, rest


def main(models, runs_csv):
    decode = {}
    for r in csv.DictReader(open(runs_csv)):
        if r['test'] == 'tg128-d2048' and r['tps_tg128@d2048']:
            decode[(r['model'], r['runtime'], r['variant'])] = float(r['tps_tg128@d2048'])
    w = csv.writer(sys.stdout)
    w.writerow(['model', 'runtime', 'variant', 'head_mb', 'rest_mb', 'total_mb', 'decode_tps', 'eff_gbps'])
    rows = []
    for d in sorted(os.listdir(os.path.join(models, 'onnx'))):
        model, variant = d.rsplit('-', 1) if d.endswith('fp16') else d.split('-int4')
        variant = 'fp16' if d.endswith('fp16') else 'int4' + variant
        model = model if not d.endswith('fp16') else d[:-len('-fp16')]
        rows.append((model, 'trt', variant, *onnx_bytes(os.path.join(models, 'onnx', d, 'llm'))))
    for f in sorted(os.listdir(os.path.join(models, 'gguf'))):
        model, variant = f[:-len('.gguf')].rsplit('-', 1)
        rows.append((model, 'lcpp', variant, *gguf_bytes(os.path.join(models, 'gguf', f))))
    for model, rt, variant, head, rest in rows:
        tps = decode.get((model, rt, variant))
        tot = head + rest
        w.writerow([model, rt, variant, round(head / 1e6, 1), round(rest / 1e6, 1), round(tot / 1e6, 1),
                    tps if tps else '', round(tps * tot / 1e9, 1) if tps else ''])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
