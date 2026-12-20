"""Unquantized reference for the quality check: BF16 Hugging Face model on one GPU, one request at a time
(no padding), greedy, thinking off. Writes the same response format as lcpp_eval.py.
Usage: baseline.py <model_dir> <questions.jsonl> <max_new_tokens> <out.json>"""
import json, sys, time
import torch
from transformers import AutoTokenizer
model_dir, qfile, max_new, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
tok = AutoTokenizer.from_pretrained(model_dir)
try:
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda")
except Exception as e:
    print("AutoModelForCausalLM failed (%s); using AutoModelForImageTextToText" % type(e).__name__)
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda")
model.eval()
eos = {tok.convert_tokens_to_ids("<|im_end|>")}
g = model.generation_config.eos_token_id
eos |= set(g if isinstance(g, list) else [g] if g is not None else [])
items = [json.loads(l) for l in open(qfile)]
res, t0 = [], time.time()
for k, it in enumerate(items):
    prompt = tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    with torch.no_grad():
        o = model.generate(ids, max_new_tokens=max_new, do_sample=False, eos_token_id=sorted(eos), pad_token_id=tok.pad_token_id)
    new = o[0, ids.shape[1]:].tolist()
    stop = bool(new) and new[-1] in eos
    res.append({"id": it["id"], "output_text": tok.decode(new, skip_special_tokens=True), "formatted_prompt": prompt,
                "prompt_tokens": ids.shape[1], "completion_tokens": len(new), "finish_reason": "stop" if stop else "length"})
    if (k + 1) % 100 == 0:
        print(f"{k + 1}/{len(items)} {time.time() - t0:.0f}s", flush=True)
json.dump({"input_file": qfile, "model": model_dir, "responses": res}, open(out, "w"), indent=1)
print(f"wrote {len(res)} in {time.time() - t0:.0f}s")
