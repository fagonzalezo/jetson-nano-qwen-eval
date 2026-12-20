"""Quality-check client for llama.cpp (runs inside the gc-llm container; stdlib only).
Starts llama-server on one GGUF, sends every item of a .jsonl question set through the chat endpoint
(greedy, thinking off, no prompt cache), records the rendered prompt (/apply-template) for the
prompt-parity check against Edge-LLM, writes {"responses": [...]} and stops the server."""
import argparse, json, subprocess, sys, time, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--input", required=True)
p.add_argument("--output", required=True); p.add_argument("--max-tokens", type=int, required=True)
p.add_argument("--server", default="/job/src/llama.cpp/build/bin/llama-server")
p.add_argument("--ctx", type=int, default=2560); p.add_argument("--port", type=int, default=8089)
a = p.parse_args()
URL = f"http://127.0.0.1:{a.port}"
KW = {"enable_thinking": False}

def post(path, body, timeout=600):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

log = open(a.output + ".server.log", "w")
srv = subprocess.Popen([a.server, "-m", a.model, "-ngl", "99", "-fa", "on", "-lm", "none", "-c", str(a.ctx),
                        "-np", "1", "--no-cache-prompt", "--cache-ram", "0", "--ctx-checkpoints", "0", "--no-webui", "--host", "127.0.0.1", "--port", str(a.port)],
                       stdout=log, stderr=subprocess.STDOUT)
try:
    for _ in range(300):
        try:
            if urllib.request.urlopen(URL + "/health", timeout=2).status == 200: break
        except Exception: pass
        if srv.poll() is not None: sys.exit("llama-server exited; see " + log.name)
        time.sleep(1)
    else:
        sys.exit("llama-server did not become healthy")
    items = [json.loads(l) for l in open(a.input)]
    out, t0 = [], time.time()
    for k, it in enumerate(items):
        prompt = post("/apply-template", {"messages": it["messages"], "chat_template_kwargs": KW}).get("prompt")
        r = post("/v1/chat/completions", {"messages": it["messages"], "temperature": 0.0, "top_k": 1,
                                          "max_tokens": a.max_tokens, "chat_template_kwargs": KW, "cache_prompt": False})
        ch, msg, u = r["choices"][0], r["choices"][0]["message"], r.get("usage", {})
        out.append({"id": it["id"], "output_text": msg.get("content") or "", "reasoning_content": msg.get("reasoning_content"),
                    "finish_reason": ch.get("finish_reason"), "formatted_prompt": prompt,
                    "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")})
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(items)} done, {time.time() - t0:.0f}s", flush=True)
    json.dump({"input_file": a.input, "model": a.model, "responses": out}, open(a.output, "w"), indent=1)
    print(f"wrote {len(out)} responses in {time.time() - t0:.0f}s")
finally:
    srv.terminate()
    try: srv.wait(timeout=30)
    except subprocess.TimeoutExpired: srv.kill()
