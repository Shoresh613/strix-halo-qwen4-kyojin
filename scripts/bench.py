#!/usr/bin/env python3
"""The three-prompt benchmark behind data/timeline.csv (stdlib only).  bench.py [BASE_URL] [MODEL_ID]
Uses the server's own `timings` field, so loading and prompt reading are not part of the tok/s figure."""
import json, sys, urllib.request

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8002/v1"
model = sys.argv[2] if len(sys.argv) > 2 else "Qwen4-35B-A3B-EXL3"
prompts = {
    "swedish prose": "Write a detailed explanation in Swedish of how a relational database index works. Include concrete examples, benefits and costs. Write at least 1000 words.",
    "python LRU cache": "Write a Python implementation of a least recently used cache with explanations and examples. Include error handling and several usage scenarios. Be thorough.",
    "garden plan": "Explain how to plan a small vegetable garden in Sweden, month by month. Include soil preparation, watering and crop rotation. Write at least 1000 words.",
}
tokens = ms = 0
for name, prompt in prompts.items():
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 512, "temperature": 0,
            "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        t = json.load(r)["timings"]
    tokens += t["predicted_n"]; ms += t["predicted_ms"]
    print(f"{name:18s} {t['predicted_per_second']:6.1f} tok/s")
print(f"{'weighted':18s} {1000 * tokens / ms:6.1f} tok/s")
