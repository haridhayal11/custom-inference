"""Speed test for any OpenAI-compatible server that returns llama.cpp-style timings.

client.py <url> <label> <tokens> [temperatures] [seeds]
"""
import json
import os
import pathlib
import sys
import urllib.request


def ask(url, content, max_tokens, temperature, seed, effort="low"):
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "reasoning_effort": effort,
        "cache_prompt": False,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ.get("API_KEY", ""),
    }
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), headers)
    return json.load(urllib.request.urlopen(request, timeout=300))


def report(label, name, ms, tokens, steps, note=""):
    print(f"{label} {name:15s} {tokens / ms * 1e3:6.1f} t/s  tok/step {tokens / steps:5.2f}  "
          f"ms/step {ms / steps:6.2f}{note}", flush=True)


def main():
    url, label, max_tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
    temperatures = [float(t) for t in (sys.argv[4] if len(sys.argv) > 4 else "1.0").split(",")]
    seeds = [int(s) for s in (sys.argv[5] if len(sys.argv) > 5 else "42").split(",")]
    prompts = json.load(open(pathlib.Path(__file__).parent / "prompts.json"))

    ask(url, "Say hi.", 32, 1.0, 1)  # warm up
    for temperature in temperatures:
        total_ms = total_tokens = total_steps = 0
        for prompt in prompts:
            ms = tokens = steps = 0
            for seed in seeds:
                t = ask(url, prompt["content"], max_tokens, temperature, seed)["timings"]
                ms += t["predicted_ms"]
                tokens += t["predicted_n"]
                steps += t["predicted_n"] - t.get("draft_n_accepted", 0)
            report(label, f"T={temperature} {prompt['id']}", ms, tokens, steps)
            total_ms += ms
            total_tokens += tokens
            total_steps += steps
        report(label, f"T={temperature} TOTAL", total_ms, total_tokens, total_steps, f"  ({len(seeds)} seeds)")


if __name__ == "__main__":
    main()
