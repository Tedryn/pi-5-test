#!/usr/bin/env python3
"""ask_pi.py - send one narrow task to a small model running on the Raspberry Pi 5.

Talks to llama-server's OpenAI-compatible API using only the Python standard
library (no pip installs). Run this on the MAIN PC; the 27B calls it as a tool.

Setup (once, on the PC):
    export PI5_URL="http://<pi5-ip>:8080/v1"      # or edit DEFAULT_URL below
Whichever run-*.sh launcher is running on the Pi decides which model answers.

Examples:
    python ask_pi.py --check
    python ask_pi.py "Classify as bug/feature/question: 'app crashes on login'"
    python ask_pi.py -s "Reply with JSON only." --json "Extract name and date: ..."
    cat notes.txt | python ask_pi.py "Summarize in 3 bullet points."
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://PI5_IP:8080/v1"  # <-- edit, or set PI5_URL


def die(msg, code=1):
    print(f"ask_pi error: {msg}", file=sys.stderr)
    sys.exit(code)


def request(url, payload=None, timeout=300, api_key=None):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        body = resp.read()
        # Parse JSON manually: email.message headers may carry raw non-ASCII bytes,
        # and email.policy's surrogate-sanitizer recurses unboundedly on them (Python 3.14).
        return json.loads(body.decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        # Print the FULL response body; it usually explains the failure.
        print(f"HTTP {e.code} from Pi: {body}", file=sys.stderr)
        die(f"HTTP {e.code} from Pi (see full body above).")
    except urllib.error.URLError as e:
        die(f"cannot reach the Pi at {url} ({e.reason}). Is a run-*.sh model "
            f"running on the Pi, and is PI5_URL correct?")
    except TimeoutError:
        die(f"timed out after {timeout}s. The Pi is slow (~3-5 tokens/sec): "
            f"use a shorter prompt, lower --max-tokens, or raise --timeout.")


def main():
    # Force UTF-8 on stdin so piped text never crashes on non-ASCII bytes (Windows cp1252).
    sys.stdin.reconfigure(encoding="utf-8") if hasattr(sys.stdin, "reconfigure") else None
    p = argparse.ArgumentParser(description="Send one narrow task to the Pi 5 worker model.")
    p.add_argument("prompt", nargs="?", help="The task. If omitted, read from stdin.")
    p.add_argument("-s", "--system", default="You are a precise worker. Do exactly the task "
                   "given. Be brief. No preamble.", help="System prompt.")
    p.add_argument("-n", "--max-tokens", type=int, default=400,
                   help="Max tokens to generate (default 400; the Pi is slow).")
    p.add_argument("-t", "--temperature", type=float, default=0.2)
    p.add_argument("--json", nargs="?", const="", default=None, metavar="FILE",
                   help="Save full JSON response to FILE (or stdout if omitted).")
    p.add_argument("--timeout", type=int, default=300, help="Seconds to wait (default 300).")
    p.add_argument("--url", default=os.environ.get("PI5_URL", DEFAULT_URL))
    p.add_argument("--model", default=os.environ.get("PI5_MODEL", "any"),
                   help="Model id. llama-server serves one model, so this is mostly ignored.")
    p.add_argument("--check", action="store_true", help="Check the Pi is reachable and list the loaded model.")
    p.add_argument("--stats", action="store_true", help="Print timing/tokens-per-second to stderr.")
    a = p.parse_args()

    url = a.url.rstrip("/")
    key = os.environ.get("PI5_API_KEY")
    if "PI5_IP" in url:
        die("set PI5_URL (e.g. export PI5_URL=http://192.168.1.60:8080/v1) or edit DEFAULT_URL.")

    if a.check:
        r = request(url + "/models", timeout=15, api_key=key)
        ids = [m.get("id") for m in r.get("data", [])]
        print("Pi 5 is reachable. Loaded model(s):", ", ".join(map(str, ids)) or "unknown")
        return

    prompt = a.prompt or ""
    if not sys.stdin.isatty():
        piped = sys.stdin.read()
        if piped.strip():
            prompt = f"{prompt}\n\n---\n{piped}" if prompt else piped
    if not prompt.strip():
        die("no prompt given (pass it as an argument or pipe it from stdin).")

    # Rough guard: long prompts are very slow to ingest on a Pi 5.
    approx_tokens = len(prompt) // 4
    if approx_tokens > 3000:
        die(f"prompt is ~{approx_tokens} tokens; too big for a Pi worker. Split it into smaller pieces.")

    payload = {
        "model": a.model,
        "messages": [
            {"role": "system", "content": a.system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": a.max_tokens,
        "temperature": a.temperature,
        "stream": False,
    }

    t0 = time.time()
    r = request(url + "/chat/completions", payload, timeout=a.timeout, api_key=key)
    dt = time.time() - t0

    try:
        text = r["choices"][0]["message"].get("content") or ""
        finish = r.get("choices", [{}])[0].get("finish_reason")
    except (KeyError, IndexError):
        die(f"unexpected response: {json.dumps(r)[:500]}")

    # Strip any leaked reasoning block from the output.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

    if finish == "length":
        print("[ask_pi warning: reply was cut off by --max-tokens; it may be incomplete]",
              file=sys.stderr)
    if a.stats:
        u = r.get("usage", {})
        out = u.get("completion_tokens", 0)
        print(f"[{dt:.1f}s total, {u.get('prompt_tokens', '?')} prompt tok, {out} output tok, "
              f"{out / dt:.1f} tok/s overall]", file=sys.stderr)

    if a.json is not None:
        out_json = json.dumps(r, indent=2)
        if a.json:
            with open(a.json, "w", encoding="utf-8") as f:
                f.write(out_json)
        else:
            print(out_json)
        # text to stdout too (for the answer itself)
    print(text)


if __name__ == "__main__":
    main()
