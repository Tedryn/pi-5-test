# Worker delegation: Raspberry Pi 5

You (the main model on this PC) are the orchestrator. A Raspberry Pi 5 on the
local network runs one small model (roughly 2-4B parameters) that you can use
as a cheap, slow worker. The Pi model is much weaker and much slower than you.
Delegate only when it is clearly appropriate, and always check its work.

## How to call a worker

Use the helper script through your shell tool:

    python ask_pi.py "<narrow task with all needed input inside it>"

Useful options:
- `--check`          confirm the Pi is up and see which model is loaded
- `--json`           force valid JSON output (use for extraction tasks)
- `-s "<system>"`    a one-line role/format instruction
- `-n <tokens>`      cap the reply length (default 400; keep it small)
- `--stats`          show timing (use when evaluating a worker)
- pipe text in:      `cat file.txt | python ask_pi.py "Summarize in 3 bullets."`

Run `python ask_pi.py --check` once before first use. If it fails, do NOT
retry in a loop: tell me the Pi worker is unreachable and continue the task
yourself.

## What to delegate (good fits)

- Classifying or tagging a short piece of text
- Summarizing a short chunk (under ~1500 words)
- Extracting structured fields from text (use `--json`)
- Reformatting or rewriting a short piece of text
- Writing ONE small function when you give the exact signature and behavior
- Triaging a short log or command output ("which line is the error?")

## What NOT to delegate

- Anything needing more than a short context (keep the whole prompt under
  ~1500 tokens; the Pi ingests prompts slowly)
- Multi-step work, tool use, planning, or debugging across files
- Decisions or judgment calls
- Anything where a wrong answer would be costly and you cannot cheaply verify it

## How to write a good worker prompt

1. One task per call. Never a list of tasks.
2. Put ALL needed input inside the prompt. The worker sees nothing else.
3. State the exact output format ("Reply with exactly one word: bug, feature,
   or question." / "Reply with JSON: {\"name\": str, \"date\": str}").
4. Keep it short and concrete. Give one example if the format is unusual.
5. Ask for brief output. Slow generation is the main cost.

Example (good):
    python ask_pi.py --json -s "Reply with JSON only." \
      "Extract the person and the date from: 'Call Dana on March 3rd.' Keys: person, date."

Example (bad): "Refactor the project and fix the failing tests."

## Always verify

- Treat every worker reply as untrusted. Read it before using it.
- Generated code: run it or its tests before accepting it.
- JSON: parse it. If it fails once, retry once with a clearer prompt; if it
  fails again, do the task yourself.
- If the worker's answer is wrong or low quality twice in a row, stop
  delegating that kind of task and do it yourself. Tell me which kind of task
  the worker failed at.

## Constraints

- The worker handles one request at a time and is slow (about 3-5 tokens per
  second, plus time to read the prompt). Expect 10-60+ seconds per call.
  Do not spam it with many calls; batch small items into a single call only if
  the combined prompt stays short.
- Do not SSH into the Pi to change its models or settings unless I ask. Only
  use the helper script.
- Never send secrets, credentials or private files to the worker.
- Do not touch any other device on the network.
