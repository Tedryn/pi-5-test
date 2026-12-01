#!/usr/bin/env python3
"""bench.py - Pi 5 model benchmark runner. Runs on your PC. Python standard library only.

What it does, in order:
  1. Preflight: checks SSH, prompts, launcher scripts; uploads + self-tests telemetry.sh
  2. Records a hardware baseline (baseline.json)
  3. For each model: starts it (timing the load), sends the 4 test prompts one at a time
     while telemetry.sh logs temperature/CPU/RAM on the Pi, saves every response,
     waits 30 s between tests and ~3 min between models
  4. Appends one line per test to results/results.jsonl (success OR failure, with the
     exact error). Re-running skips tests that already succeeded, so it can resume.

It talks to llama-server directly (it does NOT use ask_pi.py), reads all files as UTF-8,
never retries a 4xx error, and stops after 2 failures in a row.

Examples:
  python bench.py --smoke              # 1 short prompt per model; checks everything works
  python bench.py --only qwen35-4b-q4km --tests test1_sysadmin   # one test, one model
  python bench.py                      # the full benchmark (resumes automatically)
  python bench.py --no-ssh --only qwen35-4b-q4km   # model already running; no telemetry
"""
import argparse
import ast
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# =========================== CONFIG: edit these ===========================
PI_HOST = "pi@10.0.0.32"
PI_URL = "http://10.0.0.32:8080/v1"
REMOTE_DIR = "/home/pi/pi5-model-benchmark"   # created on the Pi
SETUP_DIR = "/home/pi/setup"                  # where your run-*.sh launchers live

# (alias, launcher script). The alias MUST equal the model id llama-server reports
# at /v1/models (your launchers already do this).
MODELS = [
    ("qwen35-0.8b-bf16", "run-qwen35-0.8b-bf16.sh"),
    ("qwen35-2b-q8",     "run-qwen35-2b-q8.sh"),
    ("gemma4-e2b-iq4xs", "run-gemma4-e2b-iq4xs.sh"),
    ("qwen35-4b-q4km",   "run-qwen35-4b-q4km.sh"),
]
TESTS = ["test1_sysadmin", "test2_python_temp", "test3_data_analysis", "test4_home_automation"]
MAXTOK = {"test1_sysadmin": 700, "test2_python_temp": 850,
          "test3_data_analysis": 650, "test4_home_automation": 900}

TEMPERATURE = 0.2          # same for every model
SEED = 42
DISABLE_THINKING = True    # gemma4-e2b-iq4xs burns its token budget on thinking; set per-model if others need it
# NOTE: currently applied to ALL models; make it a per-alias dict if you want thinking kept for e.g. qwen35-4b
TELEMETRY_INTERVAL = 5     # seconds
TEST_GAP_S = 30            # idle time between tests
MODEL_GAP_S = 180          # idle time between models
EXTEND_S = 120             # extra wait if still warm
MAX_EXTENSIONS = 5
TEMP_TOLERANCE_C = 3.5     # "recovered" = within this many C of the idle baseline
MAX_CONSECUTIVE_FAILURES = 2
REQUEST_TIMEOUT_S = 1200
SMOKE_PROMPT = "Explain in a few sentences what a Linux CPU temperature reading represents."
SMOKE_MAXTOK = 100
# ==========================================================================

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts"
OUT = HERE / "results"
USE_SSH = True
BASE = PI_URL.rsplit("/v1", 1)[0]
SSH_BASE = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", PI_HOST]


# ------------------------------- utilities --------------------------------
def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def die(msg):
    log("FATAL: " + msg)
    sys.exit(1)


def ssh_script(script, timeout=90):
    """Run a bash script on the Pi by feeding it to `bash -s` on stdin.
    (No shell-quoting problems on Windows, and `pkill -f` can't kill its own shell.)"""
    if not USE_SSH:
        return 0, "", ""
    try:
        p = subprocess.run(SSH_BASE + ["bash", "-s"],
                           input=script.replace("\r\n", "\n").encode("utf-8"),
                           capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "", "ssh timed out"
    return (p.returncode, p.stdout.decode("utf-8", "replace").strip(),
            p.stderr.decode("utf-8", "replace").strip())


def http(url, payload=None, timeout=30):
    """Returns (status_code, body_text). Never raises. status 0 = could not connect."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:            # must come before URLError
        return e.code, e.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return 0, f"{type(e).__name__}: {e}"


def server_state():
    """(ready, [model ids]). 'ready' uses /health, which stays 503 while the model loads."""
    code, _ = http(BASE + "/health", timeout=5)
    if code != 200:
        return False, []
    c, b = http(PI_URL + "/models", timeout=5)
    try:
        return True, [m["id"] for m in json.loads(b)["data"]]
    except Exception:
        return True, []


def pi_temp():
    rc, out, _ = ssh_script("vcgencmd measure_temp")
    m = re.search(r"([\d.]+)", out)
    return float(m.group(1)) if m else None


def pi_load1():
    rc, out, _ = ssh_script("cut -d' ' -f1 /proc/loadavg")
    try:
        return float(out)
    except ValueError:
        return None


def load_records(path):
    recs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return recs


def latest_by_key(recs):
    d = {}
    for r in recs:
        d[(r["model"], r["test"])] = r
    return d


def append_record(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# ------------------------------- preflight --------------------------------
BASELINE_SCRIPT = r"""
echo "pi_model=$(tr -d '\0' </proc/device-tree/model 2>/dev/null)"
echo "os=$(. /etc/os-release; echo $PRETTY_NAME)"
echo "kernel=$(uname -r)"
echo "cpu=$(lscpu | awk -F: '/Model name/{gsub(/^ +/,"",$2); print $2; exit}')"
echo "cpu_cores=$(nproc)"
echo "cpu_max_mhz=$(lscpu | awk -F: '/CPU max MHz/{gsub(/ /,"",$2); print $2; exit}')"
echo "ram_total_mb=$(awk '/^MemTotal/{print int($2/1024)}' /proc/meminfo)"
echo "ram_avail_mb=$(awk '/^MemAvailable/{print int($2/1024)}' /proc/meminfo)"
echo "ram_used_pct=$(awk '/^MemTotal/{t=$2} /^MemAvailable/{a=$2} END{printf "%.1f",(1-a/t)*100}' /proc/meminfo)"
echo "swap_total_mb=$(awk '/^SwapTotal/{print int($2/1024)}' /proc/meminfo)"
echo "swap_used_mb=$(awk '/^SwapTotal/{t=$2} /^SwapFree/{f=$2} END{print int((t-f)/1024)}' /proc/meminfo)"
echo "temp_c=$(vcgencmd measure_temp 2>/dev/null | grep -oE '[0-9]+\.?[0-9]*')"
echo "throttled=$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)"
echo "load1=$(cut -d' ' -f1 /proc/loadavg)"
echo "disk=$(df -h / | awk 'NR==2{print $4" free of "$2}')"
"""


def preflight(args):
    log("=== preflight ===")
    for t in TESTS:
        if not (PROMPTS / f"{t}.txt").exists():
            die(f"missing prompt file {PROMPTS / (t + '.txt')}")
    if not (HERE / "telemetry.sh").exists():
        die("telemetry.sh must sit next to bench.py")
    if not USE_SSH:
        log("--no-ssh: skipping SSH checks, baseline and telemetry")
        return {}

    rc, out, err = ssh_script("echo ok")
    if out != "ok":
        die(f"cannot SSH to {PI_HOST} without a password prompt (rc={rc}, {err[:200]}). "
            "Test it by typing: ssh " + PI_HOST)
    log("ssh: ok")

    check = "; ".join(f"test -f {SETUP_DIR}/{s} || echo MISSING {s}" for _, s in MODELS)
    rc, out, _ = ssh_script(check)
    if "MISSING" in out:
        die("launcher script(s) not found on the Pi: " + out.replace("\n", ", "))
    log("launcher scripts: all found")

    # Upload telemetry.sh (always the copy next to bench.py - removes the old path confusion)
    data = (HERE / "telemetry.sh").read_bytes().replace(b"\r\n", b"\n")
    p = subprocess.run(SSH_BASE + [f"mkdir -p {REMOTE_DIR}/telemetry && cat > {REMOTE_DIR}/telemetry.sh "
                                   f"&& chmod +x {REMOTE_DIR}/telemetry.sh"],
                       input=data, capture_output=True)
    if p.returncode != 0:
        die("could not upload telemetry.sh: " + p.stderr.decode("utf-8", "replace")[:300])

    rc, out, _ = ssh_script(f"timeout 8 bash {REMOTE_DIR}/telemetry.sh /tmp/pi5bench_selftest.csv 5; "
                            f"tail -n 1 /tmp/pi5bench_selftest.csv")
    fields = out.split(",")
    if len(fields) < 10 or not re.match(r"^\d+(\.\d+)?$", fields[2] if len(fields) > 2 else ""):
        die(f"telemetry self-test failed. Last line was: {out!r}")
    log(f"telemetry self-test: ok ({out})")

    bpath = OUT / "baseline.json"
    if bpath.exists() and not args.rebaseline:
        return json.loads(bpath.read_text(encoding="utf-8"))
    rc, out, _ = ssh_script(BASELINE_SCRIPT)
    base = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            base[k.strip()] = v.strip()
    base["collected_at"] = datetime.now(timezone.utc).isoformat()
    bpath.write_text(json.dumps(base, indent=2), encoding="utf-8")
    log(f"baseline saved: {base.get('pi_model')} | {base.get('os')} | temp {base.get('temp_c')} C")
    return base


# ------------------------------ model control -----------------------------
def stop_server():
    ssh_script("pkill -f llama-server || true; sleep 3")


def ensure_model(alias, launcher):
    """Returns a dict {load_s, warmup_s, already_running} or None on failure."""
    ready, ids = server_state()
    if ready and alias in ids:
        log(f"{alias}: server already running it (load time not measured)")
        info = {"model": alias, "load_s": None, "already_running": True}
    else:
        if not USE_SSH:
            log(f"ERROR: --no-ssh given but the server is serving {ids or 'nothing'}, not {alias}")
            return None
        log(f"{alias}: stopping any running server, then starting {launcher}")
        stop_server()
        time.sleep(3)
        t0 = time.time()
        rc, out, err = ssh_script(f"setsid nohup bash {SETUP_DIR}/{launcher} </dev/null >/dev/null 2>&1 & echo started")
        if "started" not in out:
            log(f"ERROR: could not launch {launcher}: {err[:200]}")
            return None
        while True:
            ready, ids = server_state()
            if ready and alias in ids:
                break
            if time.time() - t0 > 600:
                log(f"ERROR: {alias} not ready after 600 s (model ids seen: {ids})")
                return None
            time.sleep(3)
        info = {"model": alias, "load_s": round(time.time() - t0, 1), "already_running": False}
        log(f"{alias}: ready, load time {info['load_s']} s")

    # Warm-up request (not scored) so the first real test is not slowed by lazy loading
    t0 = time.time()
    code, body = http(PI_URL + "/chat/completions",
                      {"model": alias, "messages": [{"role": "user", "content": "Say OK."}],
                       "max_tokens": 8, "stream": False}, timeout=300)
    info["warmup_s"] = round(time.time() - t0, 1)
    info["warmup_http"] = code
    if code != 200:
        log(f"ERROR: warm-up request failed: HTTP {code}: {body[:500]}")
        return None
    info["utc"] = datetime.now(timezone.utc).isoformat()
    append_record(OUT / "loads.jsonl", info)
    return info


def wait_cooldown(base_temp, first_wait):
    if not USE_SSH:
        time.sleep(min(first_wait, 5))
        return
    log(f"cooling down for {first_wait} s ...")
    time.sleep(first_wait)
    for i in range(MAX_EXTENSIONS + 1):
        t, load = pi_temp(), pi_load1()
        ok = (t is not None and base_temp is not None and t <= base_temp + TEMP_TOLERANCE_C
              and load is not None and load < 0.5)
        log(f"  recovery check: temp={t} C (baseline {base_temp}), load1={load} -> {'recovered' if ok else 'still warm'}")
        if ok:
            return
        if i < MAX_EXTENSIONS:
            log(f"  extending recovery by {EXTEND_S} s")
            time.sleep(EXTEND_S)
    log("  WARNING: still not back to baseline after all extensions; continuing (flagged in log)")


# ------------------------------- telemetry --------------------------------
def start_telemetry(alias, tname):
    rc, out, err = ssh_script(
        f"mkdir -p {REMOTE_DIR}/telemetry; "
        f"setsid nohup bash {REMOTE_DIR}/telemetry.sh {REMOTE_DIR}/telemetry/{alias}__{tname}.csv "
        f"{TELEMETRY_INTERVAL} </dev/null >/dev/null 2>&1 & echo started")
    return "started" in out


def stop_telemetry():
    ssh_script("pkill -f telemetry.sh || true")


def fetch_telemetry(alias, tname):
    rc, out, _ = ssh_script(f"cat {REMOTE_DIR}/telemetry/{alias}__{tname}.csv")
    (OUT / "telemetry").mkdir(parents=True, exist_ok=True)
    dest = OUT / "telemetry" / f"{alias}__{tname}.csv"
    dest.write_text(out + "\n", encoding="utf-8")
    return dest.name if out.count("\n") >= 1 else None


# ----------------------------- static checks ------------------------------
def code_blocks(text):
    return re.findall(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", text, flags=re.S)


def static_checks(tname, text):
    """Cheap objective checks. SYNTAX ONLY - nothing the model wrote is ever executed."""
    out = {}
    blocks = code_blocks(text)
    py = [c for l, c in blocks if l.lower() in ("python", "py", "python3")]
    sh = [c for l, c in blocks if l.lower() in ("bash", "sh", "shell")]
    if tname == "test2_python_temp":
        out["python_blocks"] = len(py)
        if py:
            try:
                ast.parse(py[0])
                out["python_parses"] = True
            except SyntaxError as e:
                out["python_parses"] = False
                out["python_error"] = f"{e.msg} (line {e.lineno})"
    if tname in ("test1_sysadmin", "test4_home_automation"):
        out["bash_blocks"] = len(sh)
        if sh and USE_SSH:
            good = 0
            for code in sh:  # `bash -n` parses only, never runs
                p = subprocess.run(SSH_BASE + ["bash", "-n"], input=code.replace("\r\n", "\n").encode("utf-8"),
                                   capture_output=True)
                good += (p.returncode == 0)
            out["bash_syntax_ok"] = f"{good}/{len(sh)}"
    if tname == "test3_data_analysis":
        out["mentions_61"] = "61" in text
        out["mentions_80"] = "80" in text
        out["mentions_0935"] = bool(re.search(r"\b0?9:35\b", text))
    return out


# -------------------------------- one test --------------------------------
def run_one(alias, tname, prompt, maxtok, results_path, pre_delay, with_telemetry):
    payload = {"model": alias, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": maxtok, "temperature": TEMPERATURE, "seed": SEED, "stream": False}
    if DISABLE_THINKING:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    rec = {"model": alias, "test": tname, "utc": datetime.now(timezone.utc).isoformat(),
           "max_tokens": maxtok}
    tel_ok = False
    t_tel = time.time()
    if with_telemetry and USE_SSH:
        tel_ok = start_telemetry(alias, tname)
        t_tel = time.time()
        time.sleep(pre_delay)

    t0 = time.time()
    rec["pre_delay_s"] = round(t0 - t_tel, 2)
    code, body = 0, ""
    for attempt in range(3):
        code, body = http(PI_URL + "/chat/completions", payload, timeout=REQUEST_TIMEOUT_S)
        if code == 503:   # still loading: the only thing worth retrying
            log("  server says 503 (loading); waiting 10 s")
            time.sleep(10)
            continue
        break
    wall = time.time() - t0
    rec["wall_s"] = round(wall, 1)

    if with_telemetry and USE_SSH:
        time.sleep(TELEMETRY_INTERVAL + 1)   # trailing sample
        stop_telemetry()
        rec["telemetry_file"] = fetch_telemetry(alias, tname) if tel_ok else None

    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    (OUT / "responses").mkdir(parents=True, exist_ok=True)
    raw_path = OUT / "raw" / f"{alias}__{tname}.json"
    raw_path.write_text(body, encoding="utf-8")

    if code != 200:
        rec.update(status="failed", error=f"HTTP {code}: {body[:800]}")
        append_record(results_path, rec)
        return rec

    try:
        r = json.loads(body)
        choice = r["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        finish = choice.get("finish_reason")
        usage, timings = r.get("usage", {}), r.get("timings", {})
    except Exception as e:
        rec.update(status="failed", error=f"unparseable response ({type(e).__name__}: {e}): {body[:400]}")
        append_record(results_path, rec)
        return rec

    clean = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    rec.update(
        finish_reason=finish, truncated=(finish == "length"),
        prompt_tokens=usage.get("prompt_tokens", timings.get("prompt_n")),
        output_tokens=usage.get("completion_tokens", timings.get("predicted_n")),
        prompt_tps=timings.get("prompt_per_second"),
        gen_tps=timings.get("predicted_per_second"),
        reasoning_chars=len(reasoning), response_chars=len(clean))
    if not clean:
        rec.update(status="failed",
                   error=f"empty content (finish={finish}, reasoning chars={len(reasoning)}). "
                         "The token budget may have been spent on thinking.")
    else:
        rec["status"] = "ok"
        (OUT / "responses" / f"{alias}__{tname}.md").write_text(clean + "\n", encoding="utf-8")
        rec["checks"] = static_checks(tname, clean)
    append_record(results_path, rec)
    return rec


def describe(rec):
    if rec["status"] != "ok":
        return f"FAILED: {rec['error'][:300]}"
    f = lambda v, fmt: "n/a" if v is None else format(v, fmt)
    return (f"ok in {rec['wall_s']} s | {rec.get('output_tokens')} tokens out | "
            f"gen {f(rec.get('gen_tps'), '.1f')} tok/s | prompt {f(rec.get('prompt_tps'), '.1f')} tok/s"
            + (" | TRUNCATED at max_tokens" if rec.get("truncated") else ""))


# --------------------------------- main -----------------------------------
def main():
    global USE_SSH, PI_URL, BASE, OUT
    ap = argparse.ArgumentParser(description="Pi 5 model benchmark runner")
    ap.add_argument("--smoke", action="store_true", help="one short ~100-token prompt per model, to verify everything works")
    ap.add_argument("--only", nargs="*", help="model alias(es) to run (default: all four)")
    ap.add_argument("--tests", nargs="*", help="test name(s) to run (default: all four)")
    ap.add_argument("--force", action="store_true", help="re-run tests even if they already succeeded")
    ap.add_argument("--no-ssh", action="store_true", help="model already running; skip telemetry/baseline/model switching")
    ap.add_argument("--rebaseline", action="store_true")
    ap.add_argument("--url", default=PI_URL)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--test-gap", type=int, default=TEST_GAP_S)
    ap.add_argument("--model-gap", type=int, default=None)
    a = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    USE_SSH = not a.no_ssh
    PI_URL = a.url.rstrip("/")
    BASE = PI_URL.rsplit("/v1", 1)[0]
    OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    model_gap = a.model_gap if a.model_gap is not None else (60 if a.smoke else MODEL_GAP_S)

    models = [(m, s) for m, s in MODELS if not a.only or m in a.only]
    if not models:
        die(f"--only matched nothing. Known aliases: {[m for m, _ in MODELS]}")
    tests = [t for t in TESTS if not a.tests or t in a.tests]

    base = preflight(a)
    base_temp = float(base["temp_c"]) if base.get("temp_c") else None
    results_path = OUT / ("smoke.jsonl" if a.smoke else "results.jsonl")
    done = latest_by_key(load_records(results_path))
    run_start = time.time()
    consecutive_fail = 0
    log(f"=== {'SMOKE TEST' if a.smoke else 'BENCHMARK'}: {len(models)} model(s), results -> {results_path} ===")

    for mi, (alias, launcher) in enumerate(models):
        todo = ["smoke"] if a.smoke else tests
        if not a.force:
            todo = [t for t in todo if done.get((alias, t), {}).get("status") != "ok"]
        if not todo:
            log(f"{alias}: nothing to do (all selected tests already succeeded; use --force to redo)")
            continue

        log(f"===== {alias}: {len(todo)} test(s) to run =====")
        info = ensure_model(alias, launcher)
        if info is None:
            for t in todo:   # failures are recorded, never silently skipped
                append_record(results_path, {"model": alias, "test": t, "status": "failed",
                                             "utc": datetime.now(timezone.utc).isoformat(),
                                             "error": "model failed to start or warm-up request failed (see run.log)"})
            continue

        for ti, tname in enumerate(todo):
            if tname == "smoke":
                prompt, maxtok = SMOKE_PROMPT, SMOKE_MAXTOK
            else:
                prompt = (PROMPTS / f"{tname}.txt").read_text(encoding="utf-8")
                maxtok = MAXTOK[tname]
            log(f"--- {alias} / {tname} ---")
            rec = run_one(alias, tname, prompt, maxtok, results_path,
                          pre_delay=TELEMETRY_INTERVAL + 1, with_telemetry=not a.smoke)
            log("  " + describe(rec))
            consecutive_fail = 0 if rec["status"] == "ok" else consecutive_fail + 1
            if consecutive_fail >= MAX_CONSECUTIVE_FAILURES:
                log(f"STOPPING: {consecutive_fail} failures in a row. Last error above and in "
                    f"{results_path.name}. Fix that first, then re-run (finished tests are kept).")
                if USE_SSH:
                    stop_telemetry()
                sys.exit(2)
            if ti < len(todo) - 1:
                log(f"  idle {a.test_gap} s")
                time.sleep(a.test_gap)

        if mi < len(models) - 1:
            if USE_SSH:
                stop_server()
            wait_cooldown(base_temp, model_gap)

    if USE_SSH:
        stop_server()
    final = latest_by_key(load_records(results_path))
    ok = sum(1 for (m, _), r in final.items() if r["status"] == "ok" and m in [x for x, _ in models])
    bad = sum(1 for (m, _), r in final.items() if r["status"] != "ok" and m in [x for x, _ in models])
    log(f"=== DONE in {(time.time() - run_start) / 60:.1f} min: {ok} ok, {bad} failed ===")
    if not a.smoke:
        log("Next: python report.py")


if __name__ == "__main__":
    main()
