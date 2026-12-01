#!/usr/bin/env python3
"""report.py - builds graphs, CSVs and FINAL_REPORT.md from the results/ folder.

Needs matplotlib:  pip install matplotlib
Safe to run any time (also on partial results). It never invents data: anything that
was not measured is written as "unavailable" and graphs just skip it.

Scores: after running bench.py, a scores_template.csv is written. Fill in (or have a
model fill in) the 1-10 scores, save it as results/scores.csv, then run report.py again.
"""
import csv
import json
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
GRAPHS = OUT / "graphs"
GRAPHS.mkdir(parents=True, exist_ok=True)
CATS = ["accuracy", "completeness", "reasoning", "usefulness", "code_quality"]
NA = "unavailable"


def read_jsonl(p):
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def fmt(v, nd=1, unit=""):
    return NA if v is None else f"{v:.{nd}f}{unit}"


# ------------------------------- load data --------------------------------
results = {}
for r in read_jsonl(OUT / "results.jsonl"):
    results[(r["model"], r["test"])] = r          # latest record wins
if not results:
    sys.exit(f"No results found in {OUT / 'results.jsonl'}. Run bench.py first.")

models, tests = [], sorted({t for _, t in results})
for m, _ in results:
    if m not in models:
        models.append(m)
loads = {}
for r in read_jsonl(OUT / "loads.jsonl"):
    loads[r["model"]] = r                          # latest per model
baseline = json.loads((OUT / "baseline.json").read_text(encoding="utf-8")) if (OUT / "baseline.json").exists() else {}
base_temp = num(baseline.get("temp_c"))


def read_telemetry(fname):
    rows = []
    p = OUT / "telemetry" / fname
    if not fname or not p.exists():
        return rows
    with open(p, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            e = num(row.get("epoch"))
            if e is None:
                continue
            rows.append({"epoch": e, "temp": num(row.get("temp_c")), "freq": num(row.get("cpu_freq_mhz")),
                         "cpu": num(row.get("cpu_pct")), "ram": num(row.get("ram_pct")),
                         "avail": num(row.get("ram_avail_mb")), "swap": num(row.get("swap_used_mb")),
                         "throttled": row.get("throttled", "NA")})
    return rows


tel = {}      # (model,test) -> {"rows":[...], "ws":, "we":}
for (m, t), r in results.items():
    if r.get("status") != "ok" or not r.get("telemetry_file"):
        continue
    rows = read_telemetry(r["telemetry_file"])
    if not rows:
        continue
    ws = rows[0]["epoch"] + (r.get("pre_delay_s") or 0)     # approx: first sample ~ telemetry start
    we = ws + (r.get("wall_s") or 0)
    inside = [x for x in rows if ws - 0.5 <= x["epoch"] <= we + 0.5]
    tel[(m, t)] = {"rows": rows, "ws": ws, "we": we, "inside": inside}


def tstats(inside):
    g = lambda k: [x[k] for x in inside if x[k] is not None]
    return {"n": len(inside), "avg_temp": mean(g("temp")), "max_temp": max(g("temp"), default=None),
            "avg_cpu": mean(g("cpu")), "max_cpu": max(g("cpu"), default=None),
            "avg_ram": mean(g("ram")), "max_ram": max(g("ram"), default=None),
            "avg_freq": mean(g("freq"))}


# --------------------------- raw telemetry csv ----------------------------
with open(OUT / "telemetry_all.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "test", "epoch", "temp_c", "cpu_freq_mhz", "cpu_pct", "ram_pct",
                "ram_avail_mb", "swap_used_mb", "throttled", "during_inference"])
    for (m, t), d in sorted(tel.items()):
        ins = {id(x) for x in d["inside"]}
        for x in d["rows"]:
            w.writerow([m, t, x["epoch"], x["temp"], x["freq"], x["cpu"], x["ram"],
                        x["avail"], x["swap"], x["throttled"], id(x) in ins])

# ------------------------------ per-model stats ---------------------------
perf = {}
for m in models:
    ok = [results[(m, t)] for t in tests if (m, t) in results and results[(m, t)].get("status") == "ok"]
    allr = [results[(m, t)] for t in tests if (m, t) in results]
    inside = [x for t in tests if (m, t) in tel for x in tel[(m, t)]["inside"]]
    s = tstats(inside)
    walls = [r["wall_s"] for r in ok]
    perf[m] = {
        "tests_ok": len(ok), "tests_total": len(allr),
        "load_s": (loads.get(m) or {}).get("load_s"),
        "warmup_s": (loads.get(m) or {}).get("warmup_s"),
        "total_s": sum(walls) if walls else None,
        "avg_resp": mean(walls), "fast": min(walls, default=None), "slow": max(walls, default=None),
        "avg_gen_tps": mean([r.get("gen_tps") for r in ok]),
        "avg_pp_tps": mean([r.get("prompt_tps") for r in ok]),
        "temp_rise": (s["max_temp"] - base_temp) if (s["max_temp"] is not None and base_temp is not None) else None,
        "truncated": sum(1 for r in ok if r.get("truncated")),
        **s,
    }

with open(OUT / "performance_summary.csv", "w", encoding="utf-8", newline="") as f:
    cols = ["model", "tests_ok", "tests_total", "load_s", "warmup_s", "total_s", "avg_resp", "fast", "slow",
            "avg_gen_tps", "avg_pp_tps", "avg_temp", "max_temp", "temp_rise", "avg_cpu", "max_cpu",
            "avg_ram", "max_ram", "avg_freq", "n", "truncated"]
    w = csv.writer(f)
    w.writerow(cols)
    for m in models:
        w.writerow([m] + [("" if perf[m].get(c) is None else perf[m].get(c)) for c in cols[1:]])

# ---------------------------------- scores --------------------------------
scores_path = OUT / "scores.csv"
scores = {}
if scores_path.exists():
    with open(scores_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vals = [num(row.get(c)) for c in CATS]
            vals = [v for v in vals if v is not None]
            if vals:
                scores[(row["model"], row["test"])] = {"mean": sum(vals) / len(vals), "row": row}
with open(OUT / "scores_template.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "test"] + CATS + ["notes"])
    for (m, t), r in sorted(results.items()):
        if r.get("status") == "ok":
            w.writerow([m, t] + [""] * (len(CATS) + 1))
model_score = {m: mean([scores[(m, t)]["mean"] for t in tests if (m, t) in scores]) for m in models}

# ---------------------------------- graphs --------------------------------
PAL = plt.get_cmap("tab10")
MCOL = {m: PAL(i) for i, m in enumerate(models)}
made = []


def save(fig, name):
    fig.tight_layout()
    fig.savefig(GRAPHS / name, dpi=130)
    plt.close(fig)
    made.append(name)


def timeseries(key, ylabel, title, fname, hline=None):
    ms = [m for m in models if any((m, t) in tel for t in tests)]
    if not ms:
        return
    fig, axes = plt.subplots(len(ms), 1, figsize=(11, 2.9 * len(ms) + 0.8), sharey=True, squeeze=False)
    for ax, m in zip(axes[:, 0], ms):
        keys = [(m, t) for t in tests if (m, t) in tel]
        t0 = min(tel[k]["rows"][0]["epoch"] for k in keys)
        for i, k in enumerate(keys):
            d = tel[k]
            pts = [((x["epoch"] - t0) / 60, x[key]) for x in d["rows"] if x[key] is not None]
            if pts:
                ax.plot(*zip(*pts), marker=".", color=PAL(i), label=k[1])
            ax.axvspan((d["ws"] - t0) / 60, (d["we"] - t0) / 60, color=PAL(i), alpha=0.12)
        if hline is not None:
            ax.axhline(hline, ls="--", color="gray", lw=1, label="idle baseline")
        ax.set_title(f"{m}  (shaded = request in flight)", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.margins(y=0.3)
        ax.legend(fontsize=7, ncol=5, loc="upper left")
    axes[-1, 0].set_xlabel("minutes since this model's first test (Pi clock; gaps = idle time, not recorded)")
    fig.suptitle(title)
    save(fig, fname)


timeseries("temp", "CPU temp (C)", "Pi CPU temperature over time", "01_cpu_temp_over_time.png", base_temp)
timeseries("cpu", "CPU utilisation (%)", "Pi CPU utilisation over time", "02_cpu_util_over_time.png")
timeseries("ram", "RAM used (%)", "Pi RAM utilisation over time", "03_ram_util_over_time.png")


def bars(vals, ylabel, title, fname, extra=None, extra_label=None):
    ms = [m for m in models if vals.get(m) is not None]
    if not ms:
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(range(len(ms)), [vals[m] for m in ms], color=[MCOL[m] for m in ms])
    if extra:
        ax.scatter(range(len(ms)), [extra.get(m) for m in ms], color="black", zorder=3, label=extra_label)
        ax.legend()
    for i, m in enumerate(ms):
        ax.text(i, vals[m], f"{vals[m]:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(ms)))
    ax.set_xticklabels(ms, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    save(fig, fname)


bars({m: perf[m]["avg_temp"] for m in models}, "C", "Average CPU temperature during inference",
     "04_avg_temp_by_model.png", {m: perf[m]["max_temp"] for m in models}, "max temp")
bars({m: perf[m]["avg_resp"] for m in models}, "seconds", "Average response time (successful tests)",
     "05_avg_response_time_by_model.png")
if any(v is not None for v in model_score.values()):
    bars(model_score, "score (1-10)", "Overall benchmark score", "06_overall_score_by_model.png")
    ms = [m for m in models if any((m, t) in scores for t in tests)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    wdt = 0.8 / len(ms)
    for i, m in enumerate(ms):
        ax.bar(np.arange(len(tests)) + i * wdt,
               [scores[(m, t)]["mean"] if (m, t) in scores else 0 for t in tests], wdt, label=m, color=MCOL[m])
    ax.set_xticks(np.arange(len(tests)) + wdt * (len(ms) - 1) / 2)
    ax.set_xticklabels(tests, fontsize=8)
    ax.set_ylabel("score (1-10)")
    ax.set_ylim(0, 10)
    ax.set_title("Task scores by model (0 = not scored / failed)")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "07_task_scores_by_model.png")

# --------------------------------- markdown -------------------------------
L = []
A = L.append
A("# Raspberry Pi 5 - Small Model Benchmark Report")
A(f"\n_Generated {datetime.now():%Y-%m-%d %H:%M} from `{OUT.name}/`_\n")
A("## Hardware and OS (Pi)\n")
for k in ["pi_model", "os", "kernel", "cpu", "cpu_cores", "cpu_max_mhz", "ram_total_mb", "disk",
          "temp_c", "ram_used_pct", "swap_used_mb", "throttled", "load1"]:
    A(f"- **{k}**: {baseline.get(k, NA) or NA}")
A("\n## Models tested\n")
A("| Model | Tests passed | Load time | First-request warm-up |\n|---|---|---|---|")
for m in models:
    p = perf[m]
    A(f"| {m} | {p['tests_ok']}/{p['tests_total']} | {fmt(p['load_s'], 1, ' s')} | {fmt(p['warmup_s'], 1, ' s')} |")
A("\n(Load time is `unavailable` when the model was already running before the benchmark started.)")
A("\n## Methodology\n")
A("- Same four prompts, same settings (temperature 0.2, seed 42, no system prompt) for every model, one model at a time.")
A("- Telemetry on the Pi every ~5 s (`temp`, `cpu %`, `RAM %`, `freq`, `throttle flags`). "
  "Statistics only use samples taken while the request was in flight (window estimated from request start and duration, "
  "accurate to about 1 s).")
A("- Speeds (`tok/s`) come from llama-server's own timings, not from wall-clock.")
A("- 30 s idle between tests, ~3 min between models (extended until temperature returned near baseline).")
A("- Hardware performance and answer quality are measured separately.")
A("\n## Performance comparison\n")
A("| Model | Total time | Avg resp | Fastest | Slowest | Gen tok/s | Prompt tok/s | Avg temp | Max temp | Rise vs idle | Avg CPU | Max CPU | Avg RAM | Max RAM |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for m in models:
    p = perf[m]
    A(f"| {m} | {fmt(p['total_s'], 0, ' s')} | {fmt(p['avg_resp'], 0, ' s')} | {fmt(p['fast'], 0, ' s')} | {fmt(p['slow'], 0, ' s')} | "
      f"{fmt(p['avg_gen_tps'])} | {fmt(p['avg_pp_tps'])} | {fmt(p['avg_temp'], 1, ' C')} | {fmt(p['max_temp'], 1, ' C')} | "
      f"{fmt(p['temp_rise'], 1, ' C')} | {fmt(p['avg_cpu'], 0, '%')} | {fmt(p['max_cpu'], 0, '%')} | "
      f"{fmt(p['avg_ram'], 0, '%')} | {fmt(p['max_ram'], 0, '%')} |")
thr = sorted({x["throttled"] for d in tel.values() for x in d["inside"] if x["throttled"] not in ("NA", "0x0", "")})
A(f"\nThrottle/under-voltage flags seen during inference: {', '.join(thr) if thr else 'none (0x0) or unavailable'}.")
A("\n## Graphs\n")
titles = {"01": "CPU temperature over time", "02": "CPU utilisation over time", "03": "RAM utilisation over time",
          "04": "Average CPU temperature by model", "05": "Average response time by model",
          "06": "Overall score by model", "07": "Task scores by model"}
for n in made:
    A(f"### {titles.get(n[:2], n)}\n\n![{n}](graphs/{n})\n")
if not any(n.startswith(("06", "07")) for n in made):
    A("_Score graphs not generated: no `scores.csv` yet._\n")

A("## Individual test results\n")
A("| Model | Test | Status | Time | Tokens out | Gen tok/s | Truncated | Static checks (syntax only, nothing was run) |")
A("|---|---|---|---|---|---|---|---|")
for (m, t), r in sorted(results.items()):
    chk = "; ".join(f"{k}={v}" for k, v in (r.get("checks") or {}).items()) or "-"
    A(f"| {m} | {t} | {r['status']} | {fmt(num(r.get('wall_s')), 0, ' s')} | {r.get('output_tokens', NA)} | "
      f"{fmt(num(r.get('gen_tps')))} | {'yes' if r.get('truncated') else 'no'} | {chk} |")
bad = [(k, r) for k, r in sorted(results.items()) if r["status"] != "ok"]
if bad:
    A("\n### Failures (exact errors)\n")
    for (m, t), r in bad:
        A(f"- **{m} / {t}**: `{(r.get('error') or '')[:400]}`")
A("\nFull responses: `responses/<model>__<test>.md`. Raw API replies: `raw/`.")

A("\n## Quality scores\n")
if scores:
    A("Scores are 1-10 per category (accuracy, completeness, reasoning, usefulness, code quality where applicable); "
      "a task score is the mean of its categories. These are judgements, not test results.\n")
    A("| Model | " + " | ".join(tests) + " | Overall |\n|---|" + "---|" * (len(tests) + 1))
    for m in models:
        cells = [fmt(scores[(m, t)]["mean"]) if (m, t) in scores else NA for t in tests]
        A(f"| {m} | " + " | ".join(cells) + f" | {fmt(model_score[m], 2)} |")
    A("\n### Best model per task\n")
    for t in tests:
        c = [(scores[(m, t)]["mean"], m) for m in models if (m, t) in scores]
        if c:
            A(f"- **{t}**: {max(c)[1]} ({max(c)[0]:.1f})")
    fastest = min(((perf[m]["avg_resp"], m) for m in models if perf[m]["avg_resp"] is not None), default=None)
    A("\n### Speed vs quality\n")
    A("| Model | Overall score | Avg response time | Gen tok/s |\n|---|---|---|---|")
    for m in models:
        A(f"| {m} | {fmt(model_score[m], 2)} | {fmt(perf[m]['avg_resp'], 0, ' s')} | {fmt(perf[m]['avg_gen_tps'])} |")
    if fastest:
        A(f"\nFastest on average: **{fastest[1]}**. The fastest model is not automatically the best one - compare the columns above.")
else:
    A("_No `scores.csv` yet. Fill in `scores_template.csv`, save it as `results/scores.csv`, and run report.py again._")

A("\n## Strengths, weaknesses, unexpected findings, recommendations\n")
A("_Write these after reading the saved responses and the scores above. Claims here should be separated into "
  "(a) measured by this benchmark and (b) your judgement._")
(OUT / "FINAL_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"Wrote {OUT / 'FINAL_REPORT.md'}")
print(f"Graphs ({len(made)}): {', '.join(made) or 'none'}")
print("Also: performance_summary.csv, telemetry_all.csv, scores_template.csv")
