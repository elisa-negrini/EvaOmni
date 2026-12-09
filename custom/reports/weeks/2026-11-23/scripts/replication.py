"""Replication vs the paper, modality ablation, constrained JSON output (2026-11-13 .. 11-17).

Reads the scored runs (output/<run>/evaluation/results.json) and writes next to this folder:
  assets/replication.csv / .html   paper Table 2 vs our greedy and sampling runs (overall)
  assets/ablation.csv / .html      one input only (audio / video / text) vs video + audio
                                   (since 2026-12-09: the deterministic E4 runs, free and JSON)
  assets/json_output.csv / .html   free output vs constrained JSON output (same prompt)
and prints the checks that stay out of the page (by level).

All 1027 questions; failed questions count 0 (4 questions of video 293 exceed the context).
Run:  <av_env python> custom/reports/weeks/2026-11-23/scripts/replication.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
OUT = CUSTOM / "output"
ASSETS = WEEK / "assets"
sys.path.insert(0, str(CUSTOM))
from score import PAPER_TABLE2, PAPER_TABLE6D  # noqa: E402

GREEDY = "qwen3omni-instr_av_greedy_full"
SAMPLE = "qwen3omni-instr_av_sample-s1234_full"
GREEDY_2048 = "qwen3omni_av_greedy_maxtok-2048"   # second greedy run, same settings but max_tokens 2048
JSON_RUN = "qwen3omni_av_greedy-json_full"
PAPER = PAPER_TABLE2["Qwen3-Omni-Instruct-30B-A3B"]
METRICS = ("Acc.", "C.G.", "B.G.")


def load(run: str) -> dict:
    return json.loads((OUT / run / "evaluation" / "results.json").read_text(encoding="utf-8"))


def overall(run: str, mode: str, level: str = "Overall") -> dict:
    return load(run)["summary"][mode][level]


def correct(run: str, mode: str = "permissive") -> dict[int, bool]:
    return {q["qa_id"]: (q["scores"].get(mode) or {}).get("Acc.") == 1 for q in load(run)["questions"]}


CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#1f2328;--muted:#6b7280;--line:#e5e7eb;--base:#f3f4f6;--hl:#fef3c7}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#e6e6e6;--muted:#9ca3af;--line:#30363d;--base:#161b22;--hl:#3d3212}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:15px}
table{border-collapse:collapse;width:100%}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted)}
td.l,th.l{text-align:left}
tr.base td{background:var(--base)} tr.hl td{background:var(--hl)}
</style></head><body><table>"""


def write(name: str, head: list[str], rows: list[list[str]], classes: list[str]):
    ASSETS.mkdir(exist_ok=True)
    with (ASSETS / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([head, *rows])
    html = [CSS, "<tr>" + "".join(f"<th class='{'l' if i == 0 else ''}'>{h}</th>" for i, h in enumerate(head)) + "</tr>"]
    for cls, r in zip(classes, rows):
        html.append(f"<tr class='{cls}'>" + "".join(
            f"<td class='{'l' if i == 0 else ''}'>{c}</td>" for i, c in enumerate(r)) + "</tr>")
    html.append("</table></body></html>")
    (ASSETS / f"{name}.html").write_text("\n".join(html), encoding="utf-8")
    print(f"\n== {name}\n" + (ASSETS / f"{name}.csv").read_text())


# 1. replication: paper vs ours, overall
f = lambda v, k: f"{v:.1f}" if k != "B.G." else f"{v:.2f}"  # noqa: E731
rows, cls = [["Paper (Table 2)", "–", *[f(PAPER["Overall"][i], k) for i, k in enumerate(METRICS)]]], ["base"]
for label, run in (("Ours, greedy", GREEDY), ("Ours, sampling (T 0.6)", SAMPLE)):
    for mode in ("strict", "permissive"):
        o = overall(run, mode)
        rows.append([label, mode, *[f(o[k], k) for k in METRICS]])
        cls.append("hl" if (run, mode) == (GREEDY, "permissive") else "")
ba = load(GREEDY)["baselines"]["always_A"]["Overall"]
rows.append(["Always answer A", "–", f"{ba['Acc.']:.1f}", "0.0", "0.00"])
cls.append("base")
write("replication", ["", "parser", "Acc. (%)", "C.G. (%)", "B.G. (%)"], rows, cls)
for lv in ("Level 1", "Level 2", "Level 3"):
    print(f"{lv}: paper {PAPER[lv]}  greedy strict "
          + ", ".join(f"{overall(GREEDY, 'strict', lv)[k]:.1f}" for k in METRICS)
          + "  permissive " + ", ".join(f"{overall(GREEDY, 'permissive', lv)[k]:.1f}" for k in METRICS))

# 2. modality ablation (updated 2026-12-09): the deterministic E4 runs, free output and constrained JSON.
# Deterministic runs give the same answers every time, so the paper's "correct in both runs" rule
# (Table 6(d)) equals the accuracy of one run.
ABL = (("Video + audio", "qwen3omni_av_greedy_full_lp", "qwen3omni_av_greedy-json_full_lp", None),
       ("Audio only", "qwen3omni_a_greedy_full_lp", "qwen3omni_a_greedy-json_full_lp", PAPER_TABLE6D["a"]),
       ("Video only", "qwen3omni_v_greedy_full_lp", "qwen3omni_v_greedy-json_full_lp", PAPER_TABLE6D["v"]),
       ("Text only", "qwen3omni_t_greedy_full_lp", "qwen3omni_t_greedy-json_full_lp", None))
rows, cls = [], []
for label, free, js, paper in ABL:
    rows.append([label, f"{overall(free, 'permissive')['Acc.']:.1f}", f"{overall(js, 'permissive')['Acc.']:.1f}",
                 "–" if paper is None else f"{paper:.1f}"])
    cls.append("base" if label.startswith("Video +") else "")
write("ablation", ["input", "Acc. free output (%)", "Acc. constrained JSON (%)", "paper, both runs (%)"], rows, cls)

# 3. free output vs constrained JSON
rows, cls = [], []
for label, run in (("Free output", GREEDY), ("Constrained JSON", JSON_RUN)):
    d = load(run)
    diag = d["diagnostics"]
    n = d["n_questions"]
    read = 100 * diag["parsing"]["strict"]["parsed"] / n
    cut = 100 * sum(v for k, v in diag["stop_causes"].items() if k in ("max_tokens_reached", "max_model_len_reached")) / n
    s, p = overall(run, "strict"), overall(run, "permissive")
    assert all(abs(s[k] - p[k]) < 0.05 for k in ("C.G.", "B.G.")), "C.G./B.G. differ between parsers"
    rows.append([label, f"{read:.1f}", f"{cut:.1f}", f(s["Acc."], "Acc."), f(p["Acc."], "Acc."),
                 f(p["C.G."], "C.G."), f(p["B.G."], "B.G.")])
    cls.append("")
# C.G. and B.G. are the same with both parsers in these two runs (checked above), so shown once
write("json_output", ["output", "readable by strict parser (%)", "cut at the token limit (%)",
                      "strict Acc. (%)", "permissive Acc. (%)", "C.G. (%)", "B.G. (%)"], rows, cls)
