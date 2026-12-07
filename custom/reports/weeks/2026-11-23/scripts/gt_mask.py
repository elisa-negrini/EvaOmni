"""Masking the annotated (GT) evidence: audio (2026-11-18) and video frames (2026-11-23).

Reads the scored runs (output/<run>/evaluation/results.json) of custom/run_audiomask.sh and
custom/run_videomask.sh and the baseline qwen3omni_av_greedy_maxtok-2048 (the masking runs are
"otherwise as" this run), and writes next to this folder:
  assets/gt_mask_audio.csv / .html   one row per condition, audio masking
  assets/gt_mask_video.csv / .html   one row per condition, video masking
  assets/gt_mask_levels.csv / .html  Acc. by level, audio and video (difference from the baseline)
and prints the checks that stay out of the page (r1 vs r2, accuracy by level).

All 1027 questions, parser permissive. Masked / random rows: mean of the two repeats (r1, r2).
Columns
  Acc., C.G., B.G.   paper's metrics x 100
  vs random          Acc. of the GT-masked run minus the random run with the same fill and repeat,
                     mean of the two repeats, on the questions where the random mask fits
                     (7 audio / 4 video questions excluded); exact McNemar test on the questions
                     that change outcome, the weaker p of the two repeats:
                     * p < 0.05, ** p < 0.01, *** p < 0.001, n.s. = not significant.

Run:  <av_env python> custom/reports/weeks/2026-11-23/scripts/gt_mask.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
OUT = CUSTOM / "output"
ASSETS = WEEK / "assets"
BASE = "qwen3omni_av_greedy_maxtok-2048"
MODE = "permissive"
METRICS = ("Acc.", "C.G.", "B.G.")
MODALITIES = {
    "audio": {"prefix": "maskev", "rand": "maskrand", "mask_key": "audio_mask",
              "fills": [("silence", "silence"), ("noise", "noise")], "what": "GT audio"},
    "video": {"prefix": "vmaskev", "rand": "vmaskrand", "mask_key": "video_mask",
              "fills": [("black", "black frames"), ("noise", "noise frames")], "what": "GT frames"},
}

sys.path.insert(0, str(CUSTOM))
from runinfo import load_outputs  # noqa: E402


def results(run: str) -> dict:
    d = json.loads((OUT / run / "evaluation" / "results.json").read_text(encoding="utf-8"))
    return {q["qa_id"]: q for q in d["questions"]}


def score(r: dict, q: int, k: str) -> float:
    return (r[q]["scores"].get(MODE) or {}).get(k, 0) or 0


def means(r: dict, qs) -> dict:
    return {k: 100 * np.mean([score(r, q, k) for q in qs]) for k in METRICS}


def infeasible(run: str, key: str) -> set[int]:
    return {int(q) for q, v in load_outputs(OUT / run).items() if (v.get(key) or {}).get("control_infeasible")}


def mcnemar(a: dict, b: dict, qs) -> tuple[float, float]:
    only_a = sum(score(a, q, "Acc.") == 1 and score(b, q, "Acc.") != 1 for q in qs)
    only_b = sum(score(b, q, "Acc.") == 1 and score(a, q, "Acc.") != 1 for q in qs)
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    return 100 * (only_a - only_b) / len(qs), p


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


base = results(BASE)
ALL = sorted(base)
levels = {q: base[q]["level"] for q in ALL}
CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#1f2328;--muted:#6b7280;--line:#e5e7eb;--base:#f3f4f6;--mask:#fce7f3;--plac:#dcfce7}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#e6e6e6;--muted:#9ca3af;--line:#30363d;--base:#161b22;--mask:#4a1d34;--plac:#14321f}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:15px}
table{border-collapse:collapse;width:100%}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted)}
td.l,th.l{text-align:left}
tr.base td{background:var(--base)} tr.mask td{background:var(--mask)} tr.plac td{background:var(--plac)}
</style></head><body><table>"""

for mod, cfg in MODALITIES.items():
    v0 = means(base, ALL)
    rows = [["No mask (baseline)", f"{v0['Acc.']:.1f}", "–", f"{v0['C.G.']:.1f}", f"{v0['B.G.']:.2f}"]]
    print(f"\n== {mod}  (baseline {BASE}: " + ", ".join(f"{k} {v:.2f}" for k, v in v0.items()) + ")")
    for fill, label in cfg["fills"]:
        ev = {r: results(f"qwen3omni_av-{cfg['prefix']}-{fill}_greedy_{r}") for r in ("r1", "r2")}
        rd = {r: results(f"qwen3omni_av-{cfg['rand']}-{fill}_greedy_{r}") for r in ("r1", "r2")}
        skip = infeasible(f"qwen3omni_av-{cfg['rand']}-{fill}_greedy_r1", cfg["mask_key"])
        paired = [q for q in ALL if q not in skip]
        ev_m = {k: np.mean([means(ev[r], ALL)[k] for r in ev]) for k in METRICS}
        rd_m = {k: np.mean([means(rd[r], ALL)[k] for r in rd]) for k in METRICS}
        vc = [mcnemar(ev[r], rd[r], paired) for r in ("r1", "r2")]
        d, p = np.mean([x[0] for x in vc]), max(x[1] for x in vc)
        rows.append([f"{cfg['what']} masked, {label}", f"{ev_m['Acc.']:.1f}", f"{d:+.1f} {stars(p)}",
                     f"{ev_m['C.G.']:.1f}", f"{ev_m['B.G.']:.2f}"])
        rows.append([f"Random segments, {label}", f"{rd_m['Acc.']:.1f}", "–",
                     f"{rd_m['C.G.']:.1f}", f"{rd_m['B.G.']:.2f}"])
        # checks that stay out of the page
        for name, runs in (("GT", ev), ("random", rd)):
            per = {r: means(runs[r], ALL) for r in runs}
            print(f"{name:6s} {fill:7s} r1 / r2: " + ", ".join(
                f"{k} {per['r1'][k]:.2f} / {per['r2'][k]:.2f}" for k in METRICS))
        print(f"vs random ({fill}, n={len(paired)}): r1 {vc[0][0]:+.2f} p={vc[0][1]:.2g}, "
              f"r2 {vc[1][0]:+.2f} p={vc[1][1]:.2g}; vs baseline: "
              + ", ".join(f"{r} {mcnemar(ev[r], base, ALL)[0]:+.2f} p={mcnemar(ev[r], base, ALL)[1]:.2g}" for r in ev))
        for lv in (1, 2, 3):
            qs = [q for q in ALL if levels[q] == lv]
            print(f"   L{lv} (n={len(qs)}): base {means(base, qs)['Acc.']:.1f}  GT "
                  f"{np.mean([means(ev[r], qs)['Acc.'] for r in ev]):.1f}  random "
                  f"{np.mean([means(rd[r], qs)['Acc.'] for r in rd]):.1f}")

    ASSETS.mkdir(exist_ok=True)
    head = ["condition", "Acc. (%)", "Acc. vs random", "C.G. (%)", "B.G. (%)"]
    with (ASSETS / f"gt_mask_{mod}.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([head, *rows])
    html = [CSS, "<tr>" + "".join(f"<th class='{'l' if i == 0 else ''}'>{h}</th>" for i, h in enumerate(head)) + "</tr>"]
    for r in rows:
        cls = "base" if r[0].startswith("No mask") else "plac" if r[0].startswith("Random") else "mask"
        html.append(f"<tr class='{cls}'>" + "".join(
            f"<td class='{'l' if i == 0 else ''}'>{c}</td>" for i, c in enumerate(r)) + "</tr>")
    html.append("</table></body></html>")
    (ASSETS / f"gt_mask_{mod}.html").write_text("\n".join(html), encoding="utf-8")
    print((ASSETS / f"gt_mask_{mod}.csv").read_text())

# Accuracy by level: one table for audio and video; value (difference from the baseline, points)
LEVELS = [(1, "Level 1"), (2, "Level 2"), (3, "Level 3"), (None, "Overall")]
lq = {lv: [q for q in ALL if lv is None or levels[q] == lv] for lv, _ in LEVELS}
b_acc = {lv: means(base, lq[lv])["Acc."] for lv, _ in LEVELS}
head = ["condition", *[f"{name} (n={len(lq[lv])})" for lv, name in LEVELS]]
rows, cls = [["No mask (baseline)", *[f"{b_acc[lv]:.1f}" for lv, _ in LEVELS]]], ["base"]
for mod, cfg in MODALITIES.items():
    for fill, label in cfg["fills"]:
        for kind, prefix, name in (("mask", cfg["prefix"], f"{cfg['what']} masked, {label}"),
                                   ("plac", cfg["rand"], f"Random {mod} segments, {label}")):
            runs = [results(f"qwen3omni_av-{prefix}-{fill}_greedy_{r}") for r in ("r1", "r2")]
            acc = {lv: np.mean([means(r, lq[lv])["Acc."] for r in runs]) for lv, _ in LEVELS}
            rows.append([name, *[f"{acc[lv]:.1f} ({acc[lv] - b_acc[lv]:+.1f})" for lv, _ in LEVELS]])
            cls.append(kind)
with (ASSETS / "gt_mask_levels.csv").open("w", newline="", encoding="utf-8") as fh:
    csv.writer(fh).writerows([head, *rows])
html = [CSS, "<tr>" + "".join(f"<th class='{'l' if i == 0 else ''}'>{h}</th>" for i, h in enumerate(head)) + "</tr>"]
for c, r in zip(cls, rows):
    html.append(f"<tr class='{c}'>" + "".join(
        f"<td class='{'l' if i == 0 else ''}'>{x}</td>" for i, x in enumerate(r)) + "</tr>")
html.append("</table></body></html>")
(ASSETS / "gt_mask_levels.html").write_text("\n".join(html), encoding="utf-8")
print((ASSETS / "gt_mask_levels.csv").read_text())
