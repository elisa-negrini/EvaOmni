"""How much do the GT audio and GT visual evidence of EVA-Omni overlap?

Depends only on data/test_file.json: no run, no GPU. Per question, A = union of the GT audio
intervals, V = union of the GT visual intervals (custom/intervals.py, as in our scorer and in
custom/tools/gt_stats.py), IoU = |A n V| / |A u V|.
Category (one per question):
  identical           IoU = 1 (same time span)
  one inside other    IoU < 1, the shorter one lies entirely inside the longer (overlap coefficient = 1)
  partly overlapping  they overlap, but neither lies inside the other
  separate            no overlap (IoU = 0; touching counts as separate)
Every question has both an audio and a visual GT, so there is no "missing" category.

Writes next to this folder:
  assets/gt_av_overlap.csv        categories, % of questions, overall and per level (highlights table)
  assets/gt_av_overlap_iou.html   IoU distribution, % of questions, overall and per level
  assets/gt_av_overlap_iou.csv    the same numbers, with counts
Run:  python custom/reports/weeks/2026-12-21/scripts/gt_av_overlap.py
"""
from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
REPO = CUSTOM.parent
ASSETS = WEEK / "assets"
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402
from score import _intervals, load_annotations  # noqa: E402

EPS = 1e-9
CATS = ["Identical", "One inside the other", "Partly overlapping", "Separate"]
# IoU bins: 0 and 1 on their own, the rest in steps of 0.2 (upper bound included, 1 excluded).
BINS = [("0", lambda x: x <= EPS), ("0–0.2", lambda x: EPS < x <= 0.2), ("0.2–0.4", lambda x: 0.2 < x <= 0.4),
        ("0.4–0.6", lambda x: 0.4 < x <= 0.6), ("0.6–0.8", lambda x: 0.6 < x <= 0.8),
        ("0.8–1", lambda x: 0.8 < x < 1 - EPS), ("1", lambda x: x >= 1 - EPS)]


def category(a, v) -> str:
    x = iv.iou(a, v)
    if x >= 1 - EPS:
        return CATS[0]
    if x <= EPS:
        return CATS[3]
    return CATS[1] if iv.overlap(a, v) >= 1 - EPS else CATS[2]


rows = []
for r in load_annotations(REPO / "data/test_file.json"):
    a, v = iv.union(_intervals(r["evidence"]["audio"])), iv.union(_intervals(r["evidence"]["visual"]))
    assert a and v, f"qa {r['qa_id']}: missing GT"
    rows.append({"level": r["level"], "iou": iv.iou(a, v), "cat": category(a, v)})

GROUPS = [("All questions", rows)] + [(f"Level {lv}", [x for x in rows if x["level"] == lv])
                                      for lv in sorted({x["level"] for x in rows})]

# ---------------------------------------------------------------- categories table
ASSETS.mkdir(exist_ok=True)
with open(ASSETS / "gt_av_overlap.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Questions", "n"] + [f"{c} (%)" for c in CATS])
    for name, g in GROUPS:
        cnt = collections.Counter(x["cat"] for x in g)
        w.writerow([name, len(g)] + [f"{100 * cnt[c] / len(g):.1f}" for c in CATS])
        print(f"{name:14s} n={len(g):4d} " + "  ".join(f"{c} {cnt[c]} ({100 * cnt[c] / len(g):.1f}%)" for c in CATS))

# ---------------------------------------------------------------- IoU distribution
data = []  # per group: [(pct, k, n) per bin]
for _, g in GROUPS:
    n = len(g)
    data.append([(100 * k / n, k, n) for k in (sum(test(x["iou"]) for x in g) for _, test in BINS)])
    assert sum(k for _, k, _ in data[-1]) == n

CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--s2:#f47230}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--s2:#e76624}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
table{border-collapse:collapse}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted);text-align:left;vertical-align:bottom}
td.l{text-align:right;color:var(--muted);padding-right:14px}
tr.foot td{color:var(--muted);font-size:12px;border-bottom:0}
.cell{display:flex;align-items:center;gap:5px;width:205px}
.bar{height:14px;border-radius:0 3px 3px 0}
.v{font-variant-numeric:tabular-nums;white-space:nowrap}
.cap{font-size:12px;color:var(--muted);margin:0 0 6px}
</style></head><body>"""

BAR_PX = 150  # longest bar; each value is written in % right after the end of its bar
top = max(p for col in data for p, _, _ in col) or 1
h = [CSS, "<p class='cap'>IoU between GT audio and GT visual evidence, % of questions</p><table><tr><th>IoU</th>"]
h += [f"<th>{name}</th>" for name, _ in GROUPS]
h.append("</tr>")
for i, (lab, _) in enumerate(BINS):
    h.append(f"<tr><td class='l'>{lab}</td>")
    for j, (name, _) in enumerate(GROUPS):
        p, k, n = data[j][i]
        h.append(f"<td title='{name} · IoU {lab}: {p:.1f}% ({k} of {n} questions)'><div class='cell'>"
                 f"<div class='bar' style='width:{BAR_PX * p / top:.1f}px;background:var(--s2)'></div>"
                 f"<span class='v'>{p:.1f}%</span></div></td>")
    h.append("</tr>")
h.append("<tr class='foot'><td class='l'></td>" + "".join(f"<td>{len(g)} questions</td>" for _, g in GROUPS)
         + "</tr></table></body></html>")
(ASSETS / "gt_av_overlap_iou.html").write_text("".join(h), encoding="utf-8")

with open(ASSETS / "gt_av_overlap_iou.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["IoU"] + [f"{name} %" for name, _ in GROUPS] + [f"{name} n" for name, _ in GROUPS])
    for i, (lab, _) in enumerate(BINS):
        w.writerow([lab] + [f"{data[j][i][0]:.1f}" for j in range(len(GROUPS))]
                   + [data[j][i][1] for j in range(len(GROUPS))])
print("wrote", ASSETS / "gt_av_overlap.csv", ASSETS / "gt_av_overlap_iou.html", ASSETS / "gt_av_overlap_iou.csv")
