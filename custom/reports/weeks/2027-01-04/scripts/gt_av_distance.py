"""How far apart are the GT audio and GT visual evidence of EVA-Omni?

Dataset only (no run, no GPU): data/test_file.json, and the video lengths already read from the
video files in custom/dataset_stats/gt_stats.json (custom/tools/gt_stats.py).

Distance of a question = seconds between the closest points of A = union of the GT audio intervals
and V = union of the GT visual intervals (custom/intervals.py: gap). "They overlap" = IoU > 0, as in
2026-12-21, section 2; intervals that only touch have distance 0 and count in "0-5 s".
With several intervals (150 of the 153 level-3 questions) only the closest pair counts: the printed
"most isolated piece" (the interval farthest from any interval of the other modality) shows what this hides.

Writes next to this folder:
  assets/gt_av_distance_level.csv    % of questions per distance, overall and per level
  assets/gt_av_distance_length.csv   the same per video length
  assets/video_length_level.html     boxplot of the video length (s) of the questions, per level and overall
                                     (box = quartiles, line = median, dot = mean, whiskers = min and max)
  assets/video_length_level.csv      the same numbers, and the mean over distinct videos
Run:  python custom/reports/weeks/2027-01-04/scripts/gt_av_distance.py
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
REPO = CUSTOM.parent
ASSETS = WEEK / "assets"
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402
from score import _intervals, load_annotations  # noqa: E402

DIST = ["They overlap", "0–5 s apart", "5–30 s", "30–60 s", "Over 60 s"]
MINUTES = [(0, 4, "0–4 min"), (4, 6, "4–6 min"), (6, 8, "6–8 min"), (8, 10, "8–10 min"),
           (10, 10**9, "Over 10 min")]  # lower bound included, upper excluded


def dist_bin(iou: float, gap: float) -> str:
    if iou > 1e-9:
        return DIST[0]
    return DIST[1] if gap <= 5 else DIST[2] if gap <= 30 else DIST[3] if gap <= 60 else DIST[4]


stats = json.loads((CUSTOM / "dataset_stats/gt_stats.json").read_text(encoding="utf-8"))["questions"]
seconds = {q["qa_id"]: q["video_seconds"] for q in stats}
rows = []
for r in load_annotations(REPO / "data/test_file.json"):
    a, v = iv.union(_intervals(r["evidence"]["audio"])), iv.union(_intervals(r["evidence"]["visual"]))
    assert a and v and seconds[r["qa_id"]], f"qa {r['qa_id']}: missing GT or video length"
    gap = iv.gap(a, v)
    far = max([iv.gap([x], v) for x in a] + [iv.gap([x], a) for x in v])
    rows.append({"level": r["level"], "video": r["video_id"], "t": seconds[r["qa_id"]], "gap": gap, "far": far,
                 "bin": dist_bin(iv.iou(a, v), gap)})
assert len(rows) == 1027

ALL = ("All questions", rows)
LEVELS = [(f"Level {lv}", [x for x in rows if x["level"] == lv]) for lv in (1, 2, 3)]
LENGTHS = [(name, [x for x in rows if lo <= x["t"] / 60 < hi]) for lo, hi, name in MINUTES]
for groups in (LEVELS, LENGTHS):
    assert sum(len(g) for _, g in groups) == len(rows)

for path, groups in (("gt_av_distance_level.csv", [ALL] + LEVELS), ("gt_av_distance_length.csv", [ALL] + LENGTHS)):
    print("\n" + path + "  (n and median distance of the separate ones)")
    for name, g in groups:
        sep = [x["gap"] for x in g if x["bin"] != DIST[0]]
        print(f"  {name:14s} n={len(g):4d}  separate {len(sep):3d}, median {st.median(sep):5.1f} s  "
              + " / ".join(str(sum(x["bin"] == d for x in g)) for d in DIST)
              + f"  | isolated piece {100 * sum(x['far'] > 0 for x in g) / len(g):.0f}%")
    with open(ASSETS / path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Distance"] + [name for name, _ in groups])
        for d in DIST:
            w.writerow([d] + [f"{100 * sum(x['bin'] == d for x in g) / len(g):.1f}%" for _, g in groups])

# ---------------------------------------------------------------- video length per level (boxplot)
boxes = []
for name, g in LEVELS + [ALL]:
    t, vids = [x["t"] for x in g], {x["video"]: x["t"] for x in g}
    q1, med, q3 = st.quantiles(t, n=4, method="inclusive")
    boxes.append({"name": name, "min": min(t), "q1": q1, "med": med, "q3": q3, "max": max(t), "mean": st.mean(t),
                  "n": len(g), "nv": len(vids), "mean_v": st.mean(vids.values())})
with open(ASSETS / "video_length_level.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Questions", "Min (s)", "Q1 (s)", "Median (s)", "Q3 (s)", "Max (s)", "Mean (s)", "n questions",
                "n videos", "Mean over videos (s)"])
    for b in boxes:
        w.writerow([b["name"]] + [f"{b[k]:.1f}" for k in ("min", "q1", "med", "q3", "max", "mean")]
                   + [b["n"], b["nv"], f"{b['mean_v']:.1f}"])

W, H, L, TOP, BASE, YMAX = 620, 370, 50, 12, 320, 800
assert max(b["max"] for b in boxes) <= YMAX
y = lambda s: BASE - (BASE - TOP) * s / YMAX  # noqa: E731
BW, STEP = 48, (W - L) / len(boxes)
h = ["""<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--s2:#f47230;--all:#8a8f98}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--s2:#e76624;--all:#7d838c}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
.cap{font-size:12px;color:var(--muted);margin:0 0 6px}
svg{display:block} text{fill:var(--fg);font-size:13px} .m{fill:var(--muted);font-size:12px}
</style></head><body><p class='cap'>Video length, in seconds</p>""",
     f"<svg width='{W}' height='{H}' role='img' aria-label='Boxplot of the video length in seconds, per level and overall'>"]
for s in range(0, YMAX + 1, 200):
    h.append(f"<line x1='{L}' x2='{W}' y1='{y(s):.1f}' y2='{y(s):.1f}' stroke='var(--line)'/>"
             f"<text class='m' x='{L - 8}' y='{y(s) + 4:.1f}' text-anchor='end'>{s}</text>")
for i, b in enumerate(boxes):
    cx = L + STEP * (i + 0.5)
    x0, x1 = cx - BW / 2, cx + BW / 2
    col = "var(--all)" if b["name"] == ALL[0] else "var(--s2)"
    tip = (f"{b['name']}: median {b['med']:.0f} s, mean {b['mean']:.0f} s, middle half {b['q1']:.0f}–{b['q3']:.0f} s, "
           f"min {b['min']:.0f} s, max {b['max']:.0f} s, {b['n']} questions on {b['nv']} videos")
    h.append(f"<g><title>{tip}</title>"
             f"<rect x='{cx - STEP / 2:.1f}' y='{TOP}' width='{STEP:.1f}' height='{BASE - TOP}' fill='transparent'/>")
    for end, box in ((b["min"], b["q1"]), (b["max"], b["q3"])):
        h.append(f"<path d='M{cx:.1f},{y(box):.1f} V{y(end):.1f} M{cx - 10:.1f},{y(end):.1f} H{cx + 10:.1f}' "
                 f"stroke='{col}' stroke-width='2' fill='none'/>")
    h.append(f"<rect x='{x0:.1f}' y='{y(b['q3']):.1f}' width='{BW}' height='{y(b['q1']) - y(b['q3']):.1f}' rx='3' "
             f"fill='{col}' fill-opacity='0.3' stroke='{col}' stroke-width='2'/>"
             f"<line x1='{x0:.1f}' x2='{x1:.1f}' y1='{y(b['med']):.1f}' y2='{y(b['med']):.1f}' stroke='var(--fg)' stroke-width='2'/>"
             f"<circle cx='{cx:.1f}' cy='{y(b['mean']):.1f}' r='4.5' fill='var(--fg)' stroke='var(--bg)' stroke-width='2'/>"
             f"<text x='{x1 + 7:.1f}' y='{y(b['med']) + 4:.1f}'>{b['med']:.0f} s</text>"
             f"<text x='{cx:.1f}' y='{BASE + 19}' text-anchor='middle'>{b['name']}</text>"
             f"<text class='m' x='{cx:.1f}' y='{BASE + 36}' text-anchor='middle'>{b['n']} questions</text></g>")
h.append("</svg></body></html>")
(ASSETS / "video_length_level.html").write_text("".join(h), encoding="utf-8")
