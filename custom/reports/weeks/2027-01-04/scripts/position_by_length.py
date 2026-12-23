"""Do accuracy and grounding depend on where the evidence is, in the same way in short and long videos?

Supervisor's request: one bin per position of the evidence, one colour per video length.
Position = minute at which the GT visual evidence starts; length = the whole video, in 3 groups.
Run: Qwen3-Omni, our code, video + audio, free output (qwen3omni_av_greedy_full_lp). No new runs.

  position_acc        % of correct answers (parser permissive); questions answered, with one GT visual interval
  position_grounding  % of precise visual intervals (<= 2 s from the GT, as in clock_no_audio.py);
                      the same questions, only those that also have one predicted visual interval
Groups with fewer than MIN_N questions are not drawn (they stay in the csv). Whiskers: 95% Wilson interval
(it is not degenerate at 0%, unlike the bootstrap; it ignores that some questions share a video).

Also printed (not in the charts): a linear fit on position and length together, in points per minute,
95% CI by bootstrap over videos. It separates the two, which are linked (late evidence = long video).

Writes assets/position_{acc,grounding}.{html,csv}
Run:  <av_env python> custom/reports/weeks/2027-01-04/scripts/position_by_length.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
ASSETS = WEEK / "assets"
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402

RUN = "qwen3omni_av_greedy_full_lp"
PRECISE, MIN_N = 2, 10  # seconds, questions
BINS = [("0–2 min", 0, 120), ("2–4 min", 120, 240), ("4–6 min", 240, 360), ("6–8 min", 360, 480), ("over 8 min", 480, 1e9)]
LENGTHS = [("under 5 min", 0, 300), ("5–8.5 min", 300, 510), ("over 8.5 min", 510, 1e9)]

rows = []  # video, video seconds, GT start, correct, precise (None without exactly one predicted interval)
for q in json.loads((CUSTOM / "output" / RUN / "evaluation/results.json").read_text(encoding="utf-8"))["questions"]:
    gt = iv.union(q["gt"]["visual"])
    if q["status"] != "ok" or len(gt) != 1:
        continue
    p = q["pred"].get("diag_no_brackets") or q["pred"]["permissive"]
    u, (g0, g1) = iv.union(p["visual"]) if p else [], gt[0]
    precise = max(0.0, g0 - u[0][1], u[0][0] - g1) <= PRECISE if len(u) == 1 else None
    rows.append((q["video_id"], q["intervals"]["video_seconds"], g0, (q["scores"]["permissive"] or {}).get("Acc.", 0), precise))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def table(col: int) -> list[list]:
    """[bin][length] -> (questions, %, low, high), or None if the group is empty."""
    out = []
    for _, lo, hi in BINS:
        out.append([])
        for _, a, b in LENGTHS:
            y = [r[col] for r in rows if r[col] is not None and lo <= r[2] < hi and a <= r[1] < b]
            out[-1].append((len(y), 100 * sum(y) / len(y), *wilson(sum(y), len(y))) if y else None)
    return out


def slopes(col: int) -> None:
    d = [r for r in rows if r[col] is not None]
    y = np.array([r[col] for r in d], float)
    X = np.c_[np.ones(len(d)), [r[2] / 60 for r in d], [r[1] / 60 for r in d]]
    fit = lambda i: 100 * np.linalg.lstsq(X[i], y[i], rcond=None)[0][1:]  # noqa: E731
    vid = np.array([r[0] for r in d])
    groups, rng = [np.where(vid == v)[0] for v in np.unique(vid)], np.random.default_rng(0)
    b = np.array([fit(np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(2000)])
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    for i, n in enumerate(("later evidence", "longer video")):
        print(f"  one minute of {n}: {fit(np.arange(len(d)))[i]:+.1f} points [{lo[i]:+.1f}, {hi[i]:+.1f}]")


# ------------------------------------------------------------------ html / csv
W, H, L, TOP, BASE, YMAX = 860, 372, 46, 14, 300, 80  # same scale in the two charts
BW, GAP = 40, 4
STEP = (W - L) / len(BINS)
yy = lambda p: BASE - (BASE - TOP) * p / YMAX  # noqa: E731
CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--l0:#84b9f3;--l1:#257de0;--l2:#0e3d7e}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--l0:#9dc8f7;--l1:#338ced;--l2:#1757ac}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
.cap{font-size:13px;font-weight:600;margin:0 0 6px}
.key{display:flex;gap:18px;font-size:13px;margin:0 0 8px}.key b{font-weight:400;color:var(--muted)}
.key i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
svg{display:block} text{fill:var(--fg);font-size:13px} .m{fill:var(--muted);font-size:12px} .p{font-size:12px}
</style></head><body>"""


def chart(name: str, title: str, t: list[list]) -> None:
    h = [CSS, f"<p class='cap'>{title}</p><div class='key'><b>Video length</b>"]
    h += [f"<span><i style='background:var(--l{i})'></i>{n}</span>" for i, (n, *_) in enumerate(LENGTHS)]
    h.append(f"</div><svg width='{W}' height='{H}' role='img' aria-label='{title}, by GT start and video length'>")
    for p in range(0, YMAX + 1, 20):
        h.append(f"<line x1='{L}' x2='{W}' y1='{yy(p):.1f}' y2='{yy(p):.1f}' stroke='var(--line)'/>"
                 f"<text class='m' x='{L - 8}' y='{yy(p) + 4:.1f}' text-anchor='end'>{p}%</text>")
    h.append(f"<text class='m' x='{L - 8}' y='{BASE + 17}' text-anchor='end'>n</text>")
    for j, (lab, *_) in enumerate(BINS):
        cx = L + STEP * (j + .5)
        shown = [(i, c) for i, c in enumerate(t[j]) if c and c[0] >= MIN_N]
        x = cx - (len(shown) * (BW + GAP) - GAP) / 2
        for i, (n, p, lo, hi) in shown:
            assert hi <= YMAX, "whisker outside the chart"
            m, y, r = x + BW / 2, yy(p), min(4, BASE - yy(p))
            h.append(f"<g><title>GT starts at {lab}, video {LENGTHS[i][0]}: {p:.1f}% (95% CI {lo:.0f}–{hi:.0f}%), {n} questions</title>"
                     f"<rect x='{x:.1f}' y='{TOP}' width='{BW}' height='{BASE - TOP}' fill='transparent'/>"
                     f"<path d='M{x:.1f},{BASE} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + BW - r:.1f} "
                     f"Q{x + BW:.1f},{y:.1f} {x + BW:.1f},{y + r:.1f} V{BASE} Z' fill='var(--l{i})'/>"
                     f"<path d='M{m:.1f},{yy(lo):.1f} V{yy(hi):.1f} M{m - 4:.1f},{yy(hi):.1f} h8 M{m - 4:.1f},{yy(lo):.1f} h8' "
                     f"stroke='var(--bg)' stroke-width='4' fill='none'/>"
                     f"<path d='M{m:.1f},{yy(lo):.1f} V{yy(hi):.1f} M{m - 4:.1f},{yy(hi):.1f} h8 M{m - 4:.1f},{yy(lo):.1f} h8' "
                     f"stroke='var(--fg)' stroke-width='1.5' fill='none'/>"
                     f"<text class='p' x='{m:.1f}' y='{yy(hi) - 6:.1f}' text-anchor='middle'>{p:.1f}%</text>"
                     f"<text class='m' x='{m:.1f}' y='{BASE + 17}' text-anchor='middle'>{n}</text></g>")
            x += BW + GAP
        h.append(f"<text x='{cx:.1f}' y='{BASE + 40}' text-anchor='middle'>{lab}</text>")
    h.append(f"<line x1='{L}' x2='{W}' y1='{BASE}' y2='{BASE}' stroke='var(--muted)'/>"
             f"<text class='m' x='{(L + W) / 2}' y='{BASE + 62}' text-anchor='middle'>GT visual evidence starts at</text></svg></body></html>")
    (ASSETS / f"{name}.html").write_text("".join(h), encoding="utf-8")
    with open(ASSETS / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["GT starts at", "video length", "questions", "%", "95% CI low", "95% CI high"])
        w.writerows([b[0], g[0], c[0], *(f"{v:.1f}" for v in c[1:])] for b, r in zip(BINS, t) for g, c in zip(LENGTHS, r) if c)


for col, name, title in ((3, "position_acc", "Accuracy"), (4, "position_grounding", "Precise visual intervals (≤ 2 s)")):
    t = table(col)
    print(f"\n== {title}: {sum(c[0] for r in t for c in r if c)} questions")
    for (lab, *_), r in zip(BINS, t):
        print(f"  {lab:11s}" + " | ".join("%5.1f [%.0f, %.0f] n=%d" % (c[1], c[2], c[3], c[0]) if c else "--" for c in r))
    slopes(col)
    chart(name, title, t)
