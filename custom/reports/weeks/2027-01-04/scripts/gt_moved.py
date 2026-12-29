"""Same questions, GT evidence moved to the first or to the last minute: do accuracy and grounding change?

Runs: Qwen3-Omni, our code, video + audio, free output. The video is cut once and the piece pasted at the
other end (custom/gt_shift.py); the moved runs are scored against the moved GT.
Metrics, over all the questions of the view (failed = 0), parser diag_no_brackets (timestamps without [] accepted;
the accuracy is the same as with the permissive one):
  Accuracy; IoU audio, IoU visual (mean IoU of prediction and GT, not multiplied by correctness);
  C.G. (as in the benchmark: share of the GT intervals overlapped by the prediction, mean of audio and
  visual, 0 when the answer is wrong)
The switch in the chart has two views: all the questions, or without the ones in
custom/subsets/position_words.json ("at the beginning / end of the video", "the first / second / last time"):
the cut can make their text false.

Also printed (not in the chart): paired differences with 95% CI (bootstrap over videos), the same for the videos of
at least 4 minutes, and how far before the GT the predicted visual interval starts.

gt_moved_clock: the table of section 1 (distance between the predicted and the GT visual interval, 0 if they
touch) for the three runs. The columns are always the minute where the GT visual evidence started in the ORIGINAL
video, so a column holds the same questions in the three runs: those with one GT and one predicted visual interval
in all three. No new runs.
Also printed: why the columns still differ a little after the move (video length, level, GT length; linear model on
"precise", 95% CI by bootstrap over videos).

Writes assets/gt_moved.{html,csv}, gt_moved_clock.{html,csv}
Run:  <av_env python> custom/reports/weeks/2027-01-04/scripts/gt_moved.py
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

RUNS = [("In the first minute", "qwen3omni_av-gtfirst_greedy_full_lp"),
        ("Where it was (original video)", "qwen3omni_av_greedy_full_lp"),
        ("In the last minute", "qwen3omni_av-gtlast_greedy_full_lp")]
PARSER = "diag_no_brackets"
METRICS = ["Accuracy", "IoU audio", "IoU visual", "C.G."]

words = json.loads((CUSTOM / "subsets/position_words.json").read_text(encoding="utf-8"))
risky = set(words["qa_ids"])


def values(q: dict) -> list[float]:
    """Accuracy, IoU audio, IoU visual, C.G. of one question, in %."""
    p = q["pred"][PARSER] or {"audio": [], "visual": []}
    iou = [iv.iou(iv.union(p[m]), iv.union(q["gt"][m])) or 0.0 for m in ("audio", "visual")]
    s = q["scores"][PARSER] or {}
    return [100 * s.get("Acc.", 0), 100 * iou[0], 100 * iou[1], 100 * s.get("C.G.", 0)]


data, summary = [], []
for _, run in RUNS:
    d = json.loads((CUSTOM / "output" / run / "evaluation/results.json").read_text(encoding="utf-8"))
    data.append({q["qa_id"]: q for q in d["questions"]})
    summary.append(d["summary"][PARSER]["Overall"])
ids = sorted(data[1])
assert all(sorted(d) == ids for d in data) and len(ids) == 1027 and risky <= set(ids)
X = np.array([[values(d[i]) for i in ids] for d in data])  # run, question, metric
for x, s in zip(X, summary):  # same numbers as custom/score.py
    assert np.allclose(x.mean(0), [s["Acc."], s["IoU_a"], s["IoU_v"], s["C.G."]], atol=0.01), (x.mean(0), s)
level = np.array([data[1][i]["level"] for i in ids])
video = np.array([data[1][i]["video_id"] for i in ids])
seconds = np.array([(data[1][i].get("intervals") or {}).get("video_seconds") or 0 for i in ids])
keep = np.array([i not in risky for i in ids])
VIEWS = [("all", "All questions", np.ones(len(ids), bool)), ("clean", "Without position / order questions", keep)]


# ------------------------------------------------------------------ printed checks
def paired(mask: np.ndarray, a: int, b: int, m: int) -> str:
    """Mean difference b - a over the questions in mask, 95% CI by bootstrap over videos."""
    diff, (_, v) = (X[b] - X[a])[mask, m], np.unique(video[mask], return_inverse=True)
    tot, cnt = np.bincount(v, diff), np.bincount(v)
    j = np.random.default_rng(0).integers(0, len(cnt), (5000, len(cnt)))
    lo, hi = np.percentile(tot[j].sum(1) / cnt[j].sum(1), [2.5, 97.5])
    return f"{diff.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]"


for key, label, mask in VIEWS:
    groups = [("all", mask)] + [(f"level {k}", mask & (level == k)) for k in (1, 2, 3)] + [("video >= 4 min", mask & (seconds >= 240))]
    for name, g in groups:
        print(f"\n== {label} · {name} (n {g.sum()})")
        for (r, _), x in zip(RUNS, X):
            print(f"  {r:30s}" + "".join(f"{n} {v:5.1f}   " for n, v in zip(METRICS, x[g].mean(0))))
        for m, n in enumerate(METRICS):
            print(f"  {n:10s} first - original {paired(g, 1, 0, m)}   last - original {paired(g, 1, 2, m)}   first - last {paired(g, 2, 0, m)}")
    for (r, _), d in zip(RUNS, data):
        e = []
        for i in np.array(ids)[mask]:
            q = d[i]
            p, g = iv.union((q["pred"][PARSER] or {}).get("visual")), iv.union(q["gt"]["visual"])
            if len(p) == len(g) == 1:
                e.append(p[0][0] - g[0][0])
        print(f"  {r}: predicted visual start - GT start, median {np.median(e):+.0f} s ({len(e)} questions, one interval each)")

# ------------------------------------------------------------------ distance by original GT start
PRECISE, ZONE = 2, 60  # seconds, as in clock_no_audio.py
BINS = [("0–2 min", 0, 120), ("2–4 min", 120, 240), ("over 4 min", 240, 1e9)]
OUTCOMES = ["Precise (≤ 2 s)", "Right zone, wrong time (2–60 s)", "Far (> 60 s)"]
BLOCKS = [("Original video", 1, "s1"), ("GT moved to the first minute", 0, "s2"), ("GT moved to the last minute", 2, "s3")]


def distance(q: dict) -> float | None:
    """Seconds between the predicted and the GT visual interval; None without exactly one of each."""
    p, g = iv.union((q["pred"][PARSER] or {}).get("visual")), iv.union(q["gt"]["visual"])
    return max(0.0, g[0][0] - p[0][1], p[0][0] - g[0][1]) if len(p) == len(g) == 1 else None


D = np.array([[np.nan if (x := distance(d[i])) is None else x for i in ids] for d in data])
one = ~np.isnan(D).any(0)
start = np.array([iv.union(data[1][i]["gt"]["visual"])[0][0] for i in ids])  # original video
clock = {}  # {view: [block][bin] -> (questions, [% of each outcome])}
for key, label, mask in VIEWS:
    clock[key] = []
    print(f"\n== distance, {label}: {(mask & one).sum()} questions with one GT and one predicted visual interval in the three runs")
    for name, r, _ in BLOCKS:
        clock[key].append([])
        for lab, lo, hi in BINS:
            x = D[r, mask & one & (start >= lo) & (start < hi)]
            clock[key][-1].append((len(x), [100 * np.mean(m) for m in (x <= PRECISE, (x > PRECISE) & (x <= ZONE), x > ZONE)]))
        print(f"  {name:30s}" + " | ".join("/".join(f"{p:.1f}" for p in ps) + f" n={n}" for n, ps in clock[key][-1]))

# why the columns still differ after the move (all questions with one interval each)
b = np.digitize(start, [120, 240])[one]
y, T, lev1, vid1 = (D[:, one] <= PRECISE).astype(float), seconds[one], level[one], video[one]
new = np.array([[iv.union(d[i]["gt"]["visual"])[0] for i in np.array(ids)[one]] for d in data])  # run, question, (start, end)
print("\n== what differs between the columns: median video length | % level 3 | % with the GT still under 4 min when moved last")
for k, (lab, *_) in enumerate(BINS):
    print(f"  {lab:11s} {np.median(T[b == k]):.0f} s | {100 * np.mean(lev1[b == k] == 3):.0f}% | {100 * np.mean(new[2, b == k, 0] < 240):.0f}%")
groups = [np.where(vid1 == v)[0] for v in np.unique(vid1)]
rng = np.random.default_rng(0)
boot = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(3000)]


def ci(f) -> str:
    lo, hi = np.percentile([100 * f(i) for i in boot], [2.5, 97.5])
    return f"{100 * f(np.arange(len(b))):+.1f} [{lo:+.1f}, {hi:+.1f}]"


def late_minus_early(r: int, extra: list[np.ndarray]):
    """Coefficient of 'GT originally over 4 min' (vs 0-2 min) on precise, given the extra columns."""
    X1 = np.c_[np.ones(len(b)), b == 2, b == 1, *extra] if extra else np.c_[np.ones(len(b)), b == 2, b == 1]
    return lambda i: np.linalg.lstsq(X1[i], y[r, i], rcond=None)[0][1]


same = [T / 60, lev1 == 2, lev1 == 3, np.log1p(new[0, :, 1] - new[0, :, 0]), new[0, :, 0] / 60]
print("precise, GT originally over 4 min minus 0-2 min, in points")
print(f"  moved first: {ci(late_minus_early(0, []))}; same video length, level, GT length and new GT start: {ci(late_minus_early(0, same))}")
print(f"  moved last:  {ci(late_minus_early(2, []))}; videos of at least 6 min: "
      + " vs ".join(f"{100 * y[2, (b == k) & (T >= 360)].mean():.1f}% (n {((b == k) & (T >= 360)).sum()})" for k in (0, 2)))
gap = lambda i: (y[0, i][b[i] == 2].mean() - y[1, i][b[i] == 2].mean()) / (y[1, i][b[i] == 0].mean() - y[1, i][b[i] == 2].mean())  # noqa: E731
print(f"  share of the original gap closed by moving the late GT first: {ci(gap)} %")

# ------------------------------------------------------------------ html / csv
PX = 100 / 45  # px per point, the same in both tables
CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--s1:#257de0;--s2:#f47230;--s3:#2a9d8f}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--s1:#338ced;--s2:#e76624;--s3:#3fb8a8}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
.toggle{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-bottom:10px}
.toggle button{font:inherit;font-size:13px;padding:5px 12px;border:0;background:var(--bg);color:var(--muted);cursor:pointer}
.toggle button.on{background:var(--fg);color:var(--bg)}
.view{display:none}.view.on{display:block}
.cap{font-size:13px;font-weight:600;margin:0 0 4px}.cap+table{margin-bottom:18px}
table{border-collapse:collapse}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted);text-align:left}
th span{font-weight:400;font-size:12px}
td.l{width:195px}
.cell{display:flex;align-items:center;gap:5px;width:150px}
.bar{height:14px;border-radius:0 3px 3px 0}
.v{font-variant-numeric:tabular-nums}
.gap{border-left:2px solid var(--muted)}
.clock td.l{width:auto}.clock .cell{width:118px}
tr.foot td{color:var(--muted);border-bottom:0}
</style></head><body>"""


def table(caption: str, heads: list[str], cols: list[np.ndarray], colour: str) -> str:
    """cols: one array per column, with the value of each run."""
    h = [f"<p class='cap'>{caption}</p><table><tr><th>GT evidence</th>" + "".join(f"<th>{x}</th>" for x in heads) + "</tr>"]
    for r, (name, _) in enumerate(RUNS):
        h.append(f"<tr><td class='l'>{name}</td>" + "".join(
            f"<td><div class='cell'><div class='bar' style='width:{c[r] * PX:.1f}px;background:var(--{colour})'></div>"
            f"<span class='v'>{c[r]:.1f}%</span></div></td>" for c in cols) + "</tr>")
    return "".join(h) + "</table>"


def switch(masks: list[np.ndarray]) -> str:
    return "<div class='toggle'>" + "".join(f"<button data-v='{k}'{' class=on' if k == 'all' else ''}>{n} ({m.sum()})</button>"
                                            for (k, n, _), m in zip(VIEWS, masks)) + "</div>"


SCRIPT = ("<script>document.querySelectorAll('.toggle button').forEach(b=>b.addEventListener('click',()=>{"
          "document.querySelectorAll('.toggle button,.view').forEach(el=>el.classList.toggle('on',el.dataset.v===b.dataset.v));}));"
          "</script></body></html>")
html, out = [CSS, switch([m for *_, m in VIEWS])], []
for key, label, mask in VIEWS:
    lev = [mask] + [mask & (level == k) for k in (1, 2, 3)]
    ground = [X[:, mask, m].mean(1) for m in (1, 2, 3)]
    acc = [X[:, g, 0].mean(1) for g in lev]
    html.append(f"<div class='view{' on' if key == 'all' else ''}' data-v='{key}'>")
    html.append(table("Grounding", METRICS[1:], ground, "s1"))
    html.append(table("Accuracy", [f"{n} <span>n={g.sum()}</span>" for n, g in zip(("All", "Level 1", "Level 2", "Level 3"), lev)], acc, "s2"))
    html.append("</div>")
    out += [[label, mask.sum(), name, *(f"{c[r]:.1f}" for c in ground + acc)] for r, (name, _) in enumerate(RUNS)]
html.append(SCRIPT)
(ASSETS / "gt_moved.html").write_text("".join(html), encoding="utf-8")
with open(ASSETS / "gt_moved.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["questions", "n", "GT evidence", *METRICS[1:], "Accuracy", "Accuracy level 1", "Accuracy level 2", "Accuracy level 3"])
    w.writerows(out)

html, out = [CSS, switch([m & one for *_, m in VIEWS])], []
for key, label, _ in VIEWS:
    c = clock[key]
    html.append(f"<div class='view{' on' if key == 'all' else ''}' data-v='{key}'><table class='clock'><tr><th></th>")
    html += [f"<th colspan=3{' class=gap' if b else ''}>{name}</th>" for b, (name, *_) in enumerate(BLOCKS)]
    html.append("</tr><tr><th>Original GT start</th>")
    html += [f"<th{' class=gap' if b and not j else ''}>{lab}</th>" for b in range(3) for j, (lab, *_) in enumerate(BINS)]
    for k, o in enumerate(OUTCOMES):
        html.append(f"</tr><tr><td class='l'>{o}</td>")
        html += [f"<td{' class=gap' if b and not j else ''}><div class='cell'><div class='bar' style='width:{ps[k] * .7:.1f}px;"
                 f"background:var(--{BLOCKS[b][2]})'></div><span class='v'>{ps[k]:.1f}%</span></div></td>"
                 for b in range(3) for j, (_, ps) in enumerate(c[b])]
    html.append("</tr><tr class='foot'><td class='l'>questions</td>")
    html += [f"<td{' class=gap' if b and not j else ''}>{n}</td>" for b in range(3) for j, (n, _) in enumerate(c[b])]
    html.append("</tr></table></div>")
    out += [[label, name, lab, n, *(f"{p:.1f}" for p in ps)] for (name, *_), r in zip(BLOCKS, c) for (lab, *_), (n, ps) in zip(BINS, r)]
html.append(SCRIPT)
(ASSETS / "gt_moved_clock.html").write_text("".join(html), encoding="utf-8")
with open(ASSETS / "gt_moved_clock.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["questions", "video", "original GT start", "n", *OUTCOMES], *out])
