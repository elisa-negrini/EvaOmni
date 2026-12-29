"""Video shuffled in 10 s pieces (custom/video_shuffle.py): do accuracy and grounding change?

Runs, Qwen3-Omni, our code, video + audio, free output, all 1027 questions:
  original; A = GT pieces in place, the rest shuffled; B = everything shuffled (scored on the new GT times).
Same metrics and parser as gt_moved.py (diag_no_brackets, failed = 0), means checked against custom/score.py.
Prints: metrics by level with paired differences (95% CI, bootstrap over videos), with and without the questions of
custom/subsets/position_words.json; how many answers change; visual distance (one GT and one predicted interval);
B by the NEW position of the GT, because in B the GT moves too.
Charts: shuffled = the table of the metrics, with the same switch as gt_moved; shuffled_box = where the GT visual
evidence starts and where the model says it starts (first interval), questions with a predicted visual interval in the three
runs. The GT box of the original video and of A is one: same times.
Writes assets/shuffled.{html,csv}, shuffled_box.{html,csv}
Run:  <av_env python> custom/reports/weeks/2027-01-04/scripts/shuffled.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402

RUNS = [("Original", "qwen3omni_av_greedy_full_lp"),
        ("A, GT in place", "qwen3omni_av-shufgtfixed-10s_greedy_full_lp"),
        ("B, all shuffled", "qwen3omni_av-shufall-10s_greedy_full_lp")]
PARSER = "diag_no_brackets"
METRICS = ["Accuracy", "IoU audio", "IoU visual", "C.G.", "B.G."]
risky = set(json.loads((CUSTOM / "subsets/position_words.json").read_text(encoding="utf-8"))["qa_ids"])


def values(q: dict) -> list[float]:
    p, s = q["pred"][PARSER] or {}, q["scores"][PARSER] or {}
    iou = [iv.iou(iv.union(p.get(m)), iv.union(q["gt"][m])) or 0.0 for m in ("audio", "visual")]
    return [100 * x for x in (s.get("Acc.", 0), *iou, s.get("C.G.", 0), s.get("B.G.", 0))]


def distance(q: dict) -> float:
    p, g = iv.union((q["pred"][PARSER] or {}).get("visual")), iv.union(q["gt"]["visual"])
    return max(0.0, g[0][0] - p[0][1], p[0][0] - g[0][1]) if len(p) == len(g) == 1 else np.nan


data, summary = [], []
for _, run in RUNS:
    d = json.loads((CUSTOM / "output" / run / "evaluation/results.json").read_text(encoding="utf-8"))
    data.append({q["qa_id"]: q for q in d["questions"]})
    summary.append(d["summary"][PARSER]["Overall"])
ids = sorted(data[0])
assert all(sorted(d) == ids for d in data) and len(ids) == 1027
X = np.array([[values(d[i]) for i in ids] for d in data])
for x, s in zip(X, summary):
    assert np.allclose(x.mean(0), [s["Acc."], s["IoU_a"], s["IoU_v"], s["C.G."], s["B.G."]], atol=0.01), (x.mean(0), s)
level = np.array([data[0][i]["level"] for i in ids])
video = np.array([data[0][i]["video_id"] for i in ids])
keep = np.array([i not in risky for i in ids])
gt0 = [iv.union(data[0][i]["gt"]["visual"]) for i in ids]
print("A: GT times unchanged in", sum(data[1][i]["gt"] == data[0][i]["gt"] for i in ids), "questions of", len(ids))


def ci(diff: np.ndarray, mask: np.ndarray) -> str:
    mask = mask & ~np.isnan(diff)
    x, (_, v) = diff[mask], np.unique(video[mask], return_inverse=True)
    tot, cnt = np.bincount(v, x), np.bincount(v)
    j = np.random.default_rng(0).integers(0, len(cnt), (5000, len(cnt)))
    lo, hi = np.percentile(tot[j].sum(1) / cnt[j].sum(1), [2.5, 97.5])
    return f"{x.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]"


out = []
for view, vm in (("All questions", np.ones(len(ids), bool)), ("Without position / order questions", keep)):
    for name, g in [("all", vm)] + [(f"level {k}", vm & (level == k)) for k in (1, 2, 3)]:
        print(f"\n== {view} · {name} (n {g.sum()})")
        for r, (run, _) in enumerate(RUNS):
            print(f"  {run:16s}" + "   ".join(f"{m} {v:5.1f}" for m, v in zip(METRICS, X[r, g].mean(0))))
            out.append([view, name, g.sum(), run, *(f"{v:.1f}" for v in X[r, g].mean(0))])
        for m, n in enumerate(METRICS):
            print(f"  {n:10s} A - original {ci(X[1, :, m] - X[0, :, m], g)}   B - original {ci(X[2, :, m] - X[0, :, m], g)}")

print("\n== answers: right->wrong / wrong->right")
for r in (1, 2):
    a, b = X[0, :, 0] > 0, X[r, :, 0] > 0
    print(f"  {RUNS[r][0]}: {(a & ~b).sum()} / {(~a & b).sum()}, right in both {(a & b).sum()}")

D = np.array([[distance(d[i]) for i in ids] for d in data])
S = np.array([[iv.union(d[i]["gt"]["visual"])[0][0] for i in ids] for d in data], float)
BINS = [("0-2", 0, 120), ("2-4", 120, 240), ("over 4", 240, 1e9)]


def dist(x: np.ndarray) -> str:
    return f"{100 * np.mean(x <= 2):.1f}/{100 * np.mean((x > 2) & (x <= 60)):.1f}/{100 * np.mean(x > 60):.1f} n={len(x)}"


one = ~np.isnan(D).any(0)
print(f"\n== distance precise/zone/far, {one.sum()} questions with one interval each in the three runs, by GT start in that run (min)")
for r, (run, _) in enumerate(RUNS):
    print(f"  {run:16s} all {dist(D[r, one])} | " + " | ".join(f"{l}: {dist(D[r, one & (S[r] >= lo) & (S[r] < hi)])}" for l, lo, hi in BINS))
P = np.where(np.isnan(D), np.nan, 100. * (D <= 2))
P[:, ~one] = np.nan
print("  precise A - original:", ci(P[1] - P[0], one), " B - original:", ci(P[2] - P[0], one))
for l, lo, hi in BINS:
    m = one & (S[0] >= lo) & (S[0] < hi)
    print(f"  GT originally {l} min: precise A - original {ci(P[1] - P[0], m)} (n {m.sum()})")
FAR = np.where(np.isnan(D), np.nan, 100. * (D > 60))
FAR[:, ~one] = np.nan
late = one & (S[0] >= 240)
print("  far (> 60 s) A - original: all", ci(FAR[1] - FAR[0], one), "| GT originally over 4 min", ci(FAR[1] - FAR[0], late))
print("  accuracy B - A:", ci(X[2, :, 0] - X[1, :, 0], np.ones(len(ids), bool)))
print(f"  accuracy, only the {(~keep).sum()} position / order questions: " + " / ".join(f"{X[r, ~keep, 0].mean():.1f}" for r in range(3)),
      " A - original", ci(X[1, :, 0] - X[0, :, 0], ~keep), " B - original", ci(X[2, :, 0] - X[0, :, 0], ~keep))
near = one & (np.digitize(S[0], [120, 240]) == np.digitize(S[2], [120, 240]))
print(f"  B, only questions whose GT stays in the same group of minutes (n {near.sum()}): original {dist(D[0, near])}, B {dist(D[2, near])}, precise diff {ci(P[2] - P[0], near)}")
for m, n in ((1, "IoU audio"), (2, "IoU visual")):
    print(f"  {n} by GT start in that run, all questions: " + " | ".join(
        f"{l}: " + "/".join(f"{X[r, (S[r] >= lo) & (S[r] < hi), m].mean():.1f}" for r in range(3)) for l, lo, hi in BINS))
print("  questions by GT start (original / A / B):", [[int(((S[r] >= lo) & (S[r] < hi)).sum()) for r in range(3)] for _, lo, hi in BINS])

with open(WEEK / "assets/shuffled.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["questions", "level", "n", "video", *METRICS], *out])

# ------------------------------------------------------------------ html
CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--s1:#257de0;--s2:#f47230}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--s1:#338ced;--s2:#e76624}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
.toggle{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-bottom:10px}
.toggle button{font:inherit;font-size:13px;padding:5px 12px;border:0;background:var(--bg);color:var(--muted);cursor:pointer}
.toggle button.on{background:var(--fg);color:var(--bg)}
.view{display:none}.view.on{display:block}
table{border-collapse:collapse}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted);text-align:left}
td.l{width:195px}
.cell{display:flex;align-items:center;gap:5px;width:130px}
.bar{height:14px;border-radius:0 3px 3px 0}
.v{font-variant-numeric:tabular-nums}
svg text{font:13px system-ui,sans-serif;fill:var(--fg)}svg .m{fill:var(--muted);font-size:12px}
</style></head><body>"""
NAMES = ["Original video", "A · GT in place, rest shuffled", "B · everything shuffled"]
SHOWN = [(0, "s2"), (1, "s1"), (2, "s1"), (3, "s1")]  # metric, colour: accuracy orange, grounding blue as in gt_moved
VIEWS = [("all", "All questions", np.ones(len(ids), bool)), ("clean", "Without position / order questions", keep)]
h = [CSS, "<div class='toggle'>", *(f"<button data-v='{k}'{' class=on' if k == 'all' else ''}>{n} ({m.sum()})</button>" for k, n, m in VIEWS), "</div>"]
for k, _, m in VIEWS:
    h.append(f"<div class='view{' on' if k == 'all' else ''}' data-v='{k}'><table><tr><th>Video</th>"
             + "".join(f"<th>{METRICS[i]}</th>" for i, _ in SHOWN) + "</tr>")
    for r, name in enumerate(NAMES):
        v = X[r, m].mean(0)
        h.append(f"<tr><td class='l'>{name}</td>" + "".join(
            f"<td><div class='cell'><div class='bar' style='width:{v[i] * 100 / 45:.1f}px;background:var(--{c})'></div>"
            f"<span class='v'>{v[i]:.1f}%</span></div></td>" for i, c in SHOWN) + "</tr>")
    h.append("</table></div>")
h.append("<script>document.querySelectorAll('.toggle button').forEach(b=>b.addEventListener('click',()=>{"
         "document.querySelectorAll('.toggle button,.view').forEach(el=>el.classList.toggle('on',el.dataset.v===b.dataset.v));}));"
         "</script></body></html>")
(WEEK / "assets/shuffled.html").write_text("".join(h), encoding="utf-8")

first = np.array([[(iv.union((d[i]["pred"][PARSER] or {}).get("visual")) or [[np.nan]])[0][0] for i in ids] for d in data], float)
both = ~np.isnan(first).any(0)
assert np.array_equal(S[0], S[1])  # A: the GT does not move
ROWS = [("Original and A", None), ("GT", "s1", S[0]), ("Model, original", "s2", first[0]), ("Model, A", "s2", first[1]),
        ("B, everything shuffled", None), ("GT", "s1", S[2]), ("Model, B", "s2", first[2])]
X0, W = 150, 760  # left margin, width, px
hi = max(np.percentile(r[2][both], 95) for r in ROWS if len(r) == 3)
LIM = int(np.ceil(hi / 60) * 60)
px = lambda t: X0 + (W - X0 - 60) * t / LIM  # noqa: E731
y, body, rows = 8, [], []
for r in ROWS:
    if r[1] is None:
        y += 8
        body.append(f"<text x='0' y='{y + 12}' font-weight='600' style='font-weight:600'>{r[0]}</text>")
        y += 22
        group = r[0]
        continue
    p5, q1, med, q3, p95 = np.percentile(r[2][both], [5, 25, 50, 75, 95])
    rows.append([group, r[0], both.sum(), *(f"{v:.0f}" for v in (p5, q1, med, q3, p95))])
    c = y + 11
    body.append(f"<g><title>{group} · {r[0]}: median {med:.0f} s, half of the questions between {q1:.0f} and {q3:.0f} s, 90% between {p5:.0f} and {p95:.0f} s</title>"
                f"<rect x='0' y='{y}' width='{W}' height='22' fill='transparent'/>"
                f"<text x='12' y='{c + 4}'>{r[0]}</text>"
                f"<path d='M{px(p5):.1f} {c}H{px(p95):.1f}M{px(p5):.1f} {c - 4}V{c + 4}M{px(p95):.1f} {c - 4}V{c + 4}' stroke='var(--muted)' fill='none'/>"
                f"<rect x='{px(q1):.1f}' y='{c - 8}' width='{px(q3) - px(q1):.1f}' height='16' rx='3' fill='var(--{r[1]})'/>"
                f"<path d='M{px(med):.1f} {c - 8}V{c + 8}' stroke='var(--bg)' stroke-width='3'/>"
                f"<text x='{px(p95) + 8:.1f}' y='{c + 4}' class='v'>{med:.0f} s</text></g>")
    y += 26
grid = "".join(f"<path d='M{px(t):.1f} 8V{y + 2}' stroke='var(--line)'/><text class='m' x='{px(t):.1f}' y='{y + 18}' text-anchor='middle'>{t}{' s' if t else ''}</text>"
               for t in range(0, LIM + 1, 60))
(WEEK / "assets/shuffled_box.html").write_text(f"{CSS}<svg width='{W}' height='{y + 26}'>{grid}{''.join(body)}</svg></body></html>", encoding="utf-8")
with open(WEEK / "assets/shuffled_box.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["video", "what", "n", "p5", "q1", "median", "q3", "p95"], *rows])
print("\n== start of the first visual interval, s: video, what, n, p5, q1, median, q3, p95")
for r in rows:
    print("  ", *r)
print("  all 1027 questions, GT median: original", np.median(S[0]), "B", np.median(S[2]))
print("  model start - GT start, s, paired: original", ci((first[0] - S[0]), both), " A", ci(first[1] - S[1], both), " B", ci(first[2] - S[2], both),
      "| medians", [float(np.median((first[r] - S[r])[both])) for r in range(3)])
hit = (D[0] <= 2) & (D[1] <= 2)
print("  model start, A - original:", ci(first[1] - first[0], both), "| precise in both", ci(first[1] - first[0], both & one & hit), "| the others", ci(first[1] - first[0], both & one & ~hit))
