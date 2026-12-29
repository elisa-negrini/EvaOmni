"""Two errors behind the wrong intervals: telling the time (clock) and finding the evidence (search).

Section 4, clock. Distance in seconds between the predicted and the GT visual interval
(0 if they touch), by the minute at which the GT visual evidence starts:
  precise <= 2 s | right zone, wrong time 2-60 s | far > 60 s
Questions with exactly one GT visual interval and exactly one predicted visual interval (so the
error in seconds is well defined); timestamps without [ ] accepted (diag_no_brackets).
  clock_omni    whole video vs only the GT evidence visible (E3 keepev), the same questions in both
  clock_models  % precise for every model, each on its own questions
Also printed (not in the highlights): the same for audio, what a random interval would give,
the most repeated start times after 4 min, and the mean IoU per column.

Section 5, search. Accuracy (parser permissive) with the whole video and with only the GT evidence
visible, by level and by video length (quartiles of the questions, not of the videos).
Subgroup: the 1023 questions answered in both runs. 95% CI: bootstrap over videos.

Writes assets/clock_omni.{html,csv}, clock_models.{html,csv}, search_acc.{html,csv}
Run:  <av_env python> custom/reports/weeks/2026-12-21/scripts/clock_and_search.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
ASSETS = WEEK / "assets"
PR = Path("/nfs/data_lambda/enegrini/PunctumOmni/results/evaomni")
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402

PRECISE, ZONE = 2, 60  # seconds
BINS = [("0–2 min", 0, 120), ("2–4 min", 120, 240), ("over 4 min", 240, 1e9)]
OUTCOMES = ["Precise (≤ 2 s)", "Right zone, wrong time (2–60 s)", "Far (> 60 s)"]
rng = np.random.default_rng(0)


def load(run: str) -> dict:
    p = PR / run[2:] / "ours/results.json" if run.startswith("P:") else CUSTOM / "output" / run / "evaluation/results.json"
    return {str(q["qa_id"]): q for q in json.loads(p.read_text(encoding="utf-8"))["questions"]}


WHOLE, KEEP = load("qwen3omni_av_greedy_full_lp"), load("qwen3omni_av-keepev_greedy_full_lp")
acc = lambda x: (x["scores"]["permissive"] or {}).get("Acc.", 0)  # noqa: E731
seconds = {q: (x.get("intervals") or {}).get("video_seconds") for q, x in WHOLE.items()}


def pred(x: dict, mod: str) -> list:
    p = x["pred"].get("diag_no_brackets") or x["pred"]["permissive"]
    return iv.union(p[mod]) if p else []


def single(d: dict, mod: str) -> dict:
    """{qa_id: (GT start, GT end, pred start, pred end)} of the questions with one interval each."""
    o = {}
    for q, x in d.items():
        u, g = pred(x, mod), iv.union(x["gt"][mod])
        if len(u) == 1 and len(g) == 1:
            o[q] = (*g[0], *u[0])
    return o


dist = lambda z: max(0.0, z[0] - z[3], z[2] - z[1])  # noqa: E731


def outcome(rows: list) -> list[float]:
    """% precise, right zone, far."""
    x = np.array([dist(z) for z in rows])
    return [100 * np.mean(m) for m in (x <= PRECISE, (x > PRECISE) & (x <= ZONE), x > ZONE)]


def by_bin(s: dict, qs) -> list[list]:
    return [[s[q] for q in qs if lo <= s[q][0] < hi] for _, lo, hi in BINS]


# ------------------------------------------------------------------ clock
clock = {}
for mod in ("visual", "audio"):
    w, k = single(WHOLE, mod), single(KEEP, mod)
    qs = [q for q in w if q in k]
    clock[mod] = {n: by_bin(s, qs) for n, s in (("Whole video", w), ("Only the GT evidence visible", k))}
    print(f"\n== clock, {mod}: {len(qs)} questions with one GT and one predicted interval in both runs")
    for n, bins in clock[mod].items():
        print(f"{n}: within 10 s {100 * np.mean([dist(z) <= 10 for b in bins for z in b]):.1f}%")
        for (lab, *_), b in zip(BINS, bins):
            print(f"  {lab:11s} n={len(b)} " + " / ".join(f"{p:.1f}" for p in outcome(b))
                  + f" | mean IoU {100 * np.mean([iv.iou([[z[2], z[3]]], [[z[0], z[1]]]) or 0 for z in b]):.1f}")
    for (lab, lo, hi) in BINS:  # a random interval of the same length in the same video
        r = []
        for q in qs:
            z = w[q]
            if lo <= z[0] < hi:
                L = z[3] - z[2]
                r += [(z[0], z[1], s, s + L) for s in rng.uniform(0, max(seconds[q] - L, 0.1), 200)]
        print(f"  random interval, {lab}: " + " / ".join(f"{p:.1f}" for p in outcome(r)))

MODELS = [("Qwen3-Omni, our code", "qwen3omni_av_greedy_full_lp"),
          ("Qwen3-Omni, PunctumOmni's code, 1 FPS", "P:qwen3omni_base_fps1"),
          ("Punctum3, PunctumOmni's code, ≤64 frames", "P:punctum3_sft"),
          ("Qwen3-VL-8B, our code, video only", "qwen3vl8b_v_greedy_full_lp")]
models = {}
print("\n== clock by model, visual: precise / right zone / far")
for n, r in MODELS:
    s = single(load(r), "visual")
    models[n] = by_bin(s, s)
    late = Counter(int(z[2]) for z in s.values() if z[2] >= 240)
    top = late.most_common(5)
    print(f"{n} (n={len(s)})")
    for (lab, *_), b in zip(BINS, models[n]):
        print(f"  {lab:11s} n={len(b)} " + " / ".join(f"{p:.1f}" for p in outcome(b)))
    print(f"  starts over 4 min: 5 most common = {100 * sum(c for _, c in top) / max(1, sum(late.values())):.0f}%: "
          + ", ".join(f"{t // 60}:{t % 60:02d} x{c}" for t, c in top))

# ------------------------------------------------------------------ search
Q = [q for q in WHOLE if WHOLE[q]["status"] == "ok" and KEEP[q]["status"] == "ok"]
A = {"Whole video": np.array([acc(WHOLE[q]) for q in Q], float),
     "Only the GT evidence visible": np.array([acc(KEEP[q]) for q in Q], float)}
level = np.array([WHOLE[q]["level"] for q in Q])
T = np.array([seconds[q] for q in Q])
quart = np.digitize(T, np.quantile(T, [.25, .5, .75]))
mmss = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"  # noqa: E731
GROUPS = [("All questions", np.ones(len(Q), bool))] + [(f"Level {i}", level == i) for i in (1, 2, 3)] \
    + [(f"Video {mmss(T[quart == i].min())}–{mmss(T[quart == i].max())}", quart == i) for i in range(4)]
vid = np.array([WHOLE[q]["video_id"] for q in Q])
vg = [np.where(vid == v)[0] for v in np.unique(vid)]
boot = [np.concatenate([vg[j] for j in rng.choice(len(vg), len(vg))]) for _ in range(2000)]
ci = lambda f: "[%+.1f, %+.1f]" % tuple(np.percentile([100 * f(b) for b in boot], [2.5, 97.5]))  # noqa: E731
w, k = A.values()
print(f"\n== search: {len(Q)} questions")
search = []
for lab, s in GROUPS:
    search.append((lab, int(s.sum()), 100 * w[s].mean(), 100 * k[s].mean()))
    print(f"{lab:18s} n={s.sum():4d} whole {100 * w[s].mean():.1f} only GT {100 * k[s].mean():.1f} "
          f"diff {100 * (k - w)[s].mean():+.1f} {ci(lambda b: (k - w)[b][s[b]].mean())}")
drop = lambda a: (lambda b: a[b][quart[b] == 3].mean() - a[b][quart[b] == 0].mean())  # noqa: E731
every = np.arange(len(Q))
for n, a in (("whole", w), ("only GT", k), ("only GT - whole", k - w)):
    print(f"longest - shortest, {n}: {100 * drop(a)(every):+.1f} {ci(drop(a))}")
print("whole video, Acc. by level within each length group:",
      [[round(100 * w[(quart == i) & (level == j)].mean(), 1) for j in (1, 2, 3)] for i in range(4)])

# ------------------------------------------------------------------ html / csv
CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--s1:#257de0;--s2:#f47230}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--s1:#338ced;--s2:#e76624}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
table{border-collapse:collapse}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted);text-align:left;vertical-align:bottom}
td.l{padding-right:14px}
td.n,th.n{text-align:right;color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums;padding-right:24px}
tr.foot td{color:var(--muted);border-bottom:0}
tr.sep td{border-top:2px solid var(--muted)}
.gap{border-left:2px solid var(--muted)}
.cell{display:flex;align-items:center;gap:5px}
.bar{height:14px;border-radius:0 3px 3px 0}
.v{font-variant-numeric:tabular-nums;white-space:nowrap}
</style></head><body><table>"""


def cell(p: float, col: str, px: float, width: int, cls: str = "") -> str:
    """Bar of p% (px pixels per point), the value right after its end."""
    return (f"<td{cls}><div class='cell' style='width:{width}px'><div class='bar' style='width:{p * px:.1f}px;background:{col}'>"
            f"</div><span class='v'>{p:.1f}%</span></div></td>")


def write(name: str, html: list[str], rows: list[list]) -> None:
    (ASSETS / f"{name}.html").write_text("".join([CSS, *html, "</table></body></html>"]), encoding="utf-8")
    with open(ASSETS / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


COL = ["var(--s1)", "var(--s2)"]
gap = lambda i, j: " class='gap'" if j == 0 and i else ""  # noqa: E731
v = clock["visual"]
h = ["<tr><th></th>"] + [f"<th colspan=3{gap(i, 0)}>{n}</th>" for i, n in enumerate(v)] + ["</tr><tr><th>GT starts at</th>"]
h += [f"<th{gap(i, j)}>{lab}</th>" for i in range(2) for j, (lab, *_) in enumerate(BINS)] + ["</tr>"]
res = {n: [outcome(b) for b in bins] for n, bins in v.items()}
for o, lab in enumerate(OUTCOMES):
    h += [f"<tr><td class='l'>{lab}</td>"]
    h += [cell(res[n][j][o], COL[i], .8, 125, gap(i, j)) for i, n in enumerate(v) for j in range(3)] + ["</tr>"]
h += ["<tr class='foot'><td class='l'>questions</td>"]
h += [f"<td{gap(i, j)}>{len(v[n][j])}</td>" for i, n in enumerate(v) for j in range(3)] + ["</tr>"]
write("clock_omni", h, [["input", "GT starts at", "questions", *OUTCOMES]]
      + [[n, lab, len(v[n][j]), *(f"{p:.1f}" for p in res[n][j])] for n in v for j, (lab, *_) in enumerate(BINS)])

p = models["Punctum3, PunctumOmni's code, ≤64 frames"]  # same chart as clock_omni, whole video only
h = ["<tr><th></th><th colspan=3>Whole video</th></tr><tr><th>GT starts at</th>"] + [f"<th>{lab}</th>" for lab, *_ in BINS] + ["</tr>"]
for o, lab in enumerate(OUTCOMES):
    h += [f"<tr><td class='l'>{lab}</td>"] + [cell(outcome(b)[o], COL[0], .8, 125) for b in p] + ["</tr>"]
h += ["<tr class='foot'><td class='l'>questions</td>"] + [f"<td>{len(b)}</td>" for b in p] + ["</tr>"]
write("clock_punctum", h, [["GT starts at", "questions", *OUTCOMES]]
      + [[lab, len(b), *(f"{x:.1f}" for x in outcome(b))] for (lab, *_), b in zip(BINS, p)])

h = ["<tr><th>Precise (≤ 2 s), GT starts at</th>"] + [f"<th>{lab}</th>" for lab, *_ in BINS] + ["<th class='n'>questions</th></tr>"]
for n, bins in models.items():
    h += [f"<tr><td class='l'>{n}</td>"] + [cell(outcome(b)[0], COL[0], 1.2, 140) for b in bins]
    h += [f"<td class='n'>{' / '.join(str(len(b)) for b in bins)}</td></tr>"]
write("clock_models", h, [["model", "GT starts at", "questions", *OUTCOMES]]
      + [[n, lab, len(b), *(f"{p:.1f}" for p in outcome(b))] for n, bins in models.items() for (lab, *_), b in zip(BINS, bins)])

h = ["<tr><th>Acc.</th>"] + [f"<th>{n}</th>" for n in A] + ["<th class='n'>questions</th></tr>"]
for i, (lab, n, a, b) in enumerate(search):
    h += [f"<tr{' class=sep' if i in (1, 4) else ''}><td class='l'>{lab}</td>", cell(a, COL[0], 2.5, 205), cell(b, COL[1], 2.5, 205),
          f"<td class='n'>{n}</td></tr>"]
write("search_acc", h, [["group", "questions", "Acc. whole video", "Acc. only GT evidence visible"]]
      + [[lab, n, f"{a:.1f}", f"{b:.1f}"] for lab, n, a, b in search])
