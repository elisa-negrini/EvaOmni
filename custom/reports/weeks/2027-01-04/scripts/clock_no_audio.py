"""Grounding by where the evidence starts: Qwen3-Omni without the real audio.

Update of 2026-12-21, section 4 (scripts/clock_and_search.py, table clock_models), same measure:
distance in seconds between the predicted and the GT VISUAL interval (0 if they touch), precise <= 2 s,
by the minute at which the GT visual evidence starts. Questions with exactly one GT and one predicted
visual interval; timestamps without [ ] accepted (diag_no_brackets). Each model on its own questions.
New rows: Qwen3-Omni with the video only, with the whole audio silent, with the whole audio noise.

Also printed (not in the highlights):
  - the prompt control: real audio, but the prompt asks only for the visual evidence, as in the
    silence / noise runs (av-askv); same measure
  - all Qwen3-Omni (our code) runs on the questions they have in common
  - the median length of the predicted interval (a longer interval touches the GT more easily)

Also in the highlights: the same measure for the audio interval against the GT audio (clock_audio), and
audio and visual together for Qwen3-Omni, our code (clock_joint): share of the questions with one GT and
one predicted interval in both modalities where both / only visual / only audio / neither are precise.

Writes assets/clock_{models,audio,joint}.{html,csv}. assets/clock_omni.{html,csv} are copies from 2026-12-21.
Run:  <av_env python> custom/reports/weeks/2027-01-04/scripts/clock_no_audio.py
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
PR = Path("/nfs/data_lambda/enegrini/PunctumOmni/results/evaomni")
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402

PRECISE, ZONE = 2, 60  # seconds
BINS = [("0–2 min", 0, 120), ("2–4 min", 120, 240), ("over 4 min", 240, 1e9)]
OUTCOMES = ["Precise (≤ 2 s)", "Right zone, wrong time (2–60 s)", "Far (> 60 s)"]
MODELS = [  # label, run, new this week
    ("Qwen3-Omni, our code", "qwen3omni_av_greedy_full_lp", False),
    ("Qwen3-Omni, our code, video only", "qwen3omni_v_greedy_full_lp", True),
    ("Qwen3-Omni, our code, video + silent audio", "qwen3omni_av-amaskall-silence_greedy_full_lp", True),
    ("Qwen3-Omni, our code, video + noise audio", "qwen3omni_av-amaskall-noise_greedy_full_lp", True),
    ("Qwen3-Omni, PunctumOmni's code, 1 FPS", "P:qwen3omni_base_fps1", False),
    ("Punctum3, PunctumOmni's code, ≤64 frames", "P:punctum3_sft", False),
    ("Qwen3-VL-8B, our code, video only", "qwen3vl8b_v_greedy_full_lp", False)]
CONTROLS = [("Prompt control, answer first", "qwen3omni_av-askv-ansfirst_greedy_full_lp"),
            ("Prompt control, answer last", "qwen3omni_av-askv-anslast_greedy_full_lp")]


def load(run: str) -> dict:
    p = PR / run[2:] / "ours/results.json" if run.startswith("P:") else CUSTOM / "output" / run / "evaluation/results.json"
    return {str(q["qa_id"]): q for q in json.loads(p.read_text(encoding="utf-8"))["questions"]}


def single(d: dict, mod: str) -> dict:
    """{qa_id: (GT start, GT end, pred start, pred end)} of the questions with one interval each."""
    o = {}
    for q, x in d.items():
        p = x["pred"].get("diag_no_brackets") or x["pred"]["permissive"]
        u, g = iv.union(p[mod]) if p else [], iv.union(x["gt"][mod])
        if len(u) == 1 and len(g) == 1:
            o[q] = (*g[0], *u[0])
    return o


def dist(z) -> float:
    return max(0.0, z[0] - z[3], z[2] - z[1])


def outcome(rows: list) -> list[float]:
    """% precise, right zone, far."""
    x = np.array([dist(z) for z in rows])
    return [100 * np.mean(m) for m in (x <= PRECISE, (x > PRECISE) & (x <= ZONE), x > ZONE)]


def by_bin(s: dict, qs) -> list[list]:
    return [[s[q] for q in qs if lo <= s[q][0] < hi] for _, lo, hi in BINS]


def show(n: str, bins: list[list]) -> None:
    print(f"{n:45s} " + " | ".join(f"{'/'.join(f'{p:.1f}' for p in outcome(b))} n={len(b)} len={np.median([z[3] - z[2] for z in b]):.0f}s"
                                   for b in bins))


runs = {n: load(r) for n, r, _ in MODELS} | {n: load(r) for n, r in CONTROLS}
vis = {n: single(d, "visual") for n, d in runs.items()}
models = {n: by_bin(vis[n], vis[n]) for n, *_ in MODELS}
print("== visual, precise/right zone/far, n, median predicted length; GT at 0-2 | 2-4 | over 4 min")
for n in runs:
    show(n, by_bin(vis[n], vis[n]))
omni = [n for n in runs if n.startswith(("Qwen3-Omni, our", "Prompt"))]
common = [q for q in vis[omni[0]] if all(q in vis[n] for n in omni)]
print(f"\n== the same, on the {len(common)} questions in common to these runs")
for n in omni:
    show(n, by_bin(vis[n], common))

print("\n== audio interval vs GT audio, by GT audio start")
audio = {}
for n, d in runs.items():
    if a := single(d, "audio"):
        audio[n] = by_bin(a, a)
        show(n, audio[n])
print("\n== one GT and one predicted interval in both modalities, by GT visual start: % both / only visual / only audio / none precise")
BOTH = [("Both", (True, True)), ("Only visual", (True, False)), ("Only audio", (False, True)), ("Neither", (False, False))]
joint = {}  # {run: [(questions, [% of each BOTH outcome]) per bin]}
for n, d in runs.items():
    a, v = single(d, "audio"), vis[n]
    if a:
        joint[n] = []
        for _, lo, hi in BINS:
            r = [(dist(v[q]) <= PRECISE, dist(a[q]) <= PRECISE) for q in v if q in a and lo <= v[q][0] < hi]
            joint[n].append((len(r), [100 * r.count(k) / len(r) for _, k in BOTH]))
        print(f"{n:45s} " + " | ".join("/".join(f"{p:.1f}" for p in ps) + f" n={m}" for m, ps in joint[n]))

# ------------------------------------------------------------------ html / csv
CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--s1:#257de0;--new:#fff3c4;--tag:#8a5a00}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--s1:#338ced;--new:#3d3212;--tag:#f5c542}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
table{border-collapse:collapse}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted);text-align:left;vertical-align:bottom}
td.l{padding-right:14px}
td.n,th.n{text-align:right;color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums;padding-right:24px}
tr.new td{background:var(--new)}
tr.new td.l{font-weight:600;box-shadow:inset 4px 0 0 var(--tag)}
.tag{color:var(--tag);font-size:11px;font-weight:700;margin-left:8px}
.cell{display:flex;align-items:center;gap:5px}
.bar{height:14px;border-radius:0 3px 3px 0;background:var(--s1)}
.v{font-variant-numeric:tabular-nums;white-space:nowrap}
</style></head><body><table>"""


def cell(p: float) -> str:
    return (f"<td><div class='cell' style='width:140px'><div class='bar' style='width:{p * 1.2:.1f}px'></div>"
            f"<span class='v'>{p:.1f}%</span></div></td>")


def write(name: str, h: list[str], rows: list[list]) -> None:
    (ASSETS / f"{name}.html").write_text("".join([CSS, *h]) + "</table></body></html>", encoding="utf-8")
    with open(ASSETS / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def precise_table(name: str, first: str, data: dict, new: set) -> None:
    """One row per model, % precise per column."""
    h = [f"<tr><th>{first}</th>"] + [f"<th>{lab}</th>" for lab, *_ in BINS] + ["<th class='n'>questions</th></tr>"]
    for n, bins in data.items():
        h += [f"<tr{' class=new' if n in new else ''}><td class='l'>{n}{'<span class=tag>NEW</span>' if n in new else ''}</td>"]
        h += [cell(outcome(b)[0]) for b in bins]
        h += [f"<td class='n'>{' / '.join(str(len(b)) for b in bins)}</td></tr>"]
    write(name, h, [["model", "GT starts at", "questions", *OUTCOMES]] + [
        [n, lab, len(b), *(f"{p:.1f}" for p in outcome(b))] for n, bins in data.items() for (lab, *_), b in zip(BINS, bins)])


precise_table("clock_models", "Precise (≤ 2 s), GT starts at", models, {n for n, _, new in MODELS if new})
precise_table("clock_audio", "Precise audio (≤ 2 s), GT audio starts at", {n: audio[n] for n, *_ in MODELS if n in audio}, set())

J = joint[MODELS[0][0]]
h = ["<tr><th>Precise (≤ 2 s), GT visual starts at</th>"] + [f"<th>{lab}</th>" for lab, *_ in BINS] + ["</tr>"]
for k, (lab, _) in enumerate(BOTH):
    h += [f"<tr><td class='l'>{lab}</td>"] + [cell(ps[k]) for _, ps in J] + ["</tr>"]
h += ["<tr><td class='l' style='color:var(--muted)'>questions</td>"] + [f"<td style='color:var(--muted)'>{m}</td>" for m, _ in J] + ["</tr>"]
write("clock_joint", h, [["GT visual starts at", "questions", *(lab for lab, _ in BOTH)]]
      + [[lab, m, *(f"{p:.1f}" for p in ps)] for (lab, *_), (m, ps) in zip(BINS, J)])
