"""Accuracy by grounding quality: are well-grounded answers more often right?

Runs (PunctumOmni's code, <=64 frames, their prompt, one interval written before the answer;
only the model changes): punctum3_sft, qwen3omni_base. Rescored with our scorer, parser permissive,
all 1027 questions (a missing answer counts as wrong, a missing interval as IoU 0).
Per question: IoU a / IoU v = IoU of the predicted interval with the GT audio / visual evidence
(unions, custom/intervals.py); mean IoU = (IoU a + IoU v) / 2.
Bins: 0 | 0-0.3 (both excluded) | 0.3-0.5 (0.3 included) | >= 0.5.
95% CI of each accuracy: bootstrap over videos (2000 draws), in the tooltips and in the csv.
C.G. / B.G. are not used: they already contain the accuracy.

Writes next to this folder:
  assets/acc_by_iou_{mean,audio,video}.html   one bar table per IoU
  assets/acc_by_iou.csv                       all numbers, with counts and CI
Run:  <av_env python> custom/reports/weeks/2026-12-21/scripts/acc_by_iou.py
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

MODE = "permissive"
MODELS = [("Punctum3", "punctum3_sft", "var(--s2)"), ("Qwen3-Omni", "qwen3omni_base", "var(--s1)")]
MEASURES = [("mean", "Mean IoU"), ("audio", "IoU a (audio)"), ("video", "IoU v (video)")]
BINS = [("0", lambda x: x == 0), ("0–0.3", lambda x: (x > 0) & (x < iv.HIT_IOU)),
        ("0.3–0.5", lambda x: (x >= iv.HIT_IOU) & (x < 0.5)), ("≥ 0.5", lambda x: x >= 0.5)]
ALLQ = [str(i) for i in range(1, 1028)]


def load(run: str) -> dict:
    d = {str(q["qa_id"]): q for q in json.loads((PR / run / "ours/results.json").read_text(encoding="utf-8"))["questions"]}
    acc, a, v, vid = [], [], [], []
    for q in ALLQ:
        x = d[q]
        p = x["pred"][MODE] or {"audio": [], "visual": []}
        acc.append((x["scores"][MODE] or {}).get("Acc.", 0))
        a.append(iv.iou(iv.union(p["audio"]), iv.union(x["gt"]["audio"])) or 0.0)
        v.append(iv.iou(iv.union(p["visual"]), iv.union(x["gt"]["visual"])) or 0.0)
        vid.append(str(x["video_id"]))
    a, v = np.array(a), np.array(v)
    return {"acc": np.array(acc, float), "audio": a, "video": v, "mean": (a + v) / 2, "vid": np.array(vid)}


runs = {m: load(r) for m, r, _ in MODELS}
vid = runs["Punctum3"]["vid"]
assert (vid == runs["Qwen3-Omni"]["vid"]).all()
groups = [np.where(vid == x)[0] for x in np.unique(vid)]
rng = np.random.default_rng(0)
boot = [np.concatenate([groups[j] for j in rng.choice(len(groups), len(groups))]) for _ in range(2000)]


def cell(acc, sel) -> tuple:
    z = [acc[b][sel[b]].mean() for b in boot if sel[b].any()]
    lo, hi = np.percentile(z, [2.5, 97.5])
    return 100 * acc[sel].mean(), 100 * lo, 100 * hi, int(sel.sum())


data, rows = {}, []
for key, name in MEASURES:
    for lab, test in BINS + [("all", lambda x: x >= 0)]:
        for m, _, _ in MODELS:
            c = data[key, lab, m] = cell(runs[m]["acc"], test(runs[m][key]))
            rows.append([name, lab, m, c[3], *(f"{x:.1f}" for x in c[:3])])
    for m, _, _ in MODELS:
        assert sum(data[key, lab, m][3] for lab, _ in BINS) == len(ALLQ)

ASSETS.mkdir(exist_ok=True)
with open(ASSETS / "acc_by_iou.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["measure", "IoU", "model", "questions", "Acc. (%)", "CI low", "CI high"], *rows])
print((ASSETS / "acc_by_iou.csv").read_text())

CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--s1:#257de0;--s2:#f47230}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--s1:#338ced;--s2:#e76624}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
table{border-collapse:collapse}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted);text-align:left;vertical-align:bottom}
td.l{text-align:right;color:var(--muted);padding-right:14px}
td.n{text-align:right;color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums;padding-right:24px}
th.n{text-align:right;font-size:12px;padding-right:24px}
tr.foot td{color:var(--muted);border-bottom:0}
.cell{display:flex;align-items:center;gap:5px;width:205px}
.bar{height:14px;border-radius:0 3px 3px 0}
.v{font-variant-numeric:tabular-nums;white-space:nowrap}
.cap{font-size:12px;color:var(--muted);margin:0 0 6px}
</style></head><body>"""
BAR_PX = 150  # longest bar, one scale for the three tables; the value is written right after its bar
top = max(c[0] for c in data.values())
for key, name in MEASURES:
    h = [CSS, f"<p class='cap'>Acc. by {name}</p><table><tr><th>{name}</th>"]
    h += [f"<th>{m} Acc.</th><th class='n'>questions</th>" for m, _, _ in MODELS] + ["</tr>"]
    for lab in [b for b, _ in BINS] + ["all"]:
        h.append(f"<tr{' class=foot' if lab == 'all' else ''}><td class='l'>{lab}</td>")
        for m, _, col in MODELS:
            p, lo, hi, n = data[key, lab, m]
            bar = "" if lab == "all" else f"<div class='bar' style='width:{BAR_PX * p / top:.1f}px;background:{col}'></div>"
            h.append(f"<td title='{m} · {name} {lab}: Acc. {p:.1f}%, 95% CI {lo:.1f}–{hi:.1f}% ({n} questions)'>"
                     f"<div class='cell'>{bar}<span class='v'>{p:.1f}%</span></div></td><td class='n'>{n}</td>")
        h.append("</tr>")
    h.append("</table></body></html>")
    (ASSETS / f"acc_by_iou_{key}.html").write_text("".join(h), encoding="utf-8")
