"""Necessity: what is REMOVED. Moved here from 2026-12-04/scripts/sufficiency.py on 2026-12-09.

Rows: the GT evidence removed (E3, custom/slurm/e3.sbatch) with its placebos, and a whole modality
removed (E4, custom/slurm/e4.sbatch: audio all silence / noise, frames all black / noise; the removed
modality's evidence list is not asked by the prompt, so its IoU / Hit and B.G. are shown as "–"),
and, for comparison, the modality not given at all (E4 audio only / video only, the repository
prompt for that input; no forced readout there, so p(GT) is read on the run's own answer, marked †).
Reference: qwen3omni_av_greedy_full_lp. Free output. Writes next to this folder:
  assets/necessity.csv / .html
Runs not finished yet appear as "pending" rows; rerun the script when they are.

Questions: answered in the reference and in every finished run, with a feasible placebo in every
finished placebo run (the same set for every row).

Columns (parser permissive). Every value has, in brackets, its difference from the reference on
the same questions; * = the 95% CI of that difference (bootstrap over videos) excludes 0.
  Acc.            % correct answers of the regenerated output
  p(GT)           mean probability of the correct letter, renormalised over the options: forced
                  readout (after the reference's text before its answer) on the modified input;
                  the reference's own generation for the reference row
  IoU a / IoU v   mean temporal IoU of the predicted audio / visual intervals with the GT (x 100),
                  not multiplied by correctness (authors' union IoU); failed parse = 0
  Hit a / Hit v   % of questions with that IoU >= 0.3 (R@0.3)
  B.G.            paper's B.G. (correct x min(IoU_a, IoU_v)) x 100

Run:  <av_env python> custom/reports/weeks/2026-12-14/scripts/necessity.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
OUT = CUSTOM / "output"
ASSETS = WEEK / "assets"
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402
from runinfo import load_outputs  # noqa: E402

REF = "qwen3omni_av_greedy_full_lp"
MODE = "permissive"
run = lambda w: f"qwen3omni_av-{w}_greedy_full_lp"  # noqa: E731
# (label, run or None for the reference, row class, metrics not asked by the prompt)
NA_A, NA_V = {"ioua", "hita", "bg"}, {"iouv", "hitv", "bg"}
NEC = [("Whole video (reference)", None, "base", set()),
       ("GT audio silenced", run("maskev-silence"), "mask", set()),
       ("Placebo: random audio, same lengths", run("maskrand-silence"), "plac", set()),
       ("GT video frames black", run("vmaskev-black"), "mask", set()),
       ("Placebo: random frames, same lengths", run("vmaskrand-black"), "plac", set()),
       ("Whole audio silenced", run("amaskall-silence"), "whole", NA_A),
       ("Whole audio replaced by noise", run("amaskall-noise"), "whole", NA_A),
       ("Video only: no audio input", "qwen3omni_v_greedy_full_lp", "only", NA_A),
       ("Whole video black", run("vmaskall-black"), "whole", NA_V),
       ("Whole video replaced by noise", run("vmaskall-noise"), "whole", NA_V),
       ("Audio only: no video input", "qwen3omni_a_greedy_full_lp", "only", NA_V)]

def finished(r: str) -> bool:
    return (OUT / r / "evaluation" / "results.json").is_file() and "Finished" in (OUT / r / "info.txt").read_text()


def results(r: str) -> dict:
    d = json.loads((OUT / r / "evaluation" / "results.json").read_text(encoding="utf-8"))
    return {str(q["qa_id"]): q for q in d["questions"]}


def infeasible(r: str) -> set:
    return {q for q, x in load_outputs(OUT / r).items()
            if (x.get("audio_mask") or {}).get("control_infeasible") or (x.get("video_mask") or {}).get("control_infeasible")}


ref = results(REF)
runs = {r for _, r, _, _ in NEC if r and finished(r)}
pending = sorted({r for _, r, _, _ in NEC if r} - runs)
res = {r: results(r) for r in runs}
bad = set().union(*(infeasible(r) for r in runs if "rand" in r))
Q = [q for q, x in ref.items() if x["status"] == "ok" and q not in bad
     and all(res[r][q]["status"] == "ok" for r in runs)]
print(f"questions: {len(Q)} of {len(ref)} (placebo infeasible: {len(bad)}); pending runs: {pending}")

groups = {}
for i, q in enumerate(Q):
    groups.setdefault(ref[q]["video_id"], []).append(i)
glist = list(groups.values())
rng = np.random.default_rng(0)
boot = [np.concatenate([glist[j] for j in rng.choice(len(glist), len(glist))]) for _ in range(2000)]


def per_question(r: dict, is_ref: bool) -> dict:
    v = {k: [] for k in ("acc", "pgt", "ioua", "iouv", "bg")}
    for q in Q:
        x = r[q]
        sc = x["scores"][MODE] or {}
        v["acc"].append(sc.get("Acc.", 0))
        v["bg"].append(sc.get("B.G.", 0))
        v["pgt"].append(x["probs"]["generation" if is_ref or "forced" not in x["probs"] else "forced"]["p_gt"])
        p = x["pred"][MODE] or {"audio": [], "visual": []}
        v["ioua"].append(iv.iou(iv.union(p["audio"]), iv.union(x["gt"]["audio"])) or 0.0)
        v["iouv"].append(iv.iou(iv.union(p["visual"]), iv.union(x["gt"]["visual"])) or 0.0)
    out = {k: np.array(a, float) for k, a in v.items()}
    out["hita"], out["hitv"] = (out["ioua"] >= iv.HIT_IOU).astype(float), (out["iouv"] >= iv.HIT_IOU).astype(float)
    return out


base = per_question(ref, True)


METRICS = [("Acc.", "acc", 100, ".1f"), ("p(GT)", "pgt", 1, ".3f"), ("IoU a", "ioua", 100, ".1f"),
           ("IoU v", "iouv", 100, ".1f"), ("Hit a", "hita", 100, ".1f"), ("Hit v", "hitv", 100, ".1f"),
           ("B.G.", "bg", 100, ".2f")]


def cell(v: np.ndarray, b: np.ndarray | None, scale: float, fmt: str) -> tuple[str, str]:
    """(html, csv) of one value; with b: (delta vs the reference, * if the 95% CI over videos excludes 0)."""
    val = f"{v.mean() * scale:{fmt}}"
    if b is None:
        return val, val
    d = v - b
    lo, hi = np.percentile([d[k].mean() for k in boot], [2.5, 97.5])
    sig = lo > 0 or hi < 0
    ds = f"{d.mean() * scale:+{fmt}}{'*' if sig else ''}"
    k = f"sig {'up' if d.mean() > 0 else 'down'}" if sig else ""
    return f"{val}<span class='d {k}'>({ds})</span>", f"{val} ({ds})"


def table(spec, name):
    head = ["condition"] + [m for m, *_ in METRICS]
    rows = []
    for label, r, cls, na in spec:
        if r is not None and r not in runs:
            rows.append((cls + " pend", [label, "pending"] + [""] * (len(head) - 2),
                         [label, "pending"] + [""] * (len(head) - 2)))
            continue
        v = base if r is None else per_question(res[r], False)
        cells = [("–", "–") if k in na else cell(v[k], None if r is None else base[k], s, f) for _, k, s, f in METRICS]
        if cls == "only":  # p(GT) on the run's own answer, not a forced readout
            cells[1] = (cells[1][0] + "<span class='d'>†</span>", cells[1][1] + " †")
        rows.append((cls, [label] + [h for h, _ in cells], [label] + [c for _, c in cells]))
    with (ASSETS / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(c for *_, c in rows)
    html = [CSS, f"<div class='n'>{len(Q)} questions; parser {MODE}; in brackets the difference from the whole "
                 "video, <b>*</b> = 95% CI (bootstrap over videos) excludes 0</div><table><tr>"
            + "".join(f"<th class='{'l' if i == 0 else ''}'>{h}</th>" for i, h in enumerate(head)) + "</tr>"]
    for cls, cells, _ in rows:
        html.append(f"<tr class='{cls}'>" + "".join(
            f"<td class='{'l' if i == 0 else ''}'>{c}</td>" for i, c in enumerate(cells)) + "</tr>")
    html.append("</table></body></html>")
    (ASSETS / f"{name}.html").write_text("\n".join(html), encoding="utf-8")
    print((ASSETS / f"{name}.csv").read_text())


CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#1f2328;--muted:#6b7280;--line:#e5e7eb;--base:#f3f4f6;--mask:#fce7f3;--plac:#dcfce7;--whole:#f9a8d4;--only:#e9d5ff;--up:#15803d;--down:#b91c1c;--star:#db2777}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#e6e6e6;--muted:#9ca3af;--line:#30363d;--base:#161b22;--mask:#4a1d34;--plac:#14321f;--whole:#6b2146;--only:#3b2457;--up:#4ade80;--down:#f87171;--star:#f472b6}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:15px}
.n{color:var(--muted);font-size:12px;margin:0 0 4px 2px}
table{border-collapse:collapse;width:100%}
th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted)}
td.l,th.l{text-align:left}
tr.base td{background:var(--base)} tr.mask td{background:var(--mask)} tr.plac td{background:var(--plac)} tr.whole td{background:var(--whole)} tr.only td{background:var(--only)}
tr.pend td{color:var(--muted);font-style:italic}\n.d{font-size:12px;color:var(--muted);margin-left:4px}\n.sig.up{color:var(--up);font-weight:700} .sig.down{color:var(--down);font-weight:700}\ntr.star td{font-weight:700;font-size:16px} tr.star td:first-child{box-shadow:inset 5px 0 0 var(--star)}
</style></head><body>"""

ASSETS.mkdir(exist_ok=True)
table(NEC, "necessity")
