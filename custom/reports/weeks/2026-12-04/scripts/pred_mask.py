"""Masking the model's own predicted intervals (audio + video together) vs placebo.

Reads the scored runs (output/<run>/evaluation/results.json) of custom/slurm/pmask.sbatch and
the reference qwen3omni_av_greedy_full_lp, and writes next to this folder:
  assets/pred_mask.csv        one row per condition
  assets/pred_mask.html       the same table for highlights.md (masked rows pink, placebo rows green)
and prints the checks that stay out of the page (two placebo draws, CI of the effect).

Questions: those with an answer in the reference, at least one predicted interval (so a mask)
and a feasible placebo in every run (918 of 1027).

Columns
  Acc.             % correct answers of the regenerated output, parser permissive
  p(answer)        mean probability of the REFERENCE run's answer letter on this input
                   (teacher-forced after the reference's own text; renormalised over the options)
  answer changed   % of questions whose regenerated letter differs from the reference's letter
  B.G.             paper's B.G. (correct x min(IoU_a, IoU_v)) x 100, parser permissive
Placebo rows: mean of the two draws (k1, k2).

Run:  <av_env python> custom/reports/weeks/2026-12-04/scripts/pred_mask.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
OUT = CUSTOM / "output"
ASSETS = WEEK / "assets"
REF = "qwen3omni_av_greedy_full_lp"
MODE = "permissive"
FILLS = [("silence-black", "silence + black frames"), ("noise-noise", "noise + noise frames")]


def results(run: str) -> dict:
    d = json.loads((OUT / run / "evaluation" / "results.json").read_text(encoding="utf-8"))
    return {str(q["qa_id"]): q for q in d["questions"]}


def pred_mask_info(run: str) -> dict:
    import sys
    sys.path.insert(0, str(CUSTOM))
    from runinfo import load_outputs
    return {q: r.get("pred_mask") for q, r in load_outputs(OUT / run).items()}


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


ref = results(REF)
runs = {(f, t): (f"qwen3omni_av-pmaskev-{f}_greedy_full" if t == "ev"
                 else f"qwen3omni_av-pmaskrand-{f}_greedy_full_{t}")
        for f, _ in FILLS for t in ("ev", "k1", "k2")}
res = {k: results(r) for k, r in runs.items()}
info = {k: pred_mask_info(r) for k, r in runs.items()}

Q = [q for q, r in ref.items()
     if r["status"] == "ok"
     and all(res[k][q]["status"] == "ok" for k in runs)
     and not info[(FILLS[0][0], "ev")][q]["no_pred_intervals"]
     and not any((info[k][q].get("placebo") or {}).get("control_infeasible") for k in runs)]
print(f"questions: {len(Q)} of {len(ref)}")


def row_values(r: dict) -> dict:
    acc = 100 * np.mean([(r[q]["scores"][MODE] or {}).get("Acc.", 0) for q in Q])
    bg = 100 * np.mean([(r[q]["scores"][MODE] or {}).get("B.G.", 0) for q in Q])
    return {"acc": acc, "bg": bg}


def masked_values(r: dict) -> dict:
    v = row_values(r)
    v["p"] = np.mean([r[q]["probs"]["forced"]["p_answer"] for q in Q])
    v["changed"] = 100 * np.mean([((r[q]["pred"][MODE] or {}).get("answer"))
                                  != ((ref[q]["pred"][MODE] or {}).get("answer")) for q in Q])
    v["dlogit"] = np.array([logit(r[q]["probs"]["forced"]["p_answer"])
                            - logit(r[q]["probs"]["forced"]["reference_p_answer"]) for q in Q])
    return v


rows = []
v0 = row_values(ref)
v0["p"] = np.mean([ref[q]["probs"]["generation"]["p_answer"] for q in Q])
rows.append(["No mask (reference)", f"{v0['acc']:.1f}", f"{v0['p']:.2f}", "–", f"{v0['bg']:.2f}"])

vids = {q: ref[q]["video_id"] for q in Q}
groups = {}
for i, q in enumerate(Q):
    groups.setdefault(vids[q], []).append(i)
glist = list(groups.values())
rng = np.random.default_rng(0)
boot = [np.concatenate([glist[j] for j in rng.choice(len(glist), len(glist))]) for _ in range(2000)]

for f, label in FILLS:
    ev = masked_values(res[(f, "ev")])
    k1, k2 = masked_values(res[(f, "k1")]), masked_values(res[(f, "k2")])
    rows.append([f"Predicted intervals masked, {label}", f"{ev['acc']:.1f}", f"{ev['p']:.2f}",
                 f"{ev['changed']:.1f}", f"{ev['bg']:.2f}"])
    pl = {k: (k1[k] + k2[k]) / 2 for k in ("acc", "p", "changed", "bg")}
    rows.append([f"Placebo, {label} (mean of 2 draws)", f"{pl['acc']:.1f}", f"{pl['p']:.2f}",
                 f"{pl['changed']:.1f}", f"{pl['bg']:.2f}"])
    eff = ev["dlogit"] - (k1["dlogit"] + k2["dlogit"]) / 2
    dk = k1["dlogit"] - k2["dlogit"]
    ci = lambda x: np.percentile([x[b].mean() for b in boot], [2.5, 97.5])  # noqa: E731
    print(f"{f}: dlogit mask - placebo {eff.mean():+.3f} {ci(eff).round(3)}; k1 - k2 {dk.mean():+.3f} "
          f"{ci(dk).round(3)}; k1 / k2: Acc {k1['acc']:.1f} / {k2['acc']:.1f}, p {k1['p']:.3f} / {k2['p']:.3f}, "
          f"changed {k1['changed']:.1f} / {k2['changed']:.1f}, B.G. {k1['bg']:.2f} / {k2['bg']:.2f}")

ASSETS.mkdir(exist_ok=True)
with (ASSETS / "pred_mask.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["condition", "Acc. (%)", "p(answer)", "answer changed (%)", "B.G. (%)"])
    w.writerows(rows)
print((ASSETS / "pred_mask.csv").read_text())

# HTML: same style as the other tables of this week; reference grey, masked pink, placebo green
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
head = ["condition", "Acc. (%)", "p(answer)", "answer changed", "B.G. (%)"]
html = [CSS, "<tr>" + "".join(f"<th class='{'l' if i == 0 else ''}'>{h}</th>" for i, h in enumerate(head)) + "</tr>"]
for r in rows:
    cls = "base" if r[0].startswith("No mask") else "mask" if r[0].startswith("Predicted") else "plac"
    cells = [r[0], r[1], r[2], r[3] if r[3] == "–" else r[3] + "%", r[4]]
    html.append(f"<tr class='{cls}'>" + "".join(
        f"<td class='{'l' if i == 0 else ''}'>{c}</td>" for i, c in enumerate(cells)) + "</tr>")
html.append("</table></body></html>")
(ASSETS / "pred_mask.html").write_text("\n".join(html), encoding="utf-8")
