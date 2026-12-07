"""Confidence of Qwen3-Omni on EvaOmni: tau (Yan et al.) and the reliability diagram.

Reads the scored runs (output/<run>/evaluation/results.json, block "probs.generation":
letter probabilities at the answer position, renormalised over the question's options by
custom/score.py) and writes, next to this folder:
  assets/tau_table.csv         tau + confidence summary per run, with Yan et al.'s numbers
  assets/reliability.csv       per-bin numbers of the reliability diagram
  assets/reliability.html      the reliability diagram (Plotly, data inline)

Definitions
  p(a)      probability of the letter the model wrote (renormalised over the options)
  correct   that letter == ground truth
  tau       mean over questions of |logit p(a)|, p clipped to [1e-4, 1-1e-4] (Yan et al., App. A)
  bins      10 bins with the same number of questions, by p(a)
  ECE       sum over bins of (n_bin / n) * |mean p(a) - accuracy|

Run:  <av_env python> custom/reports/weeks/2026-12-04/scripts/confidence.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
sys.path.insert(0, str(CUSTOM))
import answer_probs  # noqa: E402

OUT = CUSTOM / "output"
ASSETS = WEEK / "assets"
N_BINS = 10

# (run, short label, output format, colour) ; the first one is the reference run
RUNS = [
    ("qwen3omni_av_greedy_full_lp", "Free output", "free text, answer first", "#2563eb"),
    ("qwen3omni_av_greedy-json_full_lp", "JSON A (ans-v-a)", "JSON, answer first (paper order)", "#ea580c"),
    ("qwen3omni_av_greedy-json_full_order-ans-a-v_lp", "JSON A' (ans-a-v)", "JSON, answer first", "#16a34a"),
    ("qwen3omni_av_greedy-json_full_order-v-a-ans_lp", "JSON B (v-a-ans)", "JSON, intervals first", "#9333ea"),
]


def load(run: str) -> list[tuple[float, int]]:
    d = json.loads((OUT / run / "evaluation" / "results.json").read_text())
    rows = []
    for q in d["questions"]:
        g = ((q.get("probs") or {}).get("generation")) or {}
        if g.get("found") and g.get("p_answer") is not None:
            rows.append((g["p_answer"], int(g["answer"] == q["gt"]["answer"])))
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def equal_count_bins(rows):
    rows = sorted(rows)
    n = len(rows)
    bins = []
    for b in range(N_BINS):
        chunk = rows[b * n // N_BINS:(b + 1) * n // N_BINS]
        k = sum(c for _, c in chunk)
        lo, hi = wilson(k, len(chunk))
        bins.append({"bin": b + 1, "n": len(chunk),
                     "p_min": chunk[0][0], "p_max": chunk[-1][0],
                     "mean_p": sum(p for p, _ in chunk) / len(chunk),
                     "acc": k / len(chunk), "acc_lo": lo, "acc_hi": hi})
    return bins


def summary(rows, bins):
    n = len(rows)
    ps = sorted(p for p, _ in rows)
    med = (ps[(n - 1) // 2] + ps[n // 2]) / 2
    return {
        "n": n,
        "acc": sum(c for _, c in rows) / n,
        "tau": sum(abs(answer_probs.clipped_logit(p)) for p, _ in rows) / n,
        "mean_p": sum(ps) / n,
        "median_p": med,
        "share_p_below_0.5": sum(p < 0.5 for p in ps) / n,
        "share_p_at_least_0.9": sum(p >= 0.9 for p in ps) / n,
        "acc_p_at_least_0.9": (lambda s: sum(c for _, c in s) / len(s) if s else None)(
            [r for r in rows if r[0] >= 0.9]),
        "ece": sum(b["n"] / n * abs(b["mean_p"] - b["acc"]) for b in bins),
    }


def main():
    ASSETS.mkdir(exist_ok=True)
    data = {}
    for run, label, fmt, colour in RUNS:
        rows = load(run)
        bins = equal_count_bins(rows)
        data[run] = {"label": label, "format": fmt, "colour": colour, "rows": rows,
                     "bins": bins, "summary": summary(rows, bins)}

    # ---------------- tau table
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    with open(ASSETS / "tau_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "dataset", "options", "Acc. (%)", "tau", "median p(answer)"])
        w.writerow(["Qwen2.5-VL-7B (Yan's backbone)", "ReliaNeedle", "4", "57.2", "1.92", ""])
        w.writerow(["Yan's TGR models (8)", "ReliaNeedle", "4", "52.6-67.3", "4.6-8.8", ""])
        for run, *_ in RUNS:
            s = data[run]["summary"]
            w.writerow([f"Qwen3-Omni, {data[run]['label']}", "EvaOmni", "8",
                        pct(s["acc"]), f"{s['tau']:.2f}", f"{s['median_p']:.2f}"])
        w.writerow(["Random guess", "", "8", "12.5", "1.95", "0.125"])

    # ---------------- per-bin csv
    with open(ASSETS / "reliability.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "bin", "n", "p range", "mean p(answer)", "Acc. (%)", "95% CI"])
        for run, *_ in RUNS:
            for b in data[run]["bins"]:
                w.writerow([data[run]["label"], b["bin"], b["n"], f"{b['p_min']:.2f}-{b['p_max']:.2f}",
                            f"{b['mean_p']:.2f}", pct(b["acc"]),
                            f"{pct(b['acc_lo'])}-{pct(b['acc_hi'])}"])

    # ---------------- reliability html
    payload = {run: {"label": d["label"], "colour": d["colour"], "bins": d["bins"],
                     "ece": d["summary"]["ece"], "acc": d["summary"]["acc"],
                     "mean_p": d["summary"]["mean_p"], "median_p": d["summary"]["median_p"],
                     "p": [p for p, _ in d["rows"]]}
               for run, d in data.items()}
    html = HTML.replace("__DATA__", json.dumps(payload)).replace("__REF__", RUNS[0][0])
    (ASSETS / "reliability.html").write_text(html)

    for run, *_ in RUNS:
        s = data[run]["summary"]
        print(f"{data[run]['label']:20s} n={s['n']} acc={pct(s['acc'])} tau={s['tau']:.3f} "
              f"mean_p={s['mean_p']:.3f} median_p={s['median_p']:.3f} "
              f"p<0.5={pct(s['share_p_below_0.5'])}% p>=0.9={pct(s['share_p_at_least_0.9'])}% "
              f"acc|p>=0.9={pct(s['acc_p_at_least_0.9'])} ECE={s['ece']:.3f}")
        print("   bins mean_p:", " ".join(f"{b['mean_p']:.2f}" for b in data[run]["bins"]))
        print("   bins acc   :", " ".join(f"{b['acc']:.2f}" for b in data[run]["bins"]))


HTML = r"""<!doctype html>
<html><head><meta charset="utf-8">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
 body{font-family:system-ui,sans-serif;margin:0;padding:8px;background:#fff;color:#111}
 #ctl{font-size:13px;margin-bottom:4px} #ctl label{margin-right:12px;cursor:pointer}
</style></head><body>
<div id="ctl"></div>
<div id="plot" style="width:100%;height:600px"></div>
<script>
const D = __DATA__, REF = "__REF__";
const shown = new Set([REF]);
const ctl = document.getElementById('ctl');
ctl.append('Show: ');
for (const [run, d] of Object.entries(D)) {
  const l = document.createElement('label');
  const c = document.createElement('input'); c.type = 'checkbox'; c.checked = shown.has(run);
  c.onchange = () => { c.checked ? shown.add(run) : shown.delete(run); draw(); };
  l.append(c, ' ', d.label); l.style.color = d.colour; ctl.append(l);
}
function draw() {
  // mean and median of p(answer): vertical lines in the histogram panel only (y2 domain)
  // horizontal line: accuracy of a random guess among 8 options (calibration panel only)
  const shapes = [{type:'line', xref:'x', yref:'y', x0:0, x1:1, y0:0.125, y1:0.125,
                   line:{color:'#888', width:1.5, dash:'dot'}}];
  const annotations = [{x:0.99, y:0.125, xref:'x', yref:'y', text:'chance accuracy (1/8)',
                        showarrow:false, yanchor:'bottom', xanchor:'right',
                        font:{size:11, color:'#666'}}];
  // horizontal line (red): average accuracy of each shown run (calibration panel)
  for (const [run, d] of Object.entries(D)) {
    if (!shown.has(run)) continue;
    shapes.push({type:'line', xref:'x', yref:'y', x0:0, x1:1, y0:d.acc, y1:d.acc,
                 line:{color:'#dc2626', width:1.5, dash:'dashdot'}});
    annotations.push({x:0.01, y:d.acc, xref:'x', yref:'y', showarrow:false, yanchor:'bottom', xanchor:'left',
                      text:'average accuracy ' + d.acc.toFixed(2) + (shown.size > 1 ? ' (' + d.label + ')' : ''),
                      font:{size:11, color:'#dc2626'}});
  }
  let i = 0;
  for (const [run, d] of Object.entries(D)) {
    if (!shown.has(run)) continue;
    const yl = 1 - 0.14 * i++;
    // fixed colours (not the run's): red = mean, black = median; run name in the label if >1 run
    const tag = shown.size > 1 ? ' (' + d.label + ')' : '';
    for (const [v, col, dash, name, anchor] of [[d.mean_p, '#dc2626', 'solid', 'mean', 'right'],
                                                [d.median_p, '#111827', 'dash', 'median', 'left']]) {
      shapes.push({type:'line', xref:'x', yref:'y2 domain', x0:v, x1:v, y0:0, y1:1,
                   line:{color:col, width:2, dash:dash}});
      annotations.push({x:v, y:yl, xref:'x', yref:'y2 domain', text:name + ' ' + v.toFixed(2) + tag,
                        showarrow:false, xanchor:anchor, xshift: anchor==='right' ? -3 : 3,
                        font:{size:11, color:col}, bgcolor:'rgba(255,255,255,0.7)'});
    }
  }
  const tr = [{x:[0,1], y:[0,1], mode:'lines', line:{color:'#999', dash:'dash'},
               name:'perfect calibration', hoverinfo:'skip', xaxis:'x', yaxis:'y'}];
  for (const [run, d] of Object.entries(D)) {
    if (!shown.has(run)) continue;
    const b = d.bins;
    tr.push({x:b.map(v=>v.mean_p), y:b.map(v=>v.acc), mode:'lines+markers', name:d.label,
      line:{color:d.colour, width: run===REF?3:2}, marker:{size:8},
      error_y:{type:'data', symmetric:false, array:b.map(v=>v.acc_hi-v.acc),
               arrayminus:b.map(v=>v.acc-v.acc_lo), color:d.colour, thickness:1, width:3},
      customdata:b.map(v=>[v.bin, v.n, v.p_min, v.p_max]),
      hovertemplate:'bin %{customdata[0]} (%{customdata[1]} questions, p from %{customdata[2]:.2f} to %{customdata[3]:.2f})'
        + '<br>mean confidence %{x:.2f}<br>accuracy %{y:.2f}<extra>'+d.label+'</extra>',
      xaxis:'x', yaxis:'y'});
    tr.push({x:d.p, type:'histogram', xbins:{start:0, end:1.0001, size:0.05}, name:d.label,
      marker:{color:d.colour}, opacity: shown.size>1?0.45:0.8, showlegend:false,
      hovertemplate:'p %{x}<br>%{y} questions<extra>'+d.label+'</extra>', xaxis:'x', yaxis:'y2'});
  }
  Plotly.react('plot', tr, {
    margin:{t:10, r:10, b:12, l:60}, barmode:'overlay', showlegend:true,
    legend:{x:0.01, y:0.99, bgcolor:'rgba(255,255,255,0.8)'},
    xaxis:{title:'confidence: probability of the chosen answer, p(answer)', range:[0,1], dtick:0.1},
    yaxis:{title:'accuracy', range:[0,1], domain:[0.32,1], dtick:0.1},
    yaxis2:{title:'questions', domain:[0,0.22], anchor:'x'},
    shapes:shapes, annotations:annotations
  }, {responsive:true, displaylogo:false});
}
draw();
</script></body></html>
"""

if __name__ == "__main__":
    main()
