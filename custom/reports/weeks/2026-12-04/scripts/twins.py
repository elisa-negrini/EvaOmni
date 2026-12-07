"""Twin intervals: does the model give the same interval for audio and video whatever the GT says?

Reads the scored runs (output/<run>/evaluation/results.json, per-question block "intervals"
written by custom/score.py, most tolerant parser) and writes, next to this folder:
  assets/twins.html        table + grouped bar chart, with a toggle: constrained JSON (A) / free output
  assets/twins_table.csv   both runs, per level: P(pred. twin | GT twin), P(pred. twin | GT separate)
  assets/twins_order.csv   JSON runs, one per field order: share of twins, and Hit audio / Hit
                           video computed on the twin predictions only

Definitions (custom/intervals.py; each list is merged into its union, as the authors' B.G.)
  twin          IoU(audio, video) >= 0.8   (prediction: pred_a vs pred_v; GT: GT_a vs GT_v)
  GT separate   IoU(GT_a, GT_v) <= 0.2
  Hit           IoU(pred. interval, GT of the same modality) >= 0.3  (R@0.3, Yan et al.)
  evaluable     answer given, both predicted lists non-empty, no loop (>= 10 intervals or
                cut by max_tokens) = score.py "evaluable"

Run:  python3 custom/reports/weeks/2026-12-04/scripts/twins.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
OUT = WEEK.parents[2] / "output"
ASSETS = WEEK / "assets"

TWIN, SEPARATE, HIT = 0.8, 0.2, 0.3
FREE = "qwen3omni_av_greedy_full_lp"
# the two views of the twins table (toggle in twins.html); the first one is shown by default
VIEWS = [
    ("json", "Constrained JSON", "qwen3omni_av_greedy-json_full_lp"),
    ("free", "Free output", FREE),
]
# (run, label, list written first)
ORDERS = [
    ("qwen3omni_av_greedy-json_full_lp", "A (ans-v-a)", "video"),
    ("qwen3omni_av_greedy-json_full_order-v-a-ans_lp", "B (v-a-ans)", "video"),
    ("qwen3omni_av_greedy-json_full_order-ans-a-v_lp", "A' (ans-a-v)", "audio"),
    ("qwen3omni_av_greedy-json_full_order-a-v-ans_lp", "C (a-v-ans)", "audio"),
]


def evaluable(run: str) -> list[dict]:
    qs = json.loads((OUT / run / "evaluation" / "results.json").read_text())["questions"]
    return [dict(q["intervals"], level=q["level"]) for q in qs
            if q["intervals"]["pred"] and q["intervals"]["pred"]["evaluable"]]


def is_twin(x) -> bool:
    return x["pred"]["iou"] >= TWIN


def share(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}" if n else "-"


def write(name: str, header: list[str], rows: list[list]):
    with open(ASSETS / name, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    print(f"\n== {name}\n" + (ASSETS / name).read_text())


SMALL_N = 20  # bars with fewer questions are drawn faded and marked with their n

CSS = """
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--grid:#eeeeee;--s1:#257de0;--s2:#f47230}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--grid:#262b33;--s1:#338ced;--s2:#e76624}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:15px}
.wrap{display:flex;flex-wrap:wrap;gap:24px;align-items:flex-start}
table{border-collapse:collapse;flex:1 1 320px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted)}
td.l,th.l{text-align:left}
.n{font-size:12px;color:var(--muted);margin-left:4px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:baseline}
.chart{flex:1 1 340px;max-width:460px;position:relative}
.legend{font-size:13px;color:var(--muted);margin-bottom:4px}
.legend span{margin-right:14px;white-space:nowrap}
svg text{fill:var(--muted);font-size:12px}
svg .bar{cursor:default}
svg .bar:hover{opacity:.8}
.toggle{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-bottom:6px}
.toggle button{font:inherit;font-size:13px;padding:5px 12px;border:0;background:var(--bg);color:var(--muted);cursor:pointer}
.toggle button.on{background:var(--fg);color:var(--bg)}
.run{font-size:12px;color:var(--muted);margin-bottom:10px}
.view{display:none} .view.on{display:block}
.tip{position:absolute;pointer-events:none;background:var(--bg);color:var(--fg);border:1px solid var(--line);
     border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;white-space:nowrap}
"""


def bars_svg(rows) -> str:
    """Grouped bars: per level, % of twin predictions when the GT is twin (s1) / separate (s2)."""
    W, H, L, B, T = 420, 230, 34, 26, 10
    gw = (W - L) / len(rows)
    bw, gap = 26, 2
    y = lambda p: T + (H - T - B) * (1 - p / 100)  # noqa: E731
    out = [f"<svg viewBox='0 0 {W} {H}' width='100%' role='img' "
           "aria-label='Share of twin predictions by level, GT twin vs GT separate'>"]
    for g in (0, 25, 50, 75, 100):
        out.append(f"<line x1='{L}' x2='{W}' y1='{y(g):.1f}' y2='{y(g):.1f}' stroke='var(--grid)'/>"
                   f"<text x='{L - 6}' y='{y(g) + 4:.1f}' text-anchor='end'>{g}%</text>")
    for i, (name, cells) in enumerate(rows):
        cx = L + gw * (i + 0.5)
        for j, (k, n) in enumerate(cells):
            if not n:
                continue
            p = 100 * k / n
            x0 = cx - bw - gap / 2 if j == 0 else cx + gap / 2
            top, base, r = y(p), y(0), min(4, (y(0) - y(p)) / 2)
            d = (f"M{x0:.1f},{base:.1f} V{top + r:.1f} Q{x0:.1f},{top:.1f} {x0 + r:.1f},{top:.1f} "
                 f"H{x0 + bw - r:.1f} Q{x0 + bw:.1f},{top:.1f} {x0 + bw:.1f},{top + r:.1f} V{base:.1f} Z")
            gt = "GT twin" if j == 0 else "GT separate"
            faded = " fill-opacity='0.35'" if n < SMALL_N else ""
            out.append(f"<path class='bar' d='{d}' fill='var(--s{j + 1})'{faded} "
                       f"data-tip='{name} · {gt}: {p:.1f}% twins ({k} of {n})'/>")
            if n < SMALL_N:
                out.append(f"<text x='{x0 + bw / 2:.1f}' y='{top - 5:.1f}' text-anchor='middle'>n={n}</text>")
        out.append(f"<text x='{cx:.1f}' y='{H - 8}' text-anchor='middle'>{name}</text>")
    out.append("</svg>")
    return "".join(out)


JS = """
document.querySelectorAll('.toggle button').forEach(btn=>btn.addEventListener('click',()=>{
  document.querySelectorAll('.toggle button,.view').forEach(el=>el.classList.toggle('on',el.dataset.v===btn.dataset.v));}));
document.querySelectorAll('.chart').forEach(box=>{const tip=box.querySelector('.tip');
box.querySelectorAll('.bar').forEach(b=>{
  b.addEventListener('mousemove',e=>{const r=box.getBoundingClientRect();tip.textContent=b.dataset.tip;
    tip.style.display='block';let x=e.clientX-r.left+12;if(x+tip.offsetWidth>r.width)x=e.clientX-r.left-tip.offsetWidth-12;
    tip.style.left=x+'px';tip.style.top=(e.clientY-r.top-30)+'px';});
  b.addEventListener('mouseleave',()=>tip.style.display='none');});});
"""


def table_rows(run: str):
    """[(name, [(k, n) GT twin, (k, n) GT separate])]: k twin predictions among n questions."""
    ev = evaluable(run)
    rows = []
    for name, lv in (("All", None), ("Level 1", 1), ("Level 2", 2), ("Level 3", 3)):
        xs = [x for x in ev if lv is None or x["level"] == lv]
        cells = []
        for keep in (lambda g: g >= TWIN, lambda g: g <= SEPARATE):
            g = [x for x in xs if keep(x["gt"]["iou"])]
            cells.append((sum(map(is_twin, g)), len(g)))
        rows.append((name, cells))
    return rows


def twins_table():
    sw = lambda j: f"<span class='sw' style='background:var(--s{j})'></span>"  # noqa: E731
    legend = f"<div class='legend'><span>{sw(1)}GT twin</span><span>{sw(2)}GT separate</span></div>"
    csv_rows, buttons, views = [], [], []
    for i, (key, label, run) in enumerate(VIEWS):
        rows = table_rows(run)
        csv_rows += [[label, name] + [f"{share(k, n)} (n={n})" for k, n in cells] for name, cells in rows]
        on = " class='on'" if i == 0 else ""
        buttons.append(f"<button data-v='{key}'{on}>{label}</button>")
        trs = "".join(f"<tr><td class='l'>{name}</td>"
                      + "".join(f"<td>{share(k, n)}<span class='n'>n={n}</span></td>" for k, n in cells)
                      + "</tr>" for name, cells in rows)
        table = (f"<table><tr><th class='l'></th><th>{sw(1)}P(pred. twin | GT twin) %</th>"
                 f"<th>{sw(2)}P(pred. twin | GT separate) %</th></tr>{trs}</table>")
        views.append(f"<div class='view{' on' if i == 0 else ''}' data-v='{key}'>"
                     f"<div class='run'>run <code>{run}</code></div>"
                     f"<div class='wrap'>{table}<div class='chart'>{legend}{bars_svg(rows)}"
                     f"<div class='tip'></div></div></div></div>")
    write("twins_table.csv", ["Run", "", "P(pred. twin | GT twin) %", "P(pred. twin | GT separate) %"], csv_rows)
    body = f"<div class='toggle'>{''.join(buttons)}</div>{''.join(views)}<script>{JS}</script>"
    (ASSETS / "twins.html").write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>")
    print("== twins.html written")


def twins_order():
    rows = []
    for run, label, first in ORDERS:
        ev = evaluable(run)
        tw = [x for x in ev if is_twin(x)]
        hit = lambda k: share(sum(x["pred"]["cross_iou"][k] >= HIT for x in tw), len(tw))  # noqa: E731
        rows.append([label, first, share(len(tw), len(ev)), hit("a_gt_a"), hit("v_gt_v")])
    write("twins_order.csv",
          ["JSON field order", "List written first", "Pred. twins (% of evaluable)",
           "Hit audio, IoU >= 0.3 (% of twins)", "Hit video, IoU >= 0.3 (% of twins)"], rows)


if __name__ == "__main__":
    twins_table()
    twins_order()
