"""E4 (modalities, Qwen3-Omni) and E5 (Qwen3-VL-8B, a model without audio): plots + tables.

Writes next to this folder, each as .html (plot + table, free output / constrained JSON toggle)
and .csv (the table, both formats):
  modality_ladder   Acc. with one input available: the other omitted (own prompt) vs present but
                    blank (silence / black) or noise (video_audio prompt without the blank list)
  complementarity   questions grouped by audio-only and video-only right/wrong: share, Acc. with
                    audio + video, chance, share of all questions right with audio + video; next to
                    it a three-set diagram that colours the clicked row
  one_list          the prompt asks for both lists (4 field orders) or for one list only
                    (answer first / last): Acc., IoU and Hit of each modality
  vl_vs_omni        same input, two models: Acc., C.G., mean p(answer)
  deaf_audio        the audio grounding of a model that cannot hear, with copy baselines
  vl_agreement      video only: Qwen3-Omni right/wrong x Qwen3-VL right/wrong

Parsers: Acc. and C.G. are the scorer's permissive values (all 1027 questions, failed = 0), as
in RUNS.md. Interval metrics use the tolerant parser (diag_no_brackets: timestamps without the
square brackets are accepted), so a format error does not count as a wrong localisation.
  IoU      authors' union IoU of the predicted and GT intervals of one modality (x 100)
  Hit      % of questions with that IoU >= 0.3
  B.G.     correct x min(IoU audio, IoU video) (x 100), the authors' formula
  twins    % of questions with IoU(predicted audio, predicted video) >= 0.8 (both lists non-empty)
Questions for the per-question tables: answered (status ok) in every run of that table.
Run:  <av_env python> custom/reports/weeks/2026-12-14/scripts/e4_e5.py
"""
from __future__ import annotations

import csv
import json
import sys
from html import escape
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
OUT = CUSTOM / "output"
ASSETS = WEEK / "assets"
sys.path.insert(0, str(CUSTOM))
import score  # noqa: E402

temporal_iou = score.eval_example.temporal_iou
TOL = "diag_no_brackets"
FMTS = (("free", "Free output", ""), ("json", "Constrained JSON", "-json"))
O = lambda kind, fmt: f"qwen3omni_{kind}_greedy{fmt}_full_lp"          # noqa: E731  a / v / t
OA = lambda kind, fmt: f"qwen3omni_av-{kind}_greedy{fmt}_full_lp"      # noqa: E731  av variants
VL = lambda kind, fmt: f"qwen3vl8b_{kind}_greedy{fmt}_full_lp"         # noqa: E731
_cache: dict[str, dict] = {}


def load(run: str) -> dict:
    if run not in _cache:
        _cache[run] = json.loads((OUT / run / "evaluation" / "results.json").read_text(encoding="utf-8"))
    return _cache[run]


def exists(run: str) -> bool:
    return (OUT / run / "evaluation" / "results.json").is_file()


def overall(run: str, metric: str) -> float:
    return load(run)["summary"]["permissive"]["Overall"][metric]


def qs(run: str) -> dict:
    return {str(q["qa_id"]): q for q in load(run)["questions"]}


def common(*runs) -> list[str]:
    sets = [{k for k, q in qs(r).items() if q["status"] == "ok"} for r in runs]
    return sorted(set.intersection(*sets), key=int)


def correct(q) -> int:
    return int(((q["scores"].get("permissive") or {}).get("Acc.") or 0) == 1)


def pred(q) -> dict:
    return q["pred"].get(TOL) or {"answer": None, "audio": [], "visual": []}


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def p_ans(q) -> float:
    return ((q.get("probs") or {}).get("generation") or {}).get("p_answer", float("nan"))


def f1(x, nd=1) -> str:
    return "–" if x is None or x != x else f"{x:.{nd}f}"


# ------------------------------------------------------------------ HTML helpers
CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--grid:#eeeeee;--base:#f3f4f6;
--s1:#257de0;--s2:#f47230;--s3:#2a9d8f;--s4:#9b5de5}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--grid:#262b33;--base:#161b22;
--s1:#338ced;--s2:#e76624;--s3:#3fb8a8;--s4:#b07cf0}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
.toggle{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-bottom:8px}
.toggle button{font:inherit;font-size:13px;padding:5px 12px;border:0;background:var(--bg);color:var(--muted);cursor:pointer}
.toggle button.on{background:var(--fg);color:var(--bg)}
.view{display:none}.view.on{display:block}
.cap{font-size:12px;color:var(--muted);margin:0 0 6px}
.legend{font-size:12px;color:var(--muted);margin:2px 0 4px}
.legend span{margin-right:14px;white-space:nowrap}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
svg text{fill:var(--muted);font-size:12px} svg text.lab{fill:var(--fg)}
table{border-collapse:collapse;margin-top:10px}
th,td{padding:5px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;font-size:12px;color:var(--muted);vertical-align:bottom}
td.l,th.l{text-align:left} tr.base td{background:var(--base)}
</style></head><body>"""
JS = """<script>document.querySelectorAll('.toggle button').forEach(b=>b.addEventListener('click',()=>{
document.querySelectorAll('.toggle button,.view').forEach(el=>el.classList.toggle('on',el.dataset.v===b.dataset.v));}));
</script></body></html>"""


def legend(series) -> str:
    return "<div class='legend'>" + "".join(
        f"<span><span class='sw' style='background:{c}'></span>{escape(n)}</span>" for n, c, *_ in series) + "</div>"


def ticks(vmax: float) -> list[float]:
    for step in (1, 2, 5, 10, 20, 25, 50):
        if vmax / step <= 6:
            return [i * step for i in range(int(vmax // step) + 1)]
    return [0, vmax]


def hbars(labels, series, vmax, unit="%", lw=230, w=470) -> str:
    """Grouped horizontal bars. series: [(name, color, values)], None = not applicable."""
    bh, gap = 13, 10
    gh = bh * len(series) + gap
    h = 24 + gh * len(labels)
    x = lambda v: lw + w * v / vmax  # noqa: E731
    out = [legend(series), f"<svg viewBox='0 0 {lw + w + 50} {h}' width='100%' style='max-width:{lw + w + 50}px'>"]
    for t in ticks(vmax):
        out.append(f"<line x1='{x(t):.1f}' x2='{x(t):.1f}' y1='0' y2='{h - 18}' stroke='var(--grid)'/>"
                   f"<text x='{x(t):.1f}' y='{h - 4}' text-anchor='middle'>{t:g}{unit}</text>")
    for i, lab in enumerate(labels):
        y0 = 4 + i * gh
        out.append(f"<text class='lab' x='{lw - 8}' y='{y0 + gh / 2}' text-anchor='end'>{escape(lab)}</text>")
        for j, (name, col, vals) in enumerate(series):
            v = vals[i]
            y = y0 + j * bh
            if v is None or v != v:
                out.append(f"<text x='{lw + 4}' y='{y + bh - 3}'>–</text>")
                continue
            out.append(f"<rect x='{lw}' y='{y}' width='{max(0.5, x(v) - lw):.1f}' height='{bh - 2}' rx='2' fill='{col}'>"
                       f"<title>{escape(lab)} · {escape(name)}: {v:.1f}{unit}</title></rect>"
                       f"<text x='{x(v) + 4:.1f}' y='{y + bh - 3}'>{v:.1f}</text>")
    out.append("</svg>")
    return "".join(out)


def dots(labels, series, vmax, lines=(), unit="%", lw=150, w=520) -> str:
    """Dot plot, one row per label. series: [(name, color, shape, values)]; lines: [(value, label)]."""
    rh = 30
    h = 30 + rh * len(labels)
    x = lambda v: lw + w * v / vmax  # noqa: E731
    out = [legend(series), f"<svg viewBox='0 0 {lw + w + 40} {h}' width='100%' style='max-width:{lw + w + 40}px'>"]
    for t in ticks(vmax):
        out.append(f"<line x1='{x(t):.1f}' x2='{x(t):.1f}' y1='14' y2='{h - 18}' stroke='var(--grid)'/>"
                   f"<text x='{x(t):.1f}' y='{h - 4}' text-anchor='middle'>{t:g}{unit}</text>")
    for v, lab in lines:
        out.append(f"<line x1='{x(v):.1f}' x2='{x(v):.1f}' y1='12' y2='{h - 18}' stroke='var(--fg)' stroke-dasharray='4 3'/>"
                   f"<text x='{x(v):.1f}' y='10' text-anchor='middle' class='lab'>{escape(lab)} {v:.1f}</text>")
    for i, lab in enumerate(labels):
        y = 18 + rh * i + rh / 2
        out.append(f"<line x1='{lw}' x2='{lw + w}' y1='{y}' y2='{y}' stroke='var(--line)'/>"
                   f"<text class='lab' x='{lw - 8}' y='{y + 4}' text-anchor='end'>{escape(lab)}</text>")
        for name, col, shape, vals in series:
            v = vals[i]
            if v is None or v != v:
                continue
            tip = f"<title>{escape(lab)} · {escape(name)}: {v:.1f}{unit}</title>"
            if shape == "circle":
                out.append(f"<circle cx='{x(v):.1f}' cy='{y}' r='6' fill='{col}'>{tip}</circle>")
            elif shape == "square":
                out.append(f"<rect x='{x(v) - 5.5:.1f}' y='{y - 5.5}' width='11' height='11' fill='{col}'>{tip}</rect>")
            else:
                out.append(f"<path d='M{x(v):.1f},{y - 7} l7,12 h-14 z' fill='{col}'>{tip}</path>")
    out.append("</svg>")
    return "".join(out)


def table(head, rows, classes=None) -> str:
    classes = classes or [""] * len(rows)
    h = ["<table><tr>" + "".join(f"<th class='{'l' if i == 0 else ''}'>{escape(c)}</th>" for i, c in enumerate(head)) + "</tr>"]
    for cls, r in zip(classes, rows):
        h.append(f"<tr class='{cls}'>" + "".join(f"<td class='{'l' if i == 0 else ''}'>{escape(str(c))}</td>"
                                                for i, c in enumerate(r)) + "</tr>")
    return "".join(h) + "</table>"


def page(name: str, views: list[tuple[str, str, str]], csv_head: list[str], csv_rows: list[list]):
    """views: [(key, button label, html)]; one CSV with a 'format' first column."""
    h = [CSS, "<div class='toggle'>"]
    h += [f"<button data-v='{k}'{' class=on' if i == 0 else ''}>{escape(b)}</button>" for i, (k, b, _) in enumerate(views)]
    h.append("</div>")
    h += [f"<div class='view{' on' if i == 0 else ''}' data-v='{k}'>{body}</div>" for i, (k, _, body) in enumerate(views)]
    h.append(JS)
    (ASSETS / f"{name}.html").write_text("".join(h), encoding="utf-8")
    with (ASSETS / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([csv_head, *csv_rows])
    print(f"\n== {name}\n" + (ASSETS / f"{name}.csv").read_text())


# ------------------------------------------------------------------ 1. modality ladder
def modality_ladder():
    views, rows_csv = [], []
    chance = 100 * mean(1 / score.n_options(r) for r in json.load(open(CUSTOM.parent / "data/test_file.json")))
    for key, label, fx in FMTS:
        spec = [("Audio only", O("a", fx), OA("vmaskall-black", fx), OA("vmaskall-noise", fx)),
                ("Video only", O("v", fx), OA("amaskall-silence", fx), OA("amaskall-noise", fx)),
                ("Text only", O("t", fx), OA("maskall", fx) if key == "free" else None, None)]
        acc = lambda r: overall(r, "Acc.") if r and exists(r) else None  # noqa: E731
        vals = [[acc(r) for r in s[1:]] for s in spec]
        ceil = overall(O("av", fx), "Acc.")
        series = [("other input omitted (own prompt)", "var(--s1)", "circle", [v[0] for v in vals]),
                  ("other input present, blank (silence / black)", "var(--s2)", "square", [v[1] for v in vals]),
                  ("other input present, noise", "var(--s4)", "triangle", [v[2] for v in vals])]
        plot = dots([s[0] for s in spec], series, 35, lines=[(ceil, "video + audio"), (chance, "chance")])
        head = ["available input", "other input omitted (own prompt)", "other present, blank (silence / black)",
                "other present, noise"]
        rows = [[s[0]] + [f1(v) for v in vv] for s, vv in zip(spec, vals)] + [["Video + audio (both)", f1(ceil), "", ""]]
        cap = (f"<p class='cap'>Acc. (%), parser permissive, all 1027 questions. Text only, blank = both inputs blank "
               f"(audio silent, frames black, prompt asking both lists), free output only.</p>")
        views.append((key, label, cap + plot + table(head, rows, [""] * 3 + ["base"])))
        rows_csv += [[label] + r for r in rows]
    page("modality_ladder", views, ["format", *head], rows_csv)


# ------------------------------------------------------------------ 2. complementarity (table + sets)
VENN_CSS = """<style>
.cw{display:flex;flex-wrap:wrap;gap:22px;align-items:flex-start}
.cw table{margin-top:0} .cw .tabs{flex:0 1 auto;max-width:640px} .cw .tabs .cap{margin:14px 0 6px} .cw tr.pick{cursor:pointer} .cw tr.pick:hover td{background:var(--base)}
.cw tr.sel td{background:var(--base);font-weight:600} .cw tr.sel td:first-child{box-shadow:inset 4px 0 0 var(--s3)}
.venn{flex:0 1 430px;margin-left:6cm} .venn .rg rect{fill:var(--grid);transition:fill .15s}
.venn .rg{cursor:pointer} .venn text{pointer-events:none} .venn text.pct{fill:var(--fg);font-size:13px;font-weight:600}
.venn text.set{font-size:12px;font-weight:600} .venn text.sub{fill:var(--fg);font-size:12px}
.vcap{font-size:12px;color:var(--muted);max-width:420px;margin-top:2px}
.vcap b{color:var(--fg)} .key{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 6px}
</style>"""
VENN_JS = """<script>
const DARK='var(--s3)', LIGHT='#f6c9a8';
document.querySelectorAll('.cw').forEach(w=>{
  const cap=w.querySelector('.vcap');
  function pick(k){
    w.querySelectorAll('tr.pick').forEach(r=>r.classList.toggle('sel',r.dataset.k===k));
    const r=w.querySelector("tr.pick[data-k='"+k+"']");
    w.querySelectorAll('.rg').forEach(g=>{const z=g.dataset.k.split(' '), on=(z[0]+' '+z[1]===k);
      g.querySelector('rect').style.fill=on?(z[2]==='1'?DARK:LIGHT):'';
      w.querySelector(".sub[data-k='"+g.dataset.k+"']").textContent=on?'('+(z[2]==='1'?r.dataset.inyes:r.dataset.inno)+'%)':'';});
    cap.innerHTML='<b>'+r.dataset.name+'</b>: '+r.dataset.share+'% of all questions ='+
      '<span class=key style=background:'+DARK+'></span>'+r.dataset.yes+'% right with audio + video +'+
      '<span class=key style=background:'+LIGHT+'></span>'+r.dataset.no+'% wrong with audio + video.'+
      '<br>In brackets: the same, within the group ('+r.dataset.inyes+'% right, '+r.dataset.inno+'% wrong).';}
  w.querySelectorAll('tr.pick').forEach(r=>r.addEventListener('click',()=>pick(r.dataset.k)));
  w.querySelectorAll('.rg').forEach(g=>g.addEventListener('click',()=>{const z=g.dataset.k.split(' ');pick(z[0]+' '+z[1]);}));
  pick('1 1');});
</script>"""


def venn_svg(pfx: str, pct: dict) -> str:
    """Three sets: right with audio alone (A), with video alone (V), with audio + video (X).
    pct[(a, v, x)] = % of the questions in that region. Regions = rects clipped / masked by circles."""
    W, H, R = 430, 345, 92
    C = {"A": (165, 135), "V": (265, 135), "X": (215, 220)}
    d = [f"<clipPath id='{pfx}c{k}'><circle cx='{x}' cy='{y}' r='{R}'/></clipPath>"
         f"<mask id='{pfx}m{k}'><rect width='{W}' height='{H}' fill='white'/><circle cx='{x}' cy='{y}' r='{R}' fill='black'/></mask>"
         for k, (x, y) in C.items()]
    out = [f"<svg viewBox='0 0 {W} {H}' width='100%'><defs>{''.join(d)}</defs>"]
    for a in (0, 1):
        for v in (0, 1):
            for x in (0, 1):
                inner = f"<rect width='{W}' height='{H}'/>"
                for k, on in (("A", a), ("V", v), ("X", x)):
                    inner = (f"<g clip-path='url(#{pfx}c{k})'>{inner}</g>" if on
                             else f"<g mask='url(#{pfx}m{k})'>{inner}</g>")
                out.append(f"<g class='rg' data-k='{a} {v} {x}'><title>{pct[(a, v, x)]:.1f}% of the questions</title>{inner}</g>")
    cols = {"A": "var(--s1)", "V": "var(--s2)", "X": "var(--s3)"}
    for k, (x, y) in C.items():
        out.append(f"<circle cx='{x}' cy='{y}' r='{R}' fill='none' stroke='{cols[k]}' stroke-width='2.5' pointer-events='none'/>")
    pos = {(1, 0, 0): (118, 112), (0, 1, 0): (312, 112), (1, 1, 0): (215, 92), (1, 0, 1): (152, 205),
           (0, 1, 1): (278, 205), (1, 1, 1): (215, 160), (0, 0, 1): (215, 275)}
    for k, (x, y) in pos.items():
        out.append(f"<text class='pct' x='{x}' y='{y}' text-anchor='middle'>{pct[k]:.1f}%</text>"
                   f"<text class='sub' data-k='{k[0]} {k[1]} {k[2]}' x='{x}' y='{y + 16}' text-anchor='middle'></text>")
    out.append(f"<text class='sub' data-k='0 0 0' x='135' y='{H - 10}'></text>"
               f"<text class='pct' x='10' y='{H - 10}'>outside all: {pct[(0, 0, 0)]:.1f}%</text>"
               f"<text class='set' x='70' y='26' style='fill:var(--s1)'>right with audio alone</text>"
               f"<text class='set' x='{W - 10}' y='26' text-anchor='end' style='fill:var(--s2)'>right with video alone</text>"
               f"<text class='set' x='{W - 10}' y='{H - 10}' text-anchor='end' style='fill:var(--s3)'>right with audio + video</text></svg>")
    return "".join(out)


def complementarity():
    """Does the model combine audio and video, or use one at a time? Questions grouped by the
    audio-only and video-only runs; per group, as % of ALL questions: its size, the part right and
    the part wrong with audio + video (the numbers of the diagram), with the share within the group
    in brackets. Next to the table: three sets (right with audio alone / video alone / audio + video);
    clicking a row colours that group's regions.
    Below: the group wrong with either input alone, by what audio + video answers (one of the two
    wrong answers, or a new one, right or wrong). Chance is not the reference there: a model that
    only takes one input's answer is right 0% of the time in that group."""
    views, rows_csv = [], []
    ann = {str(r["qa_id"]): r for r in json.load(open(CUSTOM.parent / "data/test_file.json"))}
    groups = [((1, 1), "Right with audio alone AND with video alone"),
              ((1, 0), "Right with audio alone, wrong with video alone"),
              ((0, 1), "Right with video alone, wrong with audio alone"),
              ((0, 0), "Wrong with audio alone AND with video alone")]
    head = ["group (model with one input at a time)", "questions (% of all)", "right with audio + video (% of all)",
            "wrong with audio + video (% of all)"]
    head2 = ["with audio + video, the model…", "questions (% of the group)", "questions (% of all)"]
    rows2_csv = []
    for key, label, fx in FMTS:
        ra, rv, rav = qs(O("a", fx)), qs(O("v", fx)), qs(O("av", fx))
        Q = common(O("a", fx), O("v", fx), O("av", fx))
        n = len(Q)
        cnt = {(a, v, x): 0 for a in (0, 1) for v in (0, 1) for x in (0, 1)}
        for q in Q:
            cnt[(correct(ra[q]), correct(rv[q]), correct(rav[q]))] += 1
        pct = {k: 100 * c / n for k, c in cnt.items()}
        rows, trs = [], []
        for (a, v), lab in groups:
            G = [q for q in Q if (correct(ra[q]), correct(rv[q])) == (a, v)]
            share, yes, no = pct[(a, v, 0)] + pct[(a, v, 1)], pct[(a, v, 1)], pct[(a, v, 0)]
            acc = 100 * yes / share if share else float("nan")
            r = [lab, f"{share:.1f}", f"{yes:.1f} ({acc:.1f}%)", f"{no:.1f} ({100 - acc:.1f}%)"]
            rows.append([lab, f"{share:.1f}", f"{yes:.1f}", f"{no:.1f}", f"{acc:.1f}"])
            trs.append(f"<tr class='pick' data-k='{a} {v}' data-name='{escape(lab)}' data-share='{share:.1f}' "
                       f"data-yes='{yes:.1f}' data-no='{no:.1f}' data-inyes='{acc:.1f}' data-inno='{100 - acc:.1f}'>"
                       + "".join(f"<td class='{'l' if i == 0 else ''}'>{escape(c)}</td>" for i, c in enumerate(r)) + "</tr>")
        tot = 100 * mean(correct(rav[q]) for q in Q)
        last = ["All questions", "100.0", f"{tot:.1f}", f"{100 - tot:.1f}"]
        rows.append(last + [f"{tot:.1f}"])
        trs.append("<tr class='base'>" + "".join(f"<td class='{'l' if i == 0 else ''}'>{escape(c)}</td>" for i, c in enumerate(last)) + "</tr>")
        tbl = ("<table><tr>" + "".join(f"<th class='{'l' if i == 0 else ''}'>{escape(h)}</th>" for i, h in enumerate(head))
               + "</tr>" + "".join(trs) + "</table>")
        cap = (f"<p class='cap'>{n} questions answered in the three runs (audio alone, video alone, audio + video); "
               "parser permissive. Click a row (or a region) to colour that group in the diagram.</p>")
        # the group wrong with either input alone: what does audio + video answer?
        ans = lambda q: pred(q).get("answer")  # noqa: E731
        W = [q for q in Q if not correct(ra[q]) and not correct(rv[q])]
        rep = [q for q in W if ans(rav[q]) in (ans(ra[q]), ans(rv[q]))]
        new = [q for q in W if q not in rep]
        good = [q for q in new if correct(rav[q])]
        guess = 100 * mean(1 / (score.n_options(ann[q]) - len({ans(ra[q]), ans(rv[q])} - {None})) for q in W)
        rows2 = [["repeats the wrong answer of audio alone or of video alone", len(rep)],
                 ["gives a new answer, right", len(good)],
                 ["gives a new answer, wrong", len(new) - len(good)]]
        rows2 = [[lab, f"{100 * c / len(W):.1f}", f"{100 * c / n:.1f}"] for lab, c in rows2]
        rows2.append(["all the group", "100.0", f"{100 * len(W) / n:.1f}"])
        rows2_csv += [[label] + r for r in rows2]
        cap2 = (f"<p class='cap'>Group: wrong with audio alone AND with video alone ({len(W)} questions). "
                f"A new answer is right {100 * len(good) / len(new):.1f}% of the time; a random pick among the "
                f"options that neither input chose would be right {guess:.1f}% of the time.</p>")
        left = tbl + cap2 + table(head2, rows2, [""] * 3 + ["base"])  # the two tables one under the other
        body = cap + f"<div class='cw'><div class='tabs'>{left}</div><div class='venn'>{venn_svg(key, pct)}<div class='vcap'></div></div></div>"
        views.append((key, label, body))
        rows_csv += [[label] + r for r in rows]
    views[0] = (views[0][0], views[0][1], VENN_CSS + views[0][2])
    views[-1] = (views[-1][0], views[-1][1], views[-1][2] + VENN_JS)
    page("complementarity", views, ["format", *head, "right with audio + video, within the group (%)"], rows_csv)
    with (ASSETS / "complementarity_wrong_both.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([["format", *head2], *rows2_csv])
    print((ASSETS / "complementarity_wrong_both.csv").read_text())


# ------------------------------------------------------------------ 3. one list asked
def interval_metrics(r: dict, Q, mods) -> dict:
    out = {}
    for m, key in (("v", "visual"), ("a", "audio")):
        if m not in mods:
            out[f"iou{m}"] = out[f"hit{m}"] = None
            continue
        ious = [temporal_iou(pred(r[q])[key], r[q]["gt"][key]) for q in Q]
        out[f"iou{m}"] = 100 * mean(ious)
        out[f"hit{m}"] = 100 * mean(i >= 0.3 for i in ious)
    return out


def one_list():
    views, rows_csv = [], []
    for key, label, fx in FMTS:
        spec = [("Both lists · ans, v, a (paper)", O("av", fx), "va"),
                ("Both lists · ans, a, v", f"qwen3omni_av_greedy{fx}_full_order-ans-a-v_lp", "va"),
                ("Both lists · v, a, ans", f"qwen3omni_av_greedy{fx}_full_order-v-a-ans_lp", "va"),
                ("Both lists · a, v, ans", f"qwen3omni_av_greedy{fx}_full_order-a-v-ans_lp", "va"),
                ("Video list only · ans, v", OA("askv-ansfirst", fx), "v"),
                ("Video list only · v, ans", OA("askv-anslast", fx), "v"),
                ("Audio list only · ans, a", OA("aska-ansfirst", fx), "a"),
                ("Audio list only · a, ans", OA("aska-anslast", fx), "a")]
        Q = common(*[r for _, r, _ in spec])
        rows, vals = [], []
        for lab, run, mods in spec:
            r = qs(run)
            m = interval_metrics(r, Q, mods)
            m["acc"] = 100 * mean(correct(r[q]) for q in Q)
            vals.append(m)
            rows.append([lab, f1(m["acc"]), f1(m["iouv"]), f1(m["hitv"]), f1(m["ioua"]), f1(m["hita"])])
        plot = hbars([s[0] for s in spec], [("IoU video", "var(--s1)", [m["iouv"] for m in vals]),
                                            ("IoU audio", "var(--s2)", [m["ioua"] for m in vals])],
                     max(10, max(m[k] or 0 for m in vals for k in ("iouv", "ioua")) * 1.15), unit="")
        head = ["prompt asks for", "Acc. (%)", "IoU v", "Hit v (%)", "IoU a", "Hit a (%)"]
        cap = (f"<p class='cap'>{len(Q)} questions answered in all eight runs. Audio and video always both given; "
               f"only the JSON fields asked change. IoU × 100; intervals read with the tolerant parser.</p>")
        views.append((key, label, cap + plot + table(head, rows, ["base"] + [""] * 7)))
        rows_csv += [[label] + r for r in rows]
    page("one_list", views, ["format", *head], rows_csv)


# ------------------------------------------------------------------ 4. Qwen3-VL vs Qwen3-Omni
def vl_vs_omni():
    views, rows_csv = [], []
    for key, label, fx in FMTS:
        spec = [("Text only", O("t", fx), VL("t", fx)),
                ("Video only (video prompt)", O("v", fx), VL("v", fx)),
                ("Video + audio prompt (Omni also hears)", O("av", fx), VL("v-avprompt", fx))]
        rows, a_o, a_v = [], [], []
        for lab, ro, rv in spec:
            po = mean(p_ans(q) for q in load(ro)["questions"] if q["status"] == "ok")
            pv = mean(p_ans(q) for q in load(rv)["questions"] if q["status"] == "ok")
            a_o.append(overall(ro, "Acc."))
            a_v.append(overall(rv, "Acc."))
            rows.append([lab, f1(a_o[-1]), f1(a_v[-1]), f1(overall(ro, "C.G.")), f1(overall(rv, "C.G.")),
                         f1(po, 3), f1(pv, 3)])
        plot = hbars([s[0] for s in spec], [("Qwen3-Omni-30B-A3B", "var(--s1)", a_o),
                                            ("Qwen3-VL-8B (no audio input)", "var(--s2)", a_v)], 35)
        head = ["input", "Acc. Omni (%)", "Acc. VL (%)", "C.G. Omni (%)", "C.G. VL (%)", "p(answer) Omni", "p(answer) VL"]
        cap = ("<p class='cap'>All 1027 questions, parser permissive (failed = 0). Same frames and video tokens "
               "for both models. p(answer) = mean probability of the chosen letter.</p>")
        views.append((key, label, cap + plot + table(head, rows)))
        rows_csv += [[label] + r for r in rows]
    page("vl_vs_omni", views, ["format", *head], rows_csv)


# ------------------------------------------------------------------ 5. a deaf model's audio grounding
def deaf_audio():
    views, rows_csv = [], []
    for key, label, fx in FMTS:
        ro, rv = O("av", fx), VL("v-avprompt", fx)
        Q = common(ro, rv)
        O_, V_ = qs(ro), qs(rv)

        def stats(get_a, get_v, corr):
            ia = [temporal_iou(get_a(q), O_[q]["gt"]["audio"]) for q in Q]
            iv_ = [temporal_iou(get_v(q), O_[q]["gt"]["visual"]) for q in Q] if get_v else None
            tw = None
            if get_v:
                both = [q for q in Q if get_a(q) and get_v(q)]
                tw = 100 * mean(temporal_iou(get_a(q), get_v(q)) >= 0.8 for q in both)
            acc = 100 * mean(corr(q) for q in Q) if corr else None
            bg = 100 * mean(corr(q) * min(a, v) for q, a, v in zip(Q, ia, iv_)) if corr and iv_ else None
            return [acc, 100 * mean(ia), 100 * mean(i >= 0.3 for i in ia),
                    100 * mean(iv_) if iv_ else None, bg, tw]

        spec = [("Qwen3-Omni, hears the audio", stats(lambda q: pred(O_[q])["audio"], lambda q: pred(O_[q])["visual"], lambda q: correct(O_[q]))),
                ("Qwen3-Omni, its video intervals copied as audio", stats(lambda q: pred(O_[q])["visual"], lambda q: pred(O_[q])["visual"], lambda q: correct(O_[q]))),
                ("Qwen3-VL-8B, cannot hear", stats(lambda q: pred(V_[q])["audio"], lambda q: pred(V_[q])["visual"], lambda q: correct(V_[q]))),
                ("GT video intervals copied as audio", stats(lambda q: O_[q]["gt"]["visual"], None, None))]
        plot = hbars([s for s, _ in spec], [("IoU audio (× 100)", "var(--s2)", [v[1] for _, v in spec]),
                                            ("Hit audio (%)", "var(--s3)", [v[2] for _, v in spec])],
                     max(v[2] for _, v in spec) * 1.15, unit="")
        head = ["audio intervals from", "Acc. (%)", "IoU a", "Hit a (%)", "IoU v", "B.G. (%)", "twins (%)"]
        rows = [[s] + [f1(x, 2 if i == 4 else 1) for i, x in enumerate(v)] for s, v in spec]
        cap = (f"<p class='cap'>{len(Q)} questions answered by both models; prompt video_audio (asks both lists). "
               "IoU × 100; intervals read with the tolerant parser. The last row needs no model: it is how much "
               "of the GT audio evidence the GT video evidence already covers.</p>")
        views.append((key, label, cap + plot + table(head, rows, ["base", "", "", ""])))
        rows_csv += [[label] + r for r in rows]
    page("deaf_audio", views, ["format", *head], rows_csv)


# ------------------------------------------------------------------ 6. agreement, video only
def vl_agreement():
    views, rows_csv = [], []
    for key, label, fx in FMTS:
        ro, rv = qs(O("v", fx)), qs(VL("v", fx))
        Q = common(O("v", fx), VL("v", fx))
        cells, same = {}, 0
        for q in Q:
            k = (correct(ro[q]), correct(rv[q]))
            cells[k] = cells.get(k, 0) + 1
            if k == (0, 0) and pred(ro[q])["answer"] == pred(rv[q])["answer"]:
                same += 1
        order = [((1, 1), "both right"), ((1, 0), "only Omni right"), ((0, 1), "only VL right"), ((0, 0), "both wrong")]
        share = [100 * cells.get(k, 0) / len(Q) for k, _ in order]
        plot = hbars([l for _, l in order], [("share of questions", "var(--s3)", share)], 80)
        pct = lambda k: f"{100 * cells.get(k, 0) / len(Q):.1f}%"  # noqa: E731
        head = ["", "Qwen3-VL right", "Qwen3-VL wrong"]
        rows = [["Qwen3-Omni right", pct((1, 1)), pct((1, 0))], ["Qwen3-Omni wrong", pct((0, 1)), pct((0, 0))]]
        sw = 100 * same / max(1, cells.get((0, 0), 0))
        cap = (f"<p class='cap'>Video only (video prompt), {len(Q)} questions answered by both; parser permissive. "
               f"When both are wrong they pick the same wrong letter in {sw:.1f}% of the questions.</p>")
        views.append((key, label, cap + plot + table(head, rows)))
        rows_csv += [[label, l, f"{s:.1f}"] for (_, l), s in zip(order, share)] + [[label, "both wrong, same letter (% of both wrong)", f"{sw:.1f}"]]
    page("vl_agreement", views, ["format", "group", "share of questions (%)"], rows_csv)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    for fn in (modality_ladder, complementarity, one_list, vl_vs_omni, deaf_audio, vl_agreement):
        fn()
