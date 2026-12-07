"""Field order of the JSON output (answer / visual_evidence / audio_evidence): tables for highlights.md.

Reads the scored runs (output/<run>/evaluation/results.json) and writes, next to this folder:
Each HTML has a toggle: constrained JSON (the --constrained json runs, shown first) / free output
(the same four orders without the grammar, max_tokens 2048).
  assets/field_order_overview.html   slide 1: all orders vs the paper's order A
  assets/field_order_q1.html         slide 2: same table, localization columns highlighted
  assets/field_order_q2.html         slide 3: how often the lists are copies, and where the copy falls
  assets/field_order.csv             the numbers of the main table (field_order_free.csv: free output)
  assets/field_order_twins.csv       the numbers of the slide-3 table (field_order_twins_free.csv)
  assets/field_order_migration.csv   backup analysis: which old list the new twins copy (not shown)

Parsers: constrained JSON: strict (every answer is valid JSON). Free output: Acc. with the permissive
parser (the strict one discards e.g. 456 answers of A' for timestamps without brackets); B.G. with
diag_no_brackets, the parser the IoU / Hit / identical columns use in every view (score.py's intervals).
Per question, over all 1027 questions (failed / missing answer = 0; in free B and C an answer cut at
max_tokens before the letter has no answer):
  Acc.        letter == GT
  B.G.        authors' Both Grounded: Acc. x min(IoU audio, IoU visual)
  IoU a / v   IoU(predicted audio list, GT audio) / IoU(predicted visual list, GT visual)  (= authors' IoU)
  Hit a / v   that IoU >= 0.3 (R@0.3)
  identical   the two predicted lists are the same strings; share among the "evaluable" questions
              (both lists non-empty, no loop), as in score.py
Δ = run - A, paired on the same questions; * = 95% CI of the paired bootstrap (2000 resamples)
excludes 0. Acc. also gets McNemar's exact p.

Where the copy falls (slide 3): questions whose two predicted lists are twins (IoU(audio, visual)
>= 0.8, evaluable) while the audio and visual GT differ (IoU(GT_a, GT_v) < 0.8). The two lists are
(almost) the same interval, so we ask which GT it fits: "closer to video GT" = IoU(visual list,
GT_v) > IoU(audio list, GT_a), "closer to audio GT" the opposite, "on neither GT" = both IoUs 0
(ties with both > 0 are rare and not shown). p = exact two-sided binomial test, video vs audio.

Backup (migration CSV): questions whose two lists are separate in the reference run
(IoU(audio, visual) < 0.8) and become twins (IoU >= 0.8) in the other run; the shared interval
is matched (IoU >= 0.8) to the reference's audio list, to its visual list, or to neither ("new").
p = exact two-sided binomial test of "= audio" vs "= visual".

Run:  python3 custom/reports/weeks/2026-12-04/scripts/field_order.py
"""
from __future__ import annotations

import csv
import json
import random
import sys
from math import comb
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402

OUT = CUSTOM / "output"
ASSETS = WEEK / "assets"
N_BOOT = 2000

# key, run, label, order shown on the slide
RUNS = [
    ("A", "qwen3omni_av_greedy-json_full_lp", "A · ans-v-a (paper)", "answer → video → audio"),
    ("A'", "qwen3omni_av_greedy-json_full_order-ans-a-v_lp", "A' · ans-a-v", "answer → audio → video"),
    ("B", "qwen3omni_av_greedy-json_full_order-v-a-ans_lp", "B · v-a-ans", "video → audio → answer"),
    ("C", "qwen3omni_av_greedy-json_full_order-a-v-ans_lp", "C · a-v-ans", "audio → video → answer"),
]
FREE_RUNS = [
    ("A", "qwen3omni_av_greedy_full_lp", "A · ans-v-a (paper)", "answer → video → audio"),
    ("A'", "qwen3omni_av_greedy_full_order-ans-a-v_lp", "A' · ans-a-v", "answer → audio → video"),
    ("B", "qwen3omni_av_greedy_full_order-v-a-ans_lp", "B · v-a-ans", "video → audio → answer"),
    ("C", "qwen3omni_av_greedy_full_order-a-v-ans_lp", "C · a-v-ans", "audio → video → answer"),
]
# toggle views: key, button label, runs, parser of Acc. / letter, parser of B.G.; the first is shown by default
VIEWS = [
    ("json", "Constrained JSON", RUNS, "strict", "strict"),
    ("free", "Free output", FREE_RUNS, "permissive", "diag_no_brackets"),
]
# (reference, other, what changes) for the copy table
PAIRS = [
    ("A", "A'", "answer first: audio moved before video"),
    ("B", "C", "intervals first: audio moved before video"),
    ("A", "B", "control: video still before audio, answer moved last"),
]
METRICS = [("acc", "Acc."), ("bg", "B.G."), ("iou_a", "IoU audio"), ("iou_v", "IoU video"),
           ("hit_a", "Hit@0.3 audio"), ("hit_v", "Hit@0.3 video"), ("ident", "Identical a/v lists")]
LOWER_IS_BETTER = {"ident"}  # more copying between the lists = worse: an increase is shown in red


# ------------------------------------------------------------------ per-question values
def per_question(q: dict, acc_mode: str = "strict", bg_mode: str = "strict") -> dict:
    iv_pred = (q.get("intervals") or {}).get("pred")
    cross = (iv_pred or {}).get("cross_iou") or {}
    ia, iv_ = cross.get("a_gt_a") or 0.0, cross.get("v_gt_v") or 0.0
    return {
        "acc": float(((q.get("scores") or {}).get(acc_mode) or {}).get("Acc.") or 0),
        "bg": float(((q.get("scores") or {}).get(bg_mode) or {}).get("B.G.") or 0),
        "iou_a": ia, "iou_v": iv_,
        "hit_a": float(ia >= iv.HIT_IOU), "hit_v": float(iv_ >= iv.HIT_IOU),
        # None when not evaluable (excluded from the share, as in score.py)
        "ident": (float(iv_pred["identical_lists"] is True) if iv_pred and iv_pred.get("evaluable") else None),
        "letter": ((q.get("pred") or {}).get(acc_mode) or {}).get("answer"),
        "lists": lists(q),
        "twin_side": twin_side(q),
    }


def twin_side(q: dict):
    """'v' / 'a' / 'none' / 'tie' for twins whose GT differ; None otherwise."""
    x = q.get("intervals") or {}
    p, g = x.get("pred"), x.get("gt")
    if not p or not p.get("evaluable") or p.get("iou") is None or p["iou"] < iv.TWIN_IOU:
        return None
    if not g or g.get("iou") is None or g["iou"] >= iv.TWIN_IOU:
        return None
    a, v = p["cross_iou"]["a_gt_a"] or 0.0, p["cross_iou"]["v_gt_v"] or 0.0
    if v > a + 1e-9:
        return "v"
    if a > v + 1e-9:
        return "a"
    return "none" if a == 0 else "tie"


def twins_count(d: dict) -> dict:
    sides = [x["twin_side"] for x in d.values() if x["twin_side"] is not None]
    c = {k: sides.count(k) for k in ("v", "a", "none", "tie")}
    c["n"] = len(sides)
    c["p"] = binom_p(c["v"], c["v"] + c["a"])
    return c


def lists(q: dict):
    pred = q.get("pred") or {}
    p = pred.get("diag_no_brackets") or pred.get("strict")
    if not p or not p.get("audio") or not p.get("visual"):
        return None
    return iv.union(p["audio"]), iv.union(p["visual"])


def same(x, y) -> bool:
    v = iv.iou(x, y)
    return v is not None and v >= iv.TWIN_IOU


def load(run: str, acc_mode: str = "strict", bg_mode: str = "strict") -> dict[int, dict] | None:
    f = OUT / run / "evaluation" / "results.json"
    if not f.exists():
        return None
    return {q["qa_id"]: per_question(q, acc_mode, bg_mode) for q in json.loads(f.read_text())["questions"]}


# ------------------------------------------------------------------ statistics
def mean(xs):
    xs = [x for x in xs if x is not None]
    return 100 * sum(xs) / len(xs) if xs else None


def paired_delta(ref: dict, run: dict, key: str):
    d = [run[i][key] - ref[i][key] for i in ref
         if i in run and ref[i][key] is not None and run[i][key] is not None]
    rng = random.Random(0)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(N_BOOT))
    lo, hi = bs[int(0.025 * N_BOOT)], bs[int(0.975 * N_BOOT) - 1]
    return 100 * sum(d) / len(d), 100 * lo, 100 * hi


def binom_p(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    k = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def mcnemar(ref: dict, run: dict):
    lost = sum(1 for i in ref if ref[i]["acc"] and not run[i]["acc"])
    gained = sum(1 for i in ref if run[i]["acc"] and not ref[i]["acc"])
    return lost, gained, binom_p(lost, lost + gained)


def migration(ref: dict, run: dict) -> dict:
    c = {"n": 0, "audio": 0, "visual": 0, "new": 0}
    for i in ref:
        lr, lo = ref[i]["lists"], run.get(i, {}).get("lists")
        if not lr or not lo or same(*lr) or not same(*lo):
            continue
        c["n"] += 1
        shared = lo[0]
        c["audio" if same(shared, lr[0]) else "visual" if same(shared, lr[1]) else "new"] += 1
    c["p"] = binom_p(c["audio"], c["audio"] + c["visual"])
    return c


# ------------------------------------------------------------------ HTML
# Each interpretation bullet has a colour: its claim is highlighted with it, and so are the table
# cells it is read from (the bullets are the legend of the colours). Same meaning in every table:
#   m4 orange = the lists copy each other, m2 green = localization improves,
#   m1 blue = accuracy / the modality written first, m3 pink = the rest.
CSS = """
:root{--bg:#ffffff;--fg:#1f2328;--muted:#6b7280;--line:#e5e7eb;--up:#15803d;--down:#b91c1c;--base:#f3f4f6;
--m1:#dbeafe;--m2:#dcfce7;--m3:#fce7f3;--m4:#ffedd5}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#e6e6e6;--muted:#9ca3af;--line:#30363d;--up:#4ade80;
--down:#f87171;--base:#161b22;--m1:#1b2f4d;--m2:#143523;--m3:#3d1f33;--m4:#43280f}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:"Source Sans 3","Source Sans Pro",system-ui,sans-serif;font-size:15px}
table{border-collapse:collapse;width:100%}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted)}
td.l,th.l{text-align:left}
tr.base td{background:var(--base)}
.m1{background:var(--m1)!important}.m2{background:var(--m2)!important}
.m3{background:var(--m3)!important}.m4{background:var(--m4)!important}
.d{font-size:12px;color:var(--muted);margin-left:4px}
.sig.up{color:var(--up);font-weight:700} .sig.down{color:var(--down);font-weight:700}
.ord{font-size:12px;color:var(--muted)}
.note{font-size:12px;color:var(--muted);margin-top:10px;line-height:1.4}
th.grp{text-align:center;color:var(--fg)}
.sep{border-left:2px solid var(--line)}
ul.leg{margin:12px 0 0;padding-left:22px;font-size:16px;line-height:1.55}
ul.leg li{margin:3px 0}
ul.leg .mk{padding:1px 5px;border-radius:4px;-webkit-box-decoration-break:clone;box-decoration-break:clone}
.toggle{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-bottom:8px}
.toggle button{font:inherit;font-size:13px;padding:5px 12px;border:0;background:var(--bg);color:var(--muted);cursor:pointer}
.toggle button.on{background:var(--fg);color:var(--bg)}
.view{display:none} .view.on{display:block}
"""
JS = """document.querySelectorAll('.toggle button').forEach(btn=>btn.addEventListener('click',()=>{
  document.querySelectorAll('.toggle button,.view').forEach(el=>el.classList.toggle('on',el.dataset.v===btn.dataset.v));}));"""


def toggled(views: list[tuple[str, str, str]]) -> str:
    """views: (key, button label, html); the first one is shown by default."""
    on = lambda i: " class='on'" if i == 0 else ""  # noqa: E731
    buttons = "".join(f"<button data-v='{k}'{on(i)}>{lab}</button>" for i, (k, lab, _) in enumerate(views))
    body = "".join(f"<div class='view{' on' if i == 0 else ''}' data-v='{k}'>{h}</div>"
                   for i, (k, _, h) in enumerate(views))
    return f"<div class='toggle'>{buttons}</div>{body}<script>{JS}</script>"


def page(body: str) -> str:
    font = ("<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700"
            "&display=swap'>")  # Streamlit's font, so the bullets look like the rest of the page
    return (f"<!doctype html><html><head><meta charset='utf-8'>{font}<style>{CSS}</style></head>"
            f"<body>{body}</body></html>")


def legend(bullets: list[tuple]) -> str:
    """bullets: (colour, highlighted claim, rest of the sentence, cells)."""
    items = "".join(f"<li><span class='mk {c}'><b>{claim}</b></span>{rest}</li>" for c, claim, rest, _ in bullets)
    return f"<ul class='leg'>{items}</ul>"


def marks(bullets: list[tuple]) -> dict:
    """(row key, column) -> list of colours, in bullet order (a cell can belong to several bullets)."""
    out = {}
    for c, _, _, cells in bullets:
        for rc in cells:
            out.setdefault(rc, []).append(c)
    return out


def cls(mark, extra=""):
    """class / style attributes of a cell: one colour = tint, several = diagonal stripes of each colour."""
    names = " ".join(x for x in [extra] + (mark[:1] if mark and len(mark) == 1 else []) if x)
    attr = f" class='{names}'" if names else ""
    if mark and len(mark) > 1:
        w = 7
        stops = ",".join(f"var(--{c}) {i * w}px {(i + 1) * w}px" for i, c in enumerate(mark))
        attr += f" style='background:repeating-linear-gradient(135deg,{stops}) !important'"
    return attr


def cell(value, delta=None, mark=None, bold=False, lower_is_better=False):
    v = "—" if value is None else f"{value:.1f}"
    if bold:
        v = f"<b>{v}</b>"
    if delta is None:
        return f"<td{cls(mark)}>{v}</td>"
    d, lo, hi = delta
    sig = lo > 0 or hi < 0
    k = f"sig {'up' if (d > 0) != lower_is_better else 'down'}" if sig else ""
    return f"<td{cls(mark)}>{v}<span class='d {k}'>({d:+.1f}{'*' if sig else ''})</span></td>"


def label_cell(r, mark=None):
    return f"<td{cls(mark, 'l')}><b>{r['label']}</b><br><span class='ord'>{r['order']}</span></td>"


def cells(rows, cols):
    return [(r, c) for r in rows for c in cols]


LOC = ["bg", "iou_a", "iou_v", "hit_a", "hit_v"]
BULLETS_OVERVIEW = [
    ("m1", "Accuracy barely changes.", "", cells(["A'", "B", "C"], ["acc"])),
    ("m3", "Writing the intervals first reshuffles the answers:",
     " in B and C about 23% of the letters change, with about as many becoming wrong as becoming right.",
     cells(["B", "C"], ["label"])),
    ("m2", "Localization improves only when audio is written before video.", "", cells(["A'", "C"], LOC)),
    ("m4", "The lists copy each other more in every new order.", "", cells(["A'", "B", "C"], ["ident"])),
]
BULLETS_Q1 = [
    ("m1", "No: audio is localized better than video in every order,", " whichever comes first.",
     cells(["A", "A'", "B", "C"], ["iou_a", "iou_v"])),
    ("m2", "Video improves when it is written <i>after</i> audio.", "", cells(["A'", "C"], ["iou_v", "hit_v"])),
    ("m3", "With video first (A, B) nothing changes:",
     " moving the answer to the end does not help either modality.",
     cells(["B"], ["label", "iou_a", "iou_v", "hit_a", "hit_v"])),
    ("m4", "So the video gains by copying the audio,",
     " the modality the model localizes better, not from its position as such.", cells(["A'", "C"], ["ident"])),
]
BULLETS_Q2 = [
    ("m4", "The two lists are copies more often in every new order,", " most of all when audio is written first.",
     cells(["A'", "B", "C"], ["ident"])),
    ("m1", "When they are copies and the GTs differ, the shared interval is only slightly more often right for the "
     "modality written first", " (bold); the difference is not significant in any order (p).",
     [("A", "tw_v"), ("B", "tw_v"), ("A'", "tw_a"), ("C", "tw_a")] + cells(["A", "A'", "B", "C"], ["tw_p"])),
    ("m3", "Mostly it is right for neither GT:", " the copy is usually wrong for both modalities.",
     cells(["A", "A'", "B", "C"], ["tw_none"])),
]


BULLETS = {
    "json": {"overview": BULLETS_OVERVIEW, "q1": BULLETS_Q1, "q2": BULLETS_Q2},
    # free output: same claims checked on the free runs (2026-12-03); what differs is said so
    "free": {
        "overview": [
            ("m1", "Accuracy barely changes;", " C's small gain with constrained JSON is not there with free output.",
             cells(["A'", "B", "C"], ["acc"])),
            ("m3", "Writing the intervals first reshuffles the answers even more:",
             " in B and C about a third of the letters change, with about as many becoming wrong as becoming right.",
             cells(["B", "C"], ["label"])),
            ("m2", "Localization improves only when audio is written before video,", " as with constrained JSON.",
             cells(["A'", "C"], LOC)),
            ("m4", "The lists copy each other more in every new order.", "", cells(["A'", "B", "C"], ["ident"])),
        ],
        "q1": [
            ("m1", "No: audio is localized better than video in every order,", " whichever comes first.",
             cells(["A", "A'", "B", "C"], ["iou_a", "iou_v"])),
            ("m2", "Video improves when it is written <i>after</i> audio.", "", cells(["A'", "C"], ["iou_v", "hit_v"])),
            ("m3", "With video first (A, B) nothing changes:",
             " moving the answer to the end does not help either modality.",
             cells(["B"], ["label", "iou_a", "iou_v", "hit_a", "hit_v"])),
            ("m4", "Same picture as with constrained JSON:", " the video gains by copying the audio.",
             cells(["A'", "C"], ["ident"])),
        ],
        "q2": [
            ("m4", "The two lists are copies more often in every new order,",
             " most of all when audio is written first.", cells(["A'", "B", "C"], ["ident"])),
            ("m1", "No preference for the modality written first:",
             " the shared interval fits it more often in A, A' and C but not in B, and never significantly (p).",
             [("A", "tw_v"), ("B", "tw_v"), ("A'", "tw_a"), ("C", "tw_a")] + cells(["A", "A'", "B", "C"], ["tw_p"])),
            ("m3", "Mostly it is right for neither GT:", " the copy is usually wrong for both modalities.",
             cells(["A", "A'", "B", "C"], ["tw_none"])),
        ],
    },
}


def main_table(rows: list[dict], bullets: list[tuple], with_note: bool = True, view: str = "json") -> str:
    mk = marks(bullets)
    head = "".join(f"<th>{name}</th>" for _, name in METRICS)
    body = []
    for r in rows:
        k = r["key"]
        tds = "".join(cell(r[m], r["delta"].get(m), mk.get((k, m)), False, m in LOWER_IS_BETTER) for m, _ in METRICS)
        body.append(f"<tr class='{'base' if k == 'A' else ''}'>{label_cell(r, mk.get((k, 'label')))}{tds}</tr>")
    n = rows[0]["n"]
    note = (f"Values in %, n = {n} questions (failed answer = 0). In brackets: Δ vs A on the same questions; "
            "<b>*</b> = 95% CI of the paired bootstrap excludes 0.<br>"
            "<b>B.G.</b> (paper's Both Grounded) = correct answer × the lower of the audio and video IoU, mean × 100: "
            "high only if the answer is right AND both modalities are localized.<br>"
            "<b>IoU</b> = time shared by the predicted intervals and the GT of the same modality, divided by the "
            "time covered by either (0 = no overlap, 1 = identical); the table shows the mean over all questions × 100.<br>"
            "<b>Hit@0.3</b> = % of questions where that IoU is ≥ 0.3, i.e. the model at least roughly finds the right "
            "moment (R@0.3 in Yan et al.).<br>"
            "<b>Identical a/v lists</b>: among questions with both lists non-empty and no loop.")
    if view == "free":
        note += ("<br><b>Free output</b> (same prompt, no grammar, max_tokens 2048): Acc. with the permissive parser; "
                 "intervals also read without square brackets (B.G., IoU, Hit, identical lists), since many free "
                 "answers write <code>mm:ss,mm:ss</code>. In B and C an answer that loops until the token limit "
                 "never reaches the letter and counts as wrong.")
    if len(rows) < len(RUNS):
        note += " C (a-v-ans) not scored yet."
    table = f"<table><tr><th class='l'>Field order</th>{head}</tr>{''.join(body)}</table>"
    return table + legend(bullets) + (f"<div class='note'>{note}</div>" if with_note else "")


def copy_table(rows: list[dict], bullets: list[tuple]) -> str:
    mk = marks(bullets)
    body = []
    for r in rows:
        k, t = r["key"], r["twins"]
        v_first = r["order"].index("video") < r["order"].index("audio")
        v = f"<b>{t['v']}</b>" if v_first else str(t["v"])
        a = str(t["a"]) if v_first else f"<b>{t['a']}</b>"
        none = f"{t['none']}<span class='d'>({100 * t['none'] / t['n']:.0f}%)</span>" if t["n"] else "—"
        c = lambda col: cls(mk.get((k, col)))  # noqa: E731
        body.append(f"<tr class='{'base' if k == 'A' else ''}'>{label_cell(r, mk.get((k, 'label')))}"
                    f"{cell(r['ident'], r['delta'].get('ident'), mk.get((k, 'ident')), lower_is_better=True)}"
                    f"<td{cls(mk.get((k, 'tw_n')), 'sep')}>{t['n']}</td><td{c('tw_v')}>{v}</td>"
                    f"<td{c('tw_a')}>{a}</td><td{c('tw_none')}>{none}</td><td{c('tw_p')}>{t['p']:.2f}</td></tr>")
    head = ("<tr><th class='l' rowspan='2'>Field order</th><th rowspan='2'>Identical a/v lists (%)</th>"
            "<th class='grp sep' colspan='5'>Twin lists where the audio and video GT differ: the shared interval is…</th></tr>"
            "<tr><th class='sep'>twin pairs</th><th>closer to video GT</th><th>closer to audio GT</th>"
            "<th>on neither GT</th><th>p</th></tr>")
    note = ("<b>Identical a/v lists</b>: % of questions (both lists non-empty, no loop) whose audio and video lists are "
            "the same strings; in brackets Δ vs A, <b>*</b> = 95% CI of the paired bootstrap excludes 0.<br>"
            "<b>Twin pairs</b>: questions where the two lists are (almost) the same interval (IoU ≥ 0.8) but the audio "
            "and video GT are different (IoU < 0.8).<br>"
            "<b>Closer to video / audio GT</b>: which GT the shared interval fits better (higher IoU); bold = the "
            "modality written first.<br>"
            "<b>On neither GT</b>: the shared interval touches neither GT.<br>"
            "<b>p</b>: is the difference between \"closer to video GT\" and \"closer to audio GT\" real, or could it "
            "come from chance? If the model had no preference, the questions where one GT is matched would split about "
            "half video, half audio (like tossing a coin); p is the probability of an imbalance at least this large "
            "by chance alone (two-sided binomial test; \"on neither GT\" is not used). p &lt; 0.05 = a real preference "
            "for one modality.")
    return f"<table>{head}{''.join(body)}</table>{legend(bullets)}<div class='note'>{note}</div>"


# ------------------------------------------------------------------ main
def view_rows(runs: list[tuple], acc_mode: str, bg_mode: str) -> tuple[list[dict], dict]:
    data = {k: load(run, acc_mode, bg_mode) for k, run, *_ in runs}
    ref = data["A"]
    rows = []
    for k, run, label, order in runs:
        d = data[k]
        if d is None:
            print(f"skip {k}: {run} not scored")
            continue
        r = {"key": k, "run": run, "label": label, "order": order, "n": len(d),
             **{m: mean(x[m] for x in d.values()) for m, _ in METRICS}, "delta": {},
             "twins": twins_count(d)}
        if k != "A":
            r["delta"] = {m: paired_delta(ref, d, m) for m, _ in METRICS}
            r["mcnemar"] = mcnemar(ref, d)
            r["same_letter"] = sum(1 for i in ref if ref[i]["letter"] is not None and ref[i]["letter"] == d[i]["letter"])
        rows.append(r)
    return rows, data


def write_csvs(rows: list[dict], suffix: str):
    with open(ASSETS / f"field_order_twins{suffix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order", "identical lists %", "twin pairs (GT differ)", "closer to video GT",
                    "closer to audio GT", "on neither GT", "ties", "p (video vs audio)"])
        for r in rows:
            t = r["twins"]
            w.writerow([r["label"], f"{r['ident']:.2f}", t["n"], t["v"], t["a"], t["none"], t["tie"], f"{t['p']:.3f}"])
    with open(ASSETS / f"field_order{suffix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order", "run"] + [n for _, n in METRICS] + [f"Δ {n} (CI95)" for _, n in METRICS]
                   + ["Acc. lost / gained / McNemar p", "same letter as A"])
        for r in rows:
            dl = [("" if m not in r["delta"] else "%+.2f [%+.2f, %+.2f]" % r["delta"][m]) for m, _ in METRICS]
            mc = "%d / %d / %.3f" % r["mcnemar"] if "mcnemar" in r else ""
            w.writerow([r["label"], r["run"]] + [f"{r[m]:.2f}" for m, _ in METRICS] + dl
                       + [mc, r.get("same_letter", "")])


def main():
    ASSETS.mkdir(exist_ok=True)
    pages = {"overview": [], "q1": [], "q2": []}
    for key, label, runs, acc_mode, bg_mode in VIEWS:
        rows, data = view_rows(runs, acc_mode, bg_mode)
        b = BULLETS[key]
        pages["overview"].append((key, label, main_table(rows, b["overview"], view=key)))
        pages["q1"].append((key, label, main_table(rows, b["q1"], with_note=False, view=key)))
        pages["q2"].append((key, label, copy_table(rows, b["q2"])))
        write_csvs(rows, "" if key == "json" else "_free")
        print(f"== {label} (Acc. {acc_mode}, B.G. {bg_mode})")
        for r in rows:
            print(r["label"], {m: round(r[m], 1) for m, _ in METRICS},
                  {m: tuple(round(x, 2) for x in v) for m, v in r["delta"].items()},
                  r.get("mcnemar"), r.get("same_letter"), r["twins"])
        if key != "json":
            continue
        # backup analysis, constrained JSON only (not shown)
        pairs = []
        for a, bb, what in PAIRS:
            if data[a] is None or data[bb] is None:
                continue
            order_b = next(o for k, _, _, o in RUNS if k == bb)
            first = "audio" if order_b.index("audio") < order_b.index("video") else "video"
            pairs.append({"ref": a, "other": bb, "what": what, "other_first": first, "m": migration(data[a], data[bb])})
        with open(ASSETS / "field_order_migration.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["from", "to", "what changes", "written first (to)", "separate -> twins",
                        "twin = old audio", "twin = old video", "twin = new interval", "p"])
            for pp in pairs:
                m = pp["m"]
                w.writerow([pp["ref"], pp["other"], pp["what"], pp["other_first"], m["n"], m["audio"], m["visual"],
                            m["new"], f"{m['p']:.2g}"])
    for name, views in pages.items():
        (ASSETS / f"field_order_{name}.html").write_text(page(toggled(views)))


if __name__ == "__main__":
    main()
