"""Distribution of interval length and of intervals per question, predicted vs GT,
audio and video separately, raw and merged.

Usage: python interval_distributions.py [run_name]   (default qwen3omni_av_greedy_full_lp)

Subgroup: questions answered (status ok) whose generation ended naturally (loops excluded).
Predicted intervals: every "mm:ss,mm:ss" inside the visual_evidence / audio_evidence list,
with or without square brackets.
raw     : every listed interval counts once.
merged  : intervals that overlap, touch, or are at most 1 s apart become one.
Writes ../assets/interval_{video,audio}_{length,count}.{csv,html}: one table per file,
each cell with a horizontal bar, one common scale per table.
"""
import collections, csv, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
ASSETS = Path(__file__).resolve().parents[1] / "assets"
RUN = sys.argv[1] if len(sys.argv) > 1 else "qwen3omni_av_greedy_full_lp"
MERGE_GAP = 1.0

TS = re.compile(r"(\d+):(\d+(?:\.\d+)?)\s*,\s*(\d+):(\d+(?:\.\d+)?)")
ivs = lambda s: [(int(a) * 60 + float(b), int(c) * 60 + float(d)) for a, b, c, d in TS.findall(s)]


def records(path):
    txt, dec, i = path.read_text(), json.JSONDecoder(), 0
    while i < len(txt):
        while i < len(txt) and txt[i].isspace():
            i += 1
        if i < len(txt):
            o, i = dec.raw_decode(txt, i)
            yield o


def field(raw, key, nxt):
    i = raw.find(f'"{key}"')
    if i < 0:
        return []
    j = raw.find(f'"{nxt}"', i) if nxt else -1
    return ivs(raw[i:j if j > 0 else len(raw)])


def merge(iv, gap):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


LEN_BINS = [(0, 0, "0 s"), (1, 1, "1 s"), (2, 2, "2 s"), (3, 3, "3 s"), (4, 4, "4 s"), (5, 5, "5 s"),
            (6, 10, "6–10 s"), (11, 20, "11–20 s"), (21, 30, "21–30 s"), (31, 1e9, "> 30 s")]
CNT_BINS = ["0", "1", "2", "3", "4", "5", "6–10", "> 10"]
len_bin = lambda x: next(n for a, b, n in LEN_BINS if a <= round(x) <= b)
cnt_bin = lambda n: str(n) if n <= 5 else ("6–10" if n <= 10 else "> 10")
COLS = [("pred", False, "Predicted, raw"), ("pred", True, "Predicted, merged"),
        ("gt", False, "GT, raw"), ("gt", True, "GT, merged")]

ann = {r["qa_id"]: r for r in json.load(open(ROOT / "data/test_file.json"))}
qs = []
for o in records(ROOT / "custom/output" / RUN / "output.jsonl"):
    if o.get("status") != "ok" or o["output"]["stop_cause"] != "natural_stop":
        continue
    raw, a = o["output"]["raw_response"], ann[o["qa_id"]]
    gt = lambda m: [x for e in a["evidence"].get(m, []) for x in ivs(e["time"])]
    qs.append({"video": {"pred": field(raw, "visual_evidence", "audio_evidence"), "gt": gt("visual")},
               "audio": {"pred": field(raw, "audio_evidence", None), "gt": gt("audio")}})

CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--track:#f1f3f5;--s1:#257de0;--s2:#f47230}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--track:#1b2028;--s1:#338ced;--s2:#e76624}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
table{border-collapse:collapse}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;font-size:13px;color:var(--muted);text-align:left;vertical-align:bottom}
td.l{text-align:right;color:var(--muted);padding-right:14px}
tr.foot td{color:var(--muted);font-size:12px;border-bottom:0}
.cell{display:flex;align-items:center;gap:6px}
.track{width:150px;height:14px;background:var(--track);border-radius:0 3px 3px 0}
.bar{height:14px;border-radius:0 3px 3px 0}
.v{font-variant-numeric:tabular-nums;min-width:34px;text-align:right}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
.cap{font-size:12px;color:var(--muted);margin:0 0 6px}
</style></head><body>"""


def write(mod, kind, title, row_labels, unit_label, data, foot):
    cols = [c[2] for c in COLS]
    top = max(v for col in data for v, _, _ in col) or 1
    h = [CSS, f"<p class='cap'>{title}</p><table><tr><th></th>"]
    for (src, _, name) in COLS:
        h.append(f"<th><span class='sw' style='background:var(--{'s1' if src == 'pred' else 's2'})'></span>{name}</th>")
    h.append("</tr>")
    for i, lab in enumerate(row_labels):
        h.append(f"<tr><td class='l'>{lab}</td>")
        for j, (src, _, name) in enumerate(COLS):
            v, k, n = data[j][i]
            col = "var(--s1)" if src == "pred" else "var(--s2)"
            h.append(f"<td title='{name} · {lab}: {v:.1f}% ({k} of {n} {unit_label})'><div class='cell'><div class='track'>"
                     f"<div class='bar' style='width:{100 * v / top:.1f}%;background:{col}'></div></div>"
                     f"<span class='v'>{v:.1f}</span></div></td>")
        h.append("</tr>")
    h.append("<tr class='foot'><td class='l'></td>" + "".join(f"<td>{f}</td>" for f in foot) + "</tr></table></body></html>")
    (ASSETS / f"interval_{mod}_{kind}.html").write_text("".join(h))
    with open(ASSETS / f"interval_{mod}_{kind}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([kind] + [f"{c} %" for c in cols] + [f"{c} n" for c in cols])
        for i, lab in enumerate(row_labels):
            w.writerow([lab] + [f"{data[j][i][0]:.1f}" for j in range(4)] + [data[j][i][1] for j in range(4)])


ASSETS.mkdir(exist_ok=True)
for mod in ("video", "audio"):
    lens_cols, cnt_cols, foot_len, foot_cnt = [], [], [], []
    for src, merged, _ in COLS:
        L, N, allv = collections.Counter(), collections.Counter(), []
        for q in qs:
            iv = [tuple(x) for x in (merge(q[mod][src], MERGE_GAP) if merged else q[mod][src])]
            N[cnt_bin(len(iv))] += 1
            for s, e in iv:
                L[len_bin(e - s)] += 1
                allv.append(e - s)
        allv.sort()
        lens_cols.append([(100 * L[b] / len(allv), L[b], len(allv)) for *_, b in LEN_BINS])
        cnt_cols.append([(100 * N[b] / len(qs), N[b], len(qs)) for b in CNT_BINS])
        foot_len.append(f"median {allv[len(allv) // 2]:g} s · {len(allv)} intervals")
        foot_cnt.append(f"{len(qs)} questions")
    name = "Video" if mod == "video" else "Audio"
    write(mod, "length", f"{name}: interval length, % of intervals", [b for *_, b in LEN_BINS], "intervals", lens_cols, foot_len)
    write(mod, "count", f"{name}: intervals per question, % of questions", CNT_BINS, "questions", cnt_cols, foot_cnt)
print(f"{RUN}: {len(qs)} questions -> {ASSETS}")
