#!/usr/bin/env python3
"""Viewer for the meetings (streamlit): 📅 Weekly pages and 🎬 run qualitatives.

Weekly: one page per meeting from custom/reports/weeks/<date>/ (custom/tools/reports.py,
conventions in custom/reports/README.md): small scrollable diary box, the week's highlights
(markdown + "::: widget" blocks, including custom HTML charts), and a 📄 Report button.
Page and week are in the URL (?page=week&week=2026-12-04).

Run qualitatives, for one run and one question: the video, the question and options, ground truth
(answer and evidence with descriptions), the model's answer, scores and raw
response, and a timeline with GT evidence, predicted intervals and masked segments.

The video plays the audio the model received:
  * audio-mask runs: the 16 kHz waveform rebuilt with custom/audio_mask.py and the
    run's [settings], muxed onto the frames with ffmpeg. Its hash is checked against
    the one saved in output.jsonl (match = exactly what the model got; what you hear
    is that waveform after AAC encoding for the browser);
  * other runs: the file in the run's video_dir (e.g. the muted copies for av-mute).

Usage (from the repository root; open the port forwarded by VSCode):
  /nfs/data_lambda/enegrini/miniconda3/envs/av_env/bin/streamlit run custom/tools/viewer.py --server.port 8501 --server.headless true
Nothing is written to custom/output/.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import altair as alt
import pandas as pd
from scipy.stats import binomtest
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components

CUSTOM = Path(__file__).resolve().parents[1]
REPO = CUSTOM.parent
sys.path.insert(0, str(CUSTOM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_mask  # noqa: E402
import reports  # noqa: E402  (custom/tools/reports.py: weekly folders in custom/reports/)
from run_qwen_omni import INPUT_MODES  # noqa: E402  (also puts av_env's ffmpeg on PATH)
from runinfo import load_outputs, read_run_meta  # noqa: E402

OUT = CUSTOM / "output"
ANN = REPO / "data" / "test_file.json"
ROWS = ["GT visual", "GT audio", "pred visual", "pred audio", "masked"]
warnings.filterwarnings("ignore", message=".*audioread.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")


def mmss(s: float) -> str:
    return f"{int(s // 60):02d}:{s % 60:04.1f}"


@st.cache_data
def annotations() -> dict[int, dict]:
    return {r["qa_id"]: r for r in json.loads(ANN.read_text(encoding="utf-8"))}


def run_names() -> list[str]:
    return sorted(d.name for d in OUT.iterdir()
                  if d.is_dir() and not d.name.startswith("_") and read_run_meta(d) is not None)


@st.cache_data
def load_run(name: str):
    d = OUT / name
    res = d / "evaluation" / "results.json"
    questions = {q["qa_id"]: q for q in json.loads(res.read_text())["questions"]} if res.exists() else {}
    return read_run_meta(d), load_outputs(d), questions


@st.cache_data(max_entries=8, show_spinner="Rebuilding the audio the model received...")
def masked_video(video_path: str, qa_id: int, target: str, fill: str, pad: float) -> tuple[bytes, str]:
    """(mp4 bytes: original frames + masked 16 kHz audio, sha256 of the masked waveform)."""
    from qwen_omni_utils.v2_5.audio_process import process_audio_info
    # same call as the run (process_mm_info -> process_audio_info, use_audio_in_video=True)
    wav = process_audio_info([{"role": "user", "content": [{"type": "video", "video": video_path}]}],
                             use_audio_in_video=True)[0]
    masked, info = audio_mask.mask_for_question(annotations()[qa_id], wav, target, fill, pad)
    with tempfile.TemporaryDirectory(prefix="evaomni_viewer_") as tmp:
        sf.write(f"{tmp}/a.wav", masked, audio_mask.SR, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video_path, "-i", f"{tmp}/a.wav",
                        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        f"{tmp}/out.mp4"], check=True)
        return Path(f"{tmp}/out.mp4").read_bytes(), info["audio_sha256"]


COLORS = ["#2563eb", "#ea580c", "#60a5fa", "#fb923c", "#6b7280"]  # visual blue, audio orange, pred lighter, masked grey
TIMELINE_PLOT_H = 175  # px, plot area; with the axis the chart is ~205 px
# Run page fills the window without scrolling: fixed header line + top row (video | question box)
# + timeline. TOP_ROW = what is left of the viewport for the video and the scrollable question box.
TOP_ROW = "calc(100vh - 330px)"
RUN_PAGE_CSS = f"""<style>
[data-testid="stMain"] {{ overflow: hidden !important; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 3.2rem !important; padding-bottom: 0 !important; }}
div.st-key-videobox video {{ max-height: {TOP_ROW} !important; width: 100%; object-fit: contain; background: #000; }}
div.st-key-qbox {{ height: {TOP_ROW} !important; max-height: {TOP_ROW} !important; flex: none !important;
                   overflow-y: auto !important; flex-wrap: nowrap !important;
                   border: 1px solid rgba(128,128,128,0.3); border-radius: 0.5rem; padding: 0.6rem 0.9rem; }}
</style>"""


def timeline(rows: list[dict], domain: tuple[float, float], names: list[str] = ROWS, colors: list[str] = COLORS):
    """Bars at their real times; bars shorter than 0.5% of the visible span are drawn
    at that width so 1-2 s intervals stay visible (tooltip shows the real times).
    Rows with no interval say "none". The x axis is fixed to the domain (no zoom/pan:
    scrolling over the chart used to zoom it out far beyond the video's length)."""
    lo, hi = domain
    df = pd.DataFrame(rows, columns=["row", "start", "end"])
    df["from"], df["to"] = df["start"].map(mmss), df["end"].map(mmss)
    df["seconds"] = (df["end"] - df["start"]).round(1)
    df["draw_end"] = df[["end"]].max(axis=1).clip(lower=df["start"] + 0.005 * (hi - lo))
    empty = pd.DataFrame({"row": [r for r in names if r not in set(df["row"])], "x": lo})
    x = alt.X("start:Q", scale=alt.Scale(domain=[lo, hi], nice=False, zero=False), title=None,
              axis=alt.Axis(labelExpr="timeFormat(datum.value * 1000, '%M:%S')", grid=True, tickCount=20))
    y = alt.Y("row:N", sort=names, scale=alt.Scale(domain=names), title=None,
              axis=alt.Axis(labelFontSize=13, labelLimit=200))
    bars = alt.Chart(df).mark_bar(height=20, cornerRadius=2, clip=True).encode(
        x=x, x2="draw_end:Q", y=y,
        color=alt.Color("row:N", scale=alt.Scale(domain=names, range=colors), legend=None),
        tooltip=["row", "from", "to", "seconds"])
    none = alt.Chart(empty).mark_text(align="left", dx=4, color="#9ca3af", fontStyle="italic").encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=[lo, hi], nice=False, zero=False)), y=y, text=alt.value("none"))
    return (bars + none).properties(height=TIMELINE_PLOT_H)


def option_lines(options: str, gt: str, pred: str | None) -> str:
    """Options as markdown, with the GT and the predicted option marked."""
    out = []
    for line in options.splitlines():
        letter, tags = line[:1], []
        if letter == gt:
            tags.append(":green-background[**GT**]")
        if letter == pred:
            tags.append(":green-background[**pred ✓**]" if pred == gt else ":red-background[**pred ✗**]")
        text = line.replace("*", "\\*")
        out.append(f"- {' '.join(tags)} **{text}**" if tags else f"- {text}")
    return "\n".join(out)


# ------------------------------------------------------------------ page
st.set_page_config(page_title="EvaOmni viewer", layout="wide")

# Browser reload keeps the scroll position: saved per URL (page + week) in sessionStorage while
# scrolling, put back after a reload. The page grows as tables and widgets load, so it retries for
# up to 10 s and gives up as soon as you scroll, click or press a key yourself. Runs once per load.
_KEEP_SCROLL = """<script>(function(){if(window.__evaScroll)return;window.__evaScroll=1;
var K=function(){return 'evaScroll:'+location.pathname+location.search;};
var scroller=function(id){return (id&&document.querySelector('[data-testid="'+id+'"]'))||document.scrollingElement;};
var restoring=false,t;
document.addEventListener('scroll',function(e){if(restoring)return;var el=e.target===document?document.scrollingElement:e.target;
if(!el||!el.getAttribute)return;var id=el===document.scrollingElement?'':(el.getAttribute('data-testid')||'');
clearTimeout(t);t=setTimeout(function(){sessionStorage.setItem(K(),JSON.stringify({id:id,y:el.scrollTop}));},150);},true);
var s;try{s=JSON.parse(sessionStorage.getItem(K())||'null');}catch(e){}
if(!s||!(s.y>0))return;restoring=true;var t0=Date.now(),ok=0;
var stop=function(){restoring=false;clearInterval(iv);['wheel','touchstart','keydown','mousedown'].forEach(function(n){removeEventListener(n,stop,true);});};
['wheel','touchstart','keydown','mousedown'].forEach(function(n){addEventListener(n,stop,true);});
var iv=setInterval(function(){var el=scroller(s.id);if(el){if(Math.abs(el.scrollTop-s.y)>2)el.scrollTop=s.y;
ok=Math.abs(el.scrollTop-s.y)<=2?ok+1:0;}if(ok>=15||Date.now()-t0>10000)stop();},100);})();</script>"""
st.html(_KEEP_SCROLL, unsafe_allow_javascript=True)
ann = annotations()

PARSERS = ("strict", "permissive", "diag_no_brackets")
BASELINE = "qwen3omni_av_greedy_maxtok-2048"  # the masking runs say "otherwise as" this run
MASK_ORDER = {("evidence", "silence"): 1, ("evidence", "noise"): 2, ("random", "silence"): 3, ("random", "noise"): 4}


METRICS = ("Acc.", "C.G.", "B.G.")
TOP_PAGES = ("home", "weeks", "runs", "masked")  # leaving the weekly pages: forget the week


def go(page: str, run: str | None = None, week: str | None = None):
    """Page and week live in the URL (?page=week&week=2026-12-04), so a week can be bookmarked."""
    st.query_params["page"] = page
    if week:
        st.query_params["week"] = week
    elif page in TOP_PAGES:
        st.query_params.pop("week", None)
    if run:
        st.session_state["run"] = run
    for k in [k for k in st.session_state if k == "masked_table" or str(k).startswith("tbl_")]:
        del st.session_state[k]  # forget the row clicked in a runs table


@st.cache_data
def run_row(name: str) -> dict:
    """One run: started, description, n and the overall scores of every parser."""
    meta = read_run_meta(OUT / name) or {"run": {}, "settings": {}}
    res = OUT / name / "evaluation" / "results.json"
    summary = json.loads(res.read_text())["summary"] if res.exists() else {}
    row = {"run": name, "started": str(meta["run"].get("started", ""))[:16].replace("T", " "),
           "description": re.sub(r";?\s*otherwise as \S+\s*$", "", meta["run"].get("description", "")),
           "n": meta["settings"].get("subset_n")}
    for p in PARSERS:
        overall = (summary.get(p) or {}).get("Overall") or {}
        for k in METRICS:
            row[f"{p} {k}"] = overall.get(k)
    return row


def scores_table(rows: list[dict], info_cols: list[str], key: str, target: str = "all",
                 week: str | None = None, parsers=PARSERS, grey=None):
    """Runs with their overall scores, one tinted column group per parser. Clicking a row opens
    the run (page `target`). grey(row) -> True shades the info cells of that row (e.g. baseline)."""
    df = pd.DataFrame(rows)
    metric_cols = [f"{p} {k}" for p in parsers for k in METRICS]
    df = df[["run", *info_cols, *metric_cols]]
    st.markdown(" ".join(f'<span style="background:{PARSER_TINT[p]};padding:2px 8px;border-radius:4px;'
                         f'margin-right:6px">{p}</span>' for p in parsers), unsafe_allow_html=True)

    def tint(col: pd.Series) -> list[str]:
        return [f"background-color: {PARSER_TINT[col.name.split()[0]]}"] * len(col)

    styled = df.style.format("{:.1f}", subset=metric_cols, na_rep="—").apply(tint, subset=metric_cols)
    if grey:
        styled = styled.apply(lambda r: ["background-color: rgba(128,128,128,0.16)" if grey(r) else ""] * len(r),
                              axis=1, subset=["run", *info_cols])
    short = {"strict": "strict", "permissive": "perm.", "diag_no_brackets": "diag"}
    config = {"run": st.column_config.TextColumn(width="large"), "n": st.column_config.NumberColumn(width="small"),
              "description": st.column_config.TextColumn(width="large"),
              **{c: st.column_config.NumberColumn(f"{short[c.split()[0]]} {c.split()[1]}", width="small")
                 for c in metric_cols}}
    ev = st.dataframe(styled, hide_index=True, width="stretch", height=38 * (len(df) + 1) + 3,
                      on_select="rerun", selection_mode="single-row", key=key, column_config=config)
    if ev.selection.rows:
        go(target, df.iloc[ev.selection.rows[0]]["run"], week=week)
        st.rerun()


@st.cache_data
def masked_runs() -> list[dict]:
    """Baseline + full-benchmark audio-mask runs, in table order, with their overall scores."""
    rows = []
    for name in run_names():
        meta = read_run_meta(OUT / name)
        s, mask = meta["settings"], meta["settings"].get("audio_mask")
        if not (name == BASELINE or (mask and s.get("subset") == "full")):
            continue
        res = OUT / name / "evaluation" / "results.json"
        summary = json.loads(res.read_text())["summary"] if res.exists() else {}
        row = {"run": name,
               "audio masked": {"evidence": "evidence", "random": "random (control)"}[mask["target"]] if mask else "— (baseline)",
               "filled with": mask["fill"] if mask else "—",
               "repeat": name.rsplit("_", 1)[-1] if mask else "—",
               "n": s.get("subset_n"),
               "_order": (MASK_ORDER.get((mask["target"], mask["fill"]), 9) if mask else 0, name)}
        for p in PARSERS:
            overall = (summary.get(p) or {}).get("Overall") or {}
            for k in ("Acc.", "C.G.", "B.G."):
                row[f"{p} {k}"] = overall.get(k)
        rows.append(row)
    return sorted(rows, key=lambda r: r["_order"])


def page_home():
    st.title("EvaOmni viewer")
    st.caption("Qwen3-Omni on the audio-visual benchmark · runs in custom/output/ · weeklies in custom/reports/")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.subheader("📅 Weekly")
        ws = reports.weeks()
        st.markdown("One page per meeting: the diary of what was done since the previous meeting "
                    "and the week's highlights." + (f"\n\nLatest: **{ws[0].label}**" if ws else ""))
        st.button("Open", key="home_weeks", on_click=go, args=("weeks",), type="primary")
    with c2, st.container(border=True):
        st.subheader("🎬 Run qualitatives")
        st.markdown("Video, question, answer and timeline for every question of a run; "
                    "the audio-masked runs with their analysis.")
        st.button("Open", key="home_runs", on_click=go, args=("runs",))


def page_runs():
    st.button("← Home", on_click=go, args=("home",))
    st.title("🎬 Run qualitatives")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.subheader("🔇 Audio masked runs")
        st.markdown("Runs where part of the audio track was replaced by silence or noise "
                    "(the audio evidence, or random control segments), with their scores.")
        st.button("Open", key="runs_masked", on_click=go, args=("masked",), type="primary")
    with c2, st.container(border=True):
        st.subheader("📂 All runs")
        st.markdown("Every run in custom/output/, chosen from the sidebar menu.")
        st.button("Open", key="runs_all", on_click=go, args=("all",))


def page_masked():
    st.button("← Run qualitatives", on_click=go, args=("runs",))
    st.title("🔇 Audio masked runs")
    st.markdown(
        "All 1027 questions; greedy decoding, max_tokens 2048, otherwise identical to the baseline. "
        "Only the audio the model receives changes (frames untouched):\n"
        "- **evidence**: the question's annotated audio evidence (± 1 s pad, merged) is masked;\n"
        "- **random (control)**: the same number of segments with the same lengths, placed at random "
        "outside the evidence (7 questions cannot fit them: nothing masked there);\n"
        "- **silence** = zeros, **noise** = white noise; 10 ms fade; **r1 / r2** = two repeats of the same run.\n\n"
        "Scores in %, all questions, per parser (strict / permissive / diag_no_brackets): "
        "**Acc.** accuracy, **C.G.** coverage-grounded, **B.G.** IoU-grounded. "
        "**Click a row** to open the run.")
    rows = masked_runs()
    scores_table(rows, ["audio masked", "filled with", "repeat", "n"], key="masked_table", target="run",
                 grey=lambda r: r["repeat"] == "—")
    effects_section(rows)


# ------------------------------------------------------------------ masking effects (masked page)
PARSER_TINT = {"strict": "rgba(42,120,214,0.13)", "permissive": "rgba(235,104,52,0.13)",
               "diag_no_brackets": "rgba(27,175,122,0.15)"}
GOOD_TEXT, BAD_TEXT = "#16a34a", "#e5484d"  # readable on light and dark backgrounds
IOU_BINS = ["disjoint (IoU 0)", "IoU < 0.5", "IoU ≥ 0.5", "identical (IoU 1)"]
IOU_COLORS = ["#b7d3f6", "#6da7ec", "#2a78d6", "#104281"]  # one-hue ordinal ramp, light = less overlap


def signed_color(v) -> str:
    if v is None or pd.isna(v) or abs(v) < 0.05:
        return ""
    return f"color: {GOOD_TEXT if v > 0 else BAD_TEXT}; font-weight: 600"


def _merge(iv: list) -> list[tuple[float, float]]:
    out = []
    for a, b in sorted((float(a), float(b)) for a, b in iv if b > a):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _length(m: list) -> float:
    return sum(b - a for a, b in m)


def _inter(x: list, y: list) -> float:
    i = j = 0
    tot = 0.0
    while i < len(x) and j < len(y):
        tot += max(0.0, min(x[i][1], y[j][1]) - max(x[i][0], y[j][0]))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return tot


def av_pair(visual: list, audio: list) -> dict:
    """Agreement between one question's visual and audio intervals (each list merged into a union)."""
    v, a = _merge(visual or []), _merge(audio or [])
    both = bool(v) and bool(a)
    inter = _inter(v, a) if both else 0.0
    union = _length(v) + _length(a) - inter
    iou = inter / union if both and union > 0 else None
    return {"both": both, "iou": iou, "identical": both and v == a,
            "visual_s": _length(v) if v else None, "audio_s": _length(a) if a else None}


@st.cache_data
def av_agreement(name: str, source: str) -> pd.DataFrame:
    """One row per question: audio-visual agreement of the intervals; source = a parser or 'gt'."""
    qs = json.loads((OUT / name / "evaluation" / "results.json").read_text())["questions"]
    rows = []
    for q in qs:
        iv = q.get("gt") if source == "gt" else ((q.get("pred") or {}).get(source) or {})
        rows.append({"qa_id": q["qa_id"], "level": q["level"], **av_pair(iv.get("visual"), iv.get("audio"))})
    return pd.DataFrame(rows)


def iou_bin(r) -> str | None:
    if not r["both"]:
        return None
    return (IOU_BINS[3] if r["identical"] or r["iou"] >= 0.999 else IOU_BINS[0] if r["iou"] == 0
            else IOU_BINS[1] if r["iou"] < 0.5 else IOU_BINS[2])


@st.cache_data
def question_scores(name: str) -> dict[str, dict[int, dict]]:
    """parser -> qa_id -> {Acc., C.G., B.G.} (0-1 per question), plus 'level' and 'infeasible'."""
    qs = json.loads((OUT / name / "evaluation" / "results.json").read_text())["questions"]
    out = {p: {q["qa_id"]: q["scores"].get(p) or {} for q in qs} for p in PARSERS}
    out["level"] = {q["qa_id"]: q["level"] for q in qs}
    out["infeasible"] = {int(k) for k, v in load_outputs(OUT / name).items()
                         if (v.get("audio_mask") or {}).get("control_infeasible")}
    return out


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def mcnemar(run_a: str, run_b: str, parser: str, exclude=frozenset()) -> tuple[float, float, int]:
    """Acc. of run_a minus run_b (points) on the questions both have (minus `exclude`),
    the exact McNemar p-value, and the number of paired questions."""
    a, b = question_scores(run_a)[parser], question_scores(run_b)[parser]
    qs = [q for q in a if q in b and q not in exclude]
    ok_a = {q: a[q].get("Acc.") == 1 for q in qs}
    ok_b = {q: b[q].get("Acc.") == 1 for q in qs}
    only_a = sum(ok_a[q] and not ok_b[q] for q in qs)
    only_b = sum(ok_b[q] and not ok_a[q] for q in qs)
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    return (100 * (only_a - only_b) / len(qs) if qs else float("nan")), p, len(qs)


def vs_control(ev: str, ctrl: str, parser: str) -> tuple[float, float]:
    """Acc. of an evidence run minus its control run (points), and the exact McNemar p-value.
    Paired over the same questions, without the control_infeasible ones (no random mask there)."""
    d, p, _ = mcnemar(ev, ctrl, parser, question_scores(ctrl)["infeasible"])
    return d, p


def compare_section(baseline: str, runs: list[str], parser: str | None = None, key: str = "cmp"):
    """Generic comparison of runs against a baseline: overall scores with deltas (McNemar on Acc.,
    paired on the common questions) and accuracy by level."""
    if parser is None:
        parser = st.radio("Parser", PARSERS, index=1, horizontal=True, key=f"{key}_parser")
    names = [baseline, *runs]
    tab, sig = [], {}
    base = run_row(baseline)
    for n in names:
        r = run_row(n)
        row = {"run": n}
        for k in METRICS:
            row[k] = r[f"{parser} {k}"]
            row[f"Δ {k}"] = None if n == baseline or r[f"{parser} {k}"] is None else r[f"{parser} {k}"] - base[f"{parser} {k}"]
        tab.append(row)
        if n != baseline:
            d, p, nq = mcnemar(n, baseline, parser)
            sig[n] = f"{d:+.1f} {stars(p)} (n={nq})"
    t = pd.DataFrame(tab).set_index("run")
    t["paired Δ Acc."] = [sig.get(n, "—") for n in t.index]
    t = t[["Acc.", "Δ Acc.", "paired Δ Acc.", "C.G.", "Δ C.G.", "B.G.", "Δ B.G."]]
    dcols = ["Δ Acc.", "Δ C.G.", "Δ B.G."]
    num = t[dcols].astype(float)
    for c in dcols:
        t[c] = ["—" if pd.isna(v) else f"{v:+.1f}" for v in num[c]]
    st.caption(f"{parser}, in %. Δ = run − baseline (first row), points. *paired Δ Acc.* = same on the questions both "
               "runs answered, exact McNemar test: \\* p < 0.05, \\*\\* p < 0.01, \\*\\*\\* p < 0.001, n.s.")
    st.dataframe(t.style.format("{:.1f}", subset=list(METRICS), na_rep="—")
                 .apply(lambda col: [signed_color(v) for v in num[col.name]], subset=dcols)
                 .set_properties(subset=[*dcols, "paired Δ Acc."], **{"text-align": "right"}),
                 width="stretch", height=38 * (len(t) + 1) + 3)

    lv = question_scores(baseline)["level"]

    def acc(name: str, level: int | None) -> float:
        s = question_scores(name)[parser]
        qs = [q for q in s if level is None or lv.get(q) == level]
        return 100 * sum(s[q].get("Acc.") == 1 for q in qs) / len(qs) if qs else float("nan")

    levels = [("Level 1", 1), ("Level 2", 2), ("Level 3", 3), ("Overall", None)]
    lt = pd.DataFrame([{"run": n, **{c: acc(n, l) for c, l in levels}} for n in names]).set_index("run")
    delta = lt - lt.iloc[0]
    show = lt.copy().astype(object)
    for c in show.columns:
        show[c] = [f"{v:.1f}" if i == 0 else f"{v:.1f}  ({dv:+.1f})" for i, (v, dv) in enumerate(zip(lt[c], delta[c]))]
    st.caption(f"{parser} Acc. by level, in % (Δ vs baseline).")
    st.dataframe(show.style.apply(lambda col: ["" if i == 0 else
                                               f"background-color: rgba({'227,73,72' if dv < 0 else '42,120,214'},"
                                               f"{min(0.45, abs(dv) / 8):.2f})" for i, dv in enumerate(delta[col.name])]),
                 width="stretch")


def effects_section(rows: list[dict], key: str = "effects"):
    st.divider()
    st.header("Effect of the masking")
    parser = st.radio("Parser", PARSERS, index=1, horizontal=True, key=f"{key}_parser")
    base = next(r for r in rows if r["repeat"] == "—")
    runs = [r for r in rows if r["repeat"] != "—"]
    cond = lambda r: f"{r['audio masked'].split()[0]} · {r['filled with']}"
    conds = list(dict.fromkeys(cond(r) for r in runs))

    # 1. overall scores and deltas vs baseline, one row per run
    d = pd.DataFrame([{"condition": cond(r), "target": r["audio masked"], "repeat": r["repeat"], "metric": k,
                       "delta": r[f"{parser} {k}"] - base[f"{parser} {k}"], "value": r[f"{parser} {k}"]}
                      for r in runs for k in ("Acc.", "C.G.", "B.G.")])
    mean = d.groupby(["condition", "target", "metric"], as_index=False)[["delta", "value"]].mean()
    ev_acc = mean[(mean.metric == "Acc.") & (mean.target == "evidence")].set_index("condition")["delta"]
    rd_acc = mean[(mean.metric == "Acc.") & (mean.target != "evidence")].set_index("condition")["delta"]
    spread = d.groupby(["condition", "metric"])["delta"].agg(lambda s: s.max() - s.min()).max()
    st.markdown(
        f"**In short** ({parser}, baseline Acc. {base[f'{parser} Acc.']:.1f} / C.G. {base[f'{parser} C.G.']:.1f} / "
        f"B.G. {base[f'{parser} B.G.']:.1f}): masking the **audio evidence** changes accuracy by "
        + ", ".join(f"**{v:+.1f}** ({c.split(' · ')[1]})" for c, v in ev_acc.items())
        + " points; masking **random segments of the same length** (control) by "
        + ", ".join(f"**{v:+.1f}** ({c.split(' · ')[1]})" for c, v in rd_acc.items())
        + f". Run-to-run noise (r1 vs r2, greedy) is at most {spread:.1f} points.")

    st.subheader("1 · Change vs baseline")
    st.caption(f"{parser}, all 1027 questions, in %. Δ = run − baseline, in points: "
               ":green[**green**] = better than the baseline, :red[**red**] = worse. "
               "*Δ Acc. vs control* = evidence run − random run with the same fill and repeat (same questions, "
               "without the 7 where the control mask did not fit); exact McNemar test on the questions that "
               "change outcome: \\* p < 0.05, \\*\\* p < 0.01, \\*\\*\\* p < 0.001, n.s. = not significant.")
    tab = [{"run": "baseline (no masking)", **{k: base[f"{parser} {k}"] for k in ("Acc.", "C.G.", "B.G.")}}]
    for r in runs:
        tab.append({"run": f"{cond(r)} · {r['repeat']}",
                    **{c: v for k in ("Acc.", "C.G.", "B.G.")
                       for c, v in ((k, r[f"{parser} {k}"]), (f"Δ {k}", r[f"{parser} {k}"] - base[f"{parser} {k}"]))}})
    ctrl = {(r["filled with"], r["repeat"]): r["run"] for r in runs if r["audio masked"] != "evidence"}
    vc = {"baseline (no masking)": (None, None)}
    for r in runs:
        c = ctrl.get((r["filled with"], r["repeat"]))
        vc[f"{cond(r)} · {r['repeat']}"] = vs_control(r["run"], c, parser) if r["audio masked"] == "evidence" and c else (None, None)
    t1 = pd.DataFrame(tab).set_index("run")
    t1["Δ Acc. vs control"] = [vc[i][0] for i in t1.index]
    t1 = t1[["Acc.", "Δ Acc.", "Δ Acc. vs control", "C.G.", "Δ C.G.", "B.G.", "Δ B.G."]]
    dcols = ["Δ Acc.", "Δ Acc. vs control", "Δ C.G.", "Δ B.G."]
    num = t1[dcols].astype(float)
    for c in dcols:  # as text: streamlit shows "None" for a missing number (baseline row)
        t1[c] = ["—" if pd.isna(v) else f"{v:+.1f}" for v in num[c]]
    t1["Δ Acc. vs control"] = [v if v == "—" else f"{v} {stars(vc[i][1])}"
                               for i, v in zip(t1.index, t1["Δ Acc. vs control"])]
    st.dataframe(t1.style.format("{:.1f}", subset=["Acc.", "C.G.", "B.G."])
                 .apply(lambda col: [signed_color(v) for v in num[col.name]], subset=dcols)
                 .set_properties(subset=dcols, **{"text-align": "right"}),
                 width="stretch", height=38 * (len(t1) + 1) + 3)

    # 3. by level
    st.subheader("2 · Accuracy by level")
    st.caption(f"{parser} Acc. in %; Δ = condition (mean of r1, r2) − baseline. "
               "Level 1 has 436 questions, level 2 438, level 3 153.")
    lv = question_scores(base["run"])["level"]

    def acc(name: str, level: int | None) -> float:
        s = question_scores(name)[parser]
        qs = [q for q in s if level is None or lv[q] == level]
        return 100 * sum(s[q].get("Acc.") == 1 for q in qs) / len(qs)

    levels = [("Level 1", 1), ("Level 2", 2), ("Level 3", 3), ("Overall", None)]
    tab = [{"condition": "baseline (no masking)", **{n: acc(base["run"], l) for n, l in levels}}]
    for c in conds:
        names = [r["run"] for r in runs if cond(r) == c]
        tab.append({"condition": c, **{n: sum(acc(x, l) for x in names) / len(names) for n, l in levels}})
    t = pd.DataFrame(tab).set_index("condition")
    delta = t - t.iloc[0]
    show = t.copy().astype(object)
    for c in show.columns:
        show[c] = [f"{v:.1f}" if i == 0 else f"{v:.1f}  ({dv:+.1f})" for i, (v, dv) in enumerate(zip(t[c], delta[c]))]

    def shade(col: pd.Series) -> list[str]:
        out = []
        for i, dv in enumerate(delta[col.name]):
            a = min(0.45, abs(dv) / 8)
            out.append("" if i == 0 else f"background-color: rgba({'227,73,72' if dv < 0 else '42,120,214'},{a:.2f})")
        return out

    st.dataframe(show.style.apply(shade), width="stretch")

    # 3. audio-visual agreement of the intervals
    st.subheader("3 · Do the visual and audio intervals coincide?")
    st.caption(
        "Per question, the visual intervals (merged into one set of seconds) are compared with the audio intervals: "
        "**IoU** = seconds in both ÷ seconds in either; *identical* = exactly the same intervals. "
        "Only questions with at least one visual **and** one audio interval are compared (column *both given*). "
        f"First row: the dataset annotations; the other rows: the model's predicted intervals ({parser}).")
    sources = [("dataset annotations (GT)", base["run"], "gt"), ("baseline (no masking)", base["run"], parser)]
    sources += [(f"{cond(r)} · {r['repeat']}", r["run"], parser) for r in runs]
    stats, bins = [], []
    for label, name, src in sources:
        a = av_agreement(name, src)
        b = a[a["both"]]
        stats.append({"intervals of": label,
                      "both given %": 100 * len(b) / len(a),
                      "identical %": 100 * b["identical"].mean() if len(b) else None,
                      "mean IoU": b["iou"].mean() if len(b) else None,
                      "median IoU": b["iou"].median() if len(b) else None,
                      "mean visual s": a["visual_s"].mean(), "mean audio s": a["audio_s"].mean()})
        counts = b.apply(iou_bin, axis=1).value_counts() if len(b) else pd.Series(dtype=int)
        bins += [{"intervals of": label, "bin": k, "order": i, "questions": int(counts.get(k, 0)),
                  "share": counts.get(k, 0) / len(b) if len(b) else 0} for i, k in enumerate(IOU_BINS)]
    labels = [s[0] for s in sources]
    left, right = st.columns([1, 1])
    with left:
        bdf = pd.DataFrame(bins)
        chart = alt.Chart(bdf).mark_bar(height=22, stroke="white", strokeWidth=1).encode(
            x=alt.X("share:Q", stack="normalize", title="share of the questions with both given",
                    axis=alt.Axis(format="%", orient="top")),
            y=alt.Y("intervals of:N", sort=labels, title=None,
                    axis=alt.Axis(labelFontSize=12, labelLimit=260, labelOverlap=False)),
            color=alt.Color("bin:N", sort=IOU_BINS, scale=alt.Scale(domain=IOU_BINS, range=IOU_COLORS),
                            legend=alt.Legend(title=None, orient="bottom", columns=2)),
            order=alt.Order("order:Q"),
            tooltip=["intervals of", "bin", "questions", alt.Tooltip("share:Q", format=".1%")])
        st.altair_chart(chart.properties(height=35 * len(labels)), width="stretch",
                        height=35 * len(labels) + 110)  # rows = table row height; + axis and legend
    with right:
        sdf = pd.DataFrame(stats).set_index("intervals of")
        st.dataframe(sdf.style.format({"both given %": "{:.1f}", "identical %": "{:.1f}", "mean IoU": "{:.2f}",
                                       "median IoU": "{:.2f}", "mean visual s": "{:.1f}", "mean audio s": "{:.1f}"},
                                      na_rep="—")
                     .apply(lambda r: ["background-color: rgba(128,128,128,0.16)" if r.name.startswith("dataset")
                                       else ""] * len(r), axis=1),
                     width="stretch", height=38 * (len(sdf) + 1) + 3)


# ------------------------------------------------------------------ one example (run page + ::: video)
def example_view(run: str, qa: int, parser: str = "permissive", audio: str = "model input",
                 zoom: str = "whole video", key: str | None = None) -> str:
    """Video, question box and timeline of one question of one run. key=None: the run page
    (fixed no-scroll layout); otherwise an example embedded in a weekly page.
    Returns a note on the audio played (hash check of the rebuilt masked waveform)."""
    meta, outputs, questions = load_run(run)
    settings = meta["settings"]
    mask = settings.get("audio_mask")
    rec, out, q = ann[qa], outputs[str(qa)], questions.get(qa, {})
    description = re.sub(r";?\s*otherwise as \S+\s*$", "", meta["run"].get("description", ""))
    if key is None:
        st.markdown(RUN_PAGE_CSS, unsafe_allow_html=True)
    st.markdown(f"**{run}** — {description}")

    video_dir = Path(settings.get("video_dir", REPO / "data" / "resized_video"))
    if not video_dir.is_dir():  # run made on another machine: same folder under this repo
        video_dir = next((d for d in (REPO / "data" / video_dir.name, CUSTOM / "media" / video_dir.name)
                          if d.is_dir()), video_dir)
    video_path = str(video_dir / f"{rec['video_id']}.mp4")
    duration = out.get("video_seconds") or out.get("audio_seconds") or 0.0

    # timeline rows
    rows = [{"row": f"GT {m}", "start": a, "end": b}
            for m in ("visual", "audio") for a, b in (audio_mask.parse_time(e["time"]) for e in rec["evidence"][m])]
    pred = (q.get("pred") or {}).get(parser) or {}
    rows += [{"row": f"pred {m}", "start": a, "end": b} for m in ("visual", "audio") for a, b in pred.get(m, [])]
    info = out.get("audio_mask") or {}
    rows += [{"row": "masked", "start": a, "end": b} for a, b in info.get("segments_s", [])]

    note = ""
    left, right = st.columns([1, 1])
    with left, st.container(key="videobox" if key is None else f"{key}_video"):
        if mask and audio.startswith("model"):
            data, sha = masked_video(video_path, qa, mask["target"], mask["fill"], mask["pad_s"])
            st.video(data)
            note = (("✅ same waveform as the run (hash matches)" if sha == info.get("audio_sha256")
                     else "⚠️ hash differs from the run: this is NOT exactly what the model received")
                    + (" · control_infeasible: nothing masked" if info.get("control_infeasible") else ""))
        else:
            st.video(video_path)
        if key is not None and note:
            st.caption("audio = model input (masked) · " + note)

    box = st.container(key="qbox") if key is None else st.container(height=430, border=True, key=f"{key}_q")
    with right, box:
        st.markdown(f"**qa {qa}** · L{rec['level']} · {rec['capability']} · video {rec['video_id']} "
                    f"({mmss(duration)})")
        st.markdown(rec["question"])
        pred_answer = pred.get("answer")
        verdict = ("" if pred_answer is None else " ✓" if pred_answer == rec["answer"] else " ✗")
        st.markdown(f"GT: **{rec['answer']}** · pred ({parser}): **{pred_answer or '—'}**{verdict}"
                    f" · status `{out.get('status')}`")
        st.markdown(option_lines(rec["options"], rec["answer"], pred_answer))
        scores = q.get("scores", {})
        table = [{"parser": p, "answer": ((q.get("pred") or {}).get(p) or {}).get("answer"), **scores.get(p, {})}
                 for p in PARSERS if p in scores]
        if table:
            st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        else:
            st.caption("run not scored yet (custom/score.py)")
        with st.expander("Raw response", expanded=key is None):
            st.code(out.get("raw_response") or out.get("error", ""), language="json", wrap_lines=True)
        with st.expander("GT evidence"):
            for m in ("visual", "audio"):
                for e in rec["evidence"][m]:
                    st.markdown(f"**{m}** `{e['time']}` — {e['description']}")

    # full-width timeline under video and question
    if duration:
        span = [(r["start"], r["end"]) for r in rows]
        if not zoom.startswith("around") or not span:
            domain = (0.0, duration)
        else:
            a, b = min(s for s, _ in span), max(e for _, e in span)
            m = max(10.0, 0.15 * (b - a))
            domain = (max(0.0, a - m), min(duration, b + m))
        st.altair_chart(timeline(rows, domain), width="stretch")
    return note


# ------------------------------------------------------------------ widgets of highlights.md / report.md
def _as_list(v) -> list[str]:
    return v if isinstance(v, list) else [v]


def _asset(week: reports.Week, path: str) -> Path:
    p = week.dir / path
    if not p.exists():
        raise FileNotFoundError(f"{path} not found in {week.dir}")
    return p


# height=auto: the page resizes its own frame to its content (Streamlit's frames are same-origin:
# sandbox allow-same-origin + allow-scripts), so there is no empty space under a short table.
_FIT_SCRIPT = """<script>(function(){function fit(){var f=window.frameElement,b=document.body;if(!f||!b)return;
var s=getComputedStyle(b),h=Math.ceil(b.scrollHeight+parseFloat(s.marginTop)+parseFloat(s.marginBottom))+2;
if(Math.abs(f.offsetHeight-h)>1){f.style.height=h+'px';f.setAttribute('height',h);}
var c=f.parentElement;if(c&&c.getAttribute('data-testid')==='stElementContainer'&&c.style.height!==h+'px'){
c.style.height=h+'px';c.style.flex='0 0 '+h+'px';}}
addEventListener('load',fit);addEventListener('resize',fit);
if(window.ResizeObserver)new ResizeObserver(fit).observe(document.body);fit();})();</script>"""


# Tables as wide as their content, not as the page: no columns stretched over empty space.
# A wider table than the frame scrolls sideways. ::: html ... wide=true keeps the page's own widths.
_NARROW_CSS = "<style>table{width:auto!important;max-width:100%}body{overflow-x:auto}</style>"


def _flag(v) -> bool:
    """Widget flag written as wide=true / wide=false (reports.parse_args keeps it a string)."""
    return v is True or str(v).strip().lower() in ("true", "1", "yes")


def w_html(week, path, key, height=500, scrolling=True, wide=False):
    html = _asset(week, path).read_text(encoding="utf-8")
    if not _flag(wide):
        html = html.replace("</head>", _NARROW_CSS + "</head>", 1) if "</head>" in html else _NARROW_CSS + html
    if height == "auto":
        html = html.replace("</body>", _FIT_SCRIPT + "</body>") if "</body>" in html else html + _FIT_SCRIPT
        components.html(html, height=400, scrolling=True)  # 400 + scrollbar only if the script cannot run
        return
    components.html(html, height=int(height), scrolling=bool(scrolling))


def w_image(week, path, key, caption=None):
    st.image(str(_asset(week, path)), caption=caption)


def w_table(week, path, key, height=None, highlight=None, wide=False):
    """highlight=<text>: rows whose first column contains <text> get a light yellow background.
    The table is as wide as its columns; wide=true stretches it to the page width."""
    df = pd.read_csv(_asset(week, path))
    shown = df
    if highlight:
        # values exactly as written in the CSV (no "None" for empty cells, 0.80 stays 0.80)
        raw = pd.read_csv(_asset(week, path), dtype=str, keep_default_na=False)
        hl = raw.iloc[:, 0].str.contains(str(highlight), regex=False)
        bg = "background-color: rgba(250, 204, 21, 0.22)"
        shown = raw.style.apply(lambda r: [bg if hl[r.name] else ""] * len(r), axis=1)
    st.dataframe(shown, hide_index=True, width="stretch" if _flag(wide) else "content",
                 **({"height": int(height)} if height else {}))


def w_runs_table(week, *names, key, runs=None, parser=None):
    names = _as_list(runs) if runs else list(names)
    scores_table([run_row(n) for n in names], ["started", "description", "n"], key=f"tbl_{key}",
                 week=week.name, parsers=_as_list(parser) if parser else PARSERS)


def w_effects(week, key, baseline, runs, parser=None):
    compare_section(baseline, _as_list(runs), parser, key=key)


def w_video(week, key, run, qa_id, parser="permissive", audio="model", zoom="whole video"):
    example_view(run, int(qa_id), parser, audio, "around" if str(zoom).startswith(("around", "interval")) else zoom,
                 key=key)


def w_run(week, *names, key):
    cols = st.columns(max(1, len(names)))
    for c, n in zip(cols, names):
        c.button(f"🎬 {n}", key=f"{key}_{n}", on_click=go, args=("all", n), kwargs={"week": week.name})


def w_masking_effects(week, key):
    effects_section(masked_runs(), key=key)


# ------------------------------------------------------------------ ::: punctum_grounded_wrong
PUNCTUM_RESULTS = Path("/nfs/data_lambda/enegrini/PunctumOmni/results/evaomni")
PG_ROWS = ["GT visual", "GT audio", "Punctum3"]
PG_COLORS = ["#2563eb", "#ea580c", "#7c3aed"]  # GT visual blue, GT audio orange, Punctum3's one interval violet


@st.cache_data
def punctum_grounded_wrong(run: str) -> list[dict]:
    """Questions of a PunctumOmni run (rescored with our scorer by custom/punctum_to_ours.py, parser
    permissive) answered wrong, with IoU a / IoU v of its interval against the GT audio / visual evidence
    (unions, custom/intervals.py) and their mean; sorted by the mean, best first."""
    import intervals as iv
    res = json.loads((PUNCTUM_RESULTS / run / "ours" / "results.json").read_text(encoding="utf-8"))
    raw = load_outputs(PUNCTUM_RESULTS / run / "ours")
    out = []
    for q in res["questions"]:
        if (q["scores"]["permissive"] or {}).get("Acc."):
            continue
        p = q["pred"]["permissive"] or {"answer": None, "audio": [], "visual": []}
        a, v = (iv.iou(iv.union(p[m]), iv.union(q["gt"][m])) or 0.0 for m in ("audio", "visual"))
        out.append({"qa": q["qa_id"], "answer": p.get("answer"), "interval": iv.union(p["visual"] or p["audio"]),
                    "iou_a": a, "iou_v": v, "mean": (a + v) / 2,
                    "raw": (raw.get(str(q["qa_id"])) or {}).get("raw_response_original", "")})
    return sorted(out, key=lambda r: (-r["mean"], r["qa"]))


def w_punctum_grounded_wrong(week, key, run="punctum3_sft", min_iou=0.3):
    """Punctum3's wrong answers with mean IoU >= min_iou, best grounding first, one at a time: video with
    its audio, question and options (correct / Punctum3's), GT evidence, Punctum3's interval, timeline.
    Level filter and a slider that can only raise the IoU threshold."""
    lo = float(min_iou)
    allq = [r for r in punctum_grounded_wrong(run) if r["mean"] >= lo]
    c1, c2, c3 = st.columns([1, 2, 2])
    level = c1.selectbox("Level", ["all", 1, 2, 3], key=f"{key}_level")
    thr = c2.slider("Mean IoU at least", lo, 1.0, lo, 0.05, key=f"{key}_thr")
    zoom = c3.radio("Timeline", ["around the intervals", "whole video"], horizontal=True, key=f"{key}_zoom")
    qs = [r for r in allq if r["mean"] >= thr and (level == "all" or ann[r["qa"]]["level"] == level)]
    if not qs:
        st.info("No question with these filters.")
        return
    ids = [r["qa"] for r in qs]
    sk = f"{key}_qa"
    if st.session_state.get(sk) not in ids:
        st.session_state[sk] = ids[0]

    def step(d: int):
        st.session_state[sk] = ids[(ids.index(st.session_state[sk]) + d) % len(ids)]

    n1, n2, n3 = st.columns([1, 4, 1])
    n1.button("◀ prev", on_click=step, args=(-1,), width="stretch", key=f"{key}_prev")
    n3.button("next ▶", on_click=step, args=(1,), width="stretch", key=f"{key}_next")
    by = {r["qa"]: r for r in qs}
    n2.selectbox("Question", ids, key=sk, label_visibility="collapsed",
                 format_func=lambda q: f"{ids.index(q) + 1} of {len(ids)} · qa {q} · L{ann[q]['level']} · "
                                       f"mean IoU {by[q]['mean']:.2f}")
    r, rec = by[st.session_state[sk]], ann[st.session_state[sk]]

    left, right = st.columns([1, 1])
    with left:
        st.video(str(REPO / "data" / "resized_video" / f"{rec['video_id']}.mp4"))
    with right, st.container(height=430, border=True, key=f"{key}_q"):
        st.markdown(f"**qa {r['qa']}** · L{rec['level']} · {rec['capability']} · video {rec['video_id']}")
        st.markdown(rec["question"])
        st.markdown(option_lines(rec["options"], rec["answer"], r["answer"])
                    .replace("**pred ✗**", "**Punctum3 ✗**").replace("**GT**", "**correct**"))

    st.markdown(f"**IoU a** {r['iou_a']:.2f} · **IoU v** {r['iou_v']:.2f} · **mean IoU** {r['mean']:.2f}")
    lines = [f"**GT {m}** `{e['time']}` — {e['description']}" for m in ("audio", "visual") for e in rec["evidence"][m]]
    lines.append("**Punctum3** " + (" ".join(f"`[{mmss(a)} - {mmss(b)}]`" for a, b in r["interval"]) or "no interval")
                 + f" — raw output: `{r['raw'].strip().replace(chr(10), ' · ')}`")
    st.markdown("  \n".join(lines))

    rows = [{"row": f"GT {m}", "start": a, "end": b}
            for m in ("visual", "audio") for a, b in (audio_mask.parse_time(e["time"]) for e in rec["evidence"][m])]
    rows += [{"row": "Punctum3", "start": a, "end": b} for a, b in r["interval"]]
    if zoom.startswith("around"):
        a, b = min(x["start"] for x in rows), max(x["end"] for x in rows)
        m = max(10.0, 0.15 * (b - a))
        domain = (max(0.0, a - m), b + m)
    else:
        domain = (0.0, max(video_seconds(rec["video_id"]), max(x["end"] for x in rows)))
    st.altair_chart(timeline(rows, domain, PG_ROWS, PG_COLORS), width="stretch")


@st.cache_data
def video_seconds(video_id: str) -> float:
    import av
    with av.open(str(REPO / "data" / "resized_video" / f"{video_id}.mp4")) as c:
        return c.duration / 1e6


# ------------------------------------------------------------------ ::: shuffled_examples
SHUFFLED = [("original", "Original video"), ("gtfixed", "A · GT in place, rest shuffled"), ("all", "B · everything shuffled")]
_RAMP = ((214, 239, 233), (8, 72, 62))  # start -> end of the original video, one hue


def _ramp(x: float) -> str:
    return "rgb(" + ",".join(str(round(a + (b - a) * x)) for a, b in zip(*_RAMP)) + ")"


def shuffled_strip(v: dict, seconds: float) -> str:
    """The video as pieces of 10 s coloured by their place in the original video; under it GT and predicted intervals."""
    pc = lambda t: 100 * min(t, seconds) / seconds  # noqa: E731
    row = lambda name, inner, cls="": f"<div class='r {cls}'><span>{name}</span><div class='t'>{inner}</div></div>"  # noqa: E731
    pieces = "".join(
        f"<i title='now {mmss(a)[:5]}–{mmss(b)[:5]}, in the original from {mmss(o)[:5]}' "
        f"style='left:{pc(a):.2f}%;width:{pc(b) - pc(a):.2f}%;background:{_ramp(o / seconds)}'></i>" for a, b, o in v["pieces"])
    html = [row("Video", pieces, "p")]
    for who, name, colour in (("gt", "GT", "#257de0"), ("pred", "Model", "#f47230")):
        for m in ("visual", "audio"):
            bars = "".join(f"<i title='{name} {m} {mmss(a)[:5]}–{mmss(b)[:5]}' style='left:min({pc(a):.2f}%,calc(100% - 4px));"
                           f"width:max(4px,{pc(b) - pc(a):.2f}%);background:{colour}'></i>" for a, b in v[who][m])
            html.append(row(f"{name} {m}", bars or "<em>none</em>"))
    ends = f"<div class='r'><span></span><div class='x'><b>00:00</b><b>{mmss(seconds / 2)[:5]}</b><b>{mmss(seconds)[:5]}</b></div></div>"
    return ("""<html><head><style>:root{--fg:#191919;--muted:#666;--bg:#fff;--track:#f1f2f4}
@media (prefers-color-scheme: dark){:root{--fg:#efefef;--muted:#9c9c9c;--bg:#0e1117;--track:#1c222b}}
body{margin:0;background:var(--bg);color:var(--fg);font:12px system-ui,sans-serif}
.r{display:flex;align-items:center;margin-bottom:3px}.r>span{width:78px;flex:none}
.t{position:relative;flex:1;height:12px;background:var(--track);overflow:hidden}.p .t{height:22px}
.t i{position:absolute;top:0;bottom:0;box-sizing:border-box}.p i{border-right:1px solid var(--bg)}
em{position:absolute;left:4px;font-size:11px;line-height:12px;color:var(--muted)}
.x{flex:1;display:flex;justify-content:space-between;color:var(--muted)}.x b{font-weight:400}</style></head><body>"""
            + "".join(html) + ends + "</body></html>")


def w_shuffled_examples(week, path, key):
    """Example questions with the original and the shuffled videos side by side, a strip with the pieces under each.
    Data and videos: scripts/shuffled_examples.py of the week."""
    ex = json.loads(_asset(week, path).read_text(encoding="utf-8"))
    sk = f"{key}_i"

    def step(d: int):
        st.session_state[sk] = (st.session_state.get(sk, 0) + d) % len(ex)

    n1, n2, n3 = st.columns([1, 4, 1])
    n1.button("◀ prev", on_click=step, args=(-1,), width="stretch", key=f"{key}_prev")
    n3.button("next ▶", on_click=step, args=(1,), width="stretch", key=f"{key}_next")
    i = n2.selectbox("Example", range(len(ex)), key=sk, label_visibility="collapsed", format_func=lambda i: (
        f"{i + 1} of {len(ex)} · {ex[i]['group']} · qa {ex[i]['qa_id']} · L{ex[i]['level']} · video {ex[i]['video_id']}"))
    e, rec = ex[i], ann[ex[i]["qa_id"]]
    st.markdown(f"**QUESTION:** **{rec['question']}**")
    options = {line[:1]: line for line in rec["options"].splitlines()}
    st.markdown(f"Correct answer: **{options.get(rec['answer'], rec['answer'])}**")
    for col, (mode, name) in zip(st.columns(3), SHUFFLED):
        v = e["versions"][mode]
        with col:
            st.markdown(f"**{name}**")
            video = (REPO / "data/resized_video" / f"{e['video_id']}.mp4" if mode == "original"
                     else CUSTOM / "media/shuffle_examples" / f"qa{e['qa_id']}_{mode}.mp4")
            if video.exists():
                st.video(str(video))
            else:
                st.info(f"Video not on this machine: run {week.name}/scripts/shuffled_examples.py")
            components.html(shuffled_strip(v, e["seconds"]), height=108)
            st.markdown(f"Model: {'✅' if v['right'] else '❌'} {options.get(v['answer'], v['answer'] or 'no answer')}")
    with st.expander("All the options and the GT evidence"):
        st.markdown(option_lines(rec["options"], rec["answer"], None))
        for m in ("visual", "audio"):
            for x in rec["evidence"][m]:
                st.markdown(f"**{m}** `{x['time']}` (original video) — {x['description']}")


WIDGETS = {"html": w_html, "image": w_image, "table": w_table, "runs_table": w_runs_table,
           "effects": w_effects, "video": w_video, "run": w_run, "masking_effects": w_masking_effects,
           "punctum_grounded_wrong": w_punctum_grounded_wrong,
           "shuffled_examples": w_shuffled_examples}


def render_file(week: reports.Week, fname: str, empty_hint: str):
    path = week.dir / fname
    bl = reports.blocks(path.read_text(encoding="utf-8")) if path.exists() else []
    if not bl:
        st.info(empty_hint)
        return
    for i, b in enumerate(bl):
        if b[0] == "md":
            st.markdown(b[1], unsafe_allow_html=True)
            continue
        _, name, pos, kw = b
        try:
            if name not in WIDGETS:
                raise ValueError(f"unknown widget (known: {', '.join(WIDGETS)})")
            WIDGETS[name](week, *pos, key=f"{fname.split('.')[0]}_{i}", **kw)
        except Exception as e:  # a typo in one block must not break the page
            st.error(f"`::: {name}` — {type(e).__name__}: {e}")


# ------------------------------------------------------------------ weekly pages
DIARY_H = 220  # px, the small scrollable diary box


def selected_week() -> reports.Week | None:
    ws = reports.weeks()
    name = st.query_params.get("week")
    return next((w for w in ws if w.name == name), ws[0] if ws else None)


def page_weeks():
    st.button("← Home", on_click=go, args=("home",))
    st.title("📅 Weekly")
    ws = reports.weeks()
    if not ws:
        st.info("No weeks yet: `python custom/tools/reports.py new <meeting date>`")
    for w in ws:
        n = len(reports.diary_entries((w.dir / "diary.md").read_text(encoding="utf-8"))) if (w.dir / "diary.md").exists() else 0
        with st.container(border=True):
            c1, c2 = st.columns([6, 1], vertical_alignment="center")
            c1.markdown(f"#### {w.label}")
            if w.title:
                c1.markdown(w.title)
            c1.caption(f"{w.start:%d %b} → {w.meeting:%d %b %Y} · {n} diary entries")
            c2.button("Open", key=f"open_{w.name}", on_click=go, args=("week",), kwargs={"week": w.name},
                      type="primary" if w is ws[0] else "secondary", width="stretch")


def page_week():
    w = selected_week()
    if w is None:
        go("weeks")
        st.rerun()
    st.button("← Weekly", on_click=go, args=("weeks",))
    c1, c2 = st.columns([8, 1], vertical_alignment="top")
    c1.title(f"📅 Meeting {w.label}")
    c1.caption(f"{w.start:%a %d %b} → {w.meeting:%a %d %b %Y}" + (f" · {w.title}" if w.title else ""))
    c2.button("📄 Report", on_click=go, args=("report",), kwargs={"week": w.name}, width="stretch",
              help="The longer report of this week (report.md) and the runs started in this period")

    entries = reports.diary_entries((w.dir / "diary.md").read_text(encoding="utf-8")) if (w.dir / "diary.md").exists() else []
    d1, d2 = st.columns([8, 1], vertical_alignment="bottom")
    d1.markdown(f"**📓 Diary** · {len(entries)} entries, newest first")
    expanded = d2.toggle("Expand", key=f"diary_expanded_{w.name}")
    with (st.container(border=True) if expanded else st.container(height=DIARY_H, border=True)):
        if not entries:
            st.caption("No entries yet.")
        for e in reversed(entries):
            st.markdown(f"**{e['heading']}**\n\n{e['body']}")

    st.subheader("✨ Highlights")
    where = w.dir.relative_to(REPO) if w.dir.is_relative_to(REPO) else w.dir
    render_file(w, "highlights.md", f"No highlights yet: add them to {where}/highlights.md "
                                    "(markdown + `::: html assets/x.html`, `::: video run=... qa_id=...`, ...).")


def page_report():
    w = selected_week()
    if w is None:
        go("weeks")
        st.rerun()
    st.button("← Back to the week", on_click=go, args=("week",), kwargs={"week": w.name})
    st.title(f"📄 Report · meeting {w.label}")
    render_file(w, "report.md", "report.md is empty.")
    runs = reports.runs_in_period(w)
    with st.expander(f"Runs started in this period ({w.start:%d %b} → {w.meeting:%d %b}): {len(runs)}"):
        if runs:
            scores_table([run_row(n) for _, n in runs], ["started", "description", "n"], key="tbl_period",
                         week=w.name)
        st.caption("Click a row to open the run.")


# ------------------------------------------------------------------ dispatch
page = st.query_params.get("page", "home")
PAGES = {"home": page_home, "weeks": page_weeks, "week": page_week, "report": page_report,
         "runs": page_runs, "masked": page_masked}
if page in PAGES:
    PAGES[page]()
    st.stop()

# run page ("all": any run; "run": opened from the masked-runs table, menu limited to those runs)
with st.sidebar:
    week = st.query_params.get("week")
    if page == "run":
        st.button("← Audio masked runs", on_click=go, args=("masked",), width="stretch")
        choices = [r["run"] for r in masked_runs()]
    else:
        if week:
            st.button("← Back to the week", on_click=go, args=("week",), kwargs={"week": week}, width="stretch")
        else:
            st.button("← Run qualitatives", on_click=go, args=("runs",), width="stretch")
        choices = run_names()
    if st.session_state.get("run") not in choices:
        st.session_state["run"] = choices[0]
    run = st.selectbox("Run", choices, key="run")
    if st.button("Reload run files"):
        st.cache_data.clear()
    meta, outputs, questions = load_run(run)
    mask = meta["settings"].get("audio_mask")
    source = (st.radio("Audio played", ["model input (masked)", "original track"], horizontal=True,
                       help="model input = the masked waveform rebuilt with custom/audio_mask.py")
              if mask else "original track")
    hash_note = st.empty()
    zoom = st.radio("Timeline", ["whole video", "around the intervals"], horizontal=True)
    st.divider()
    levels = st.multiselect("Level", [1, 2, 3])
    caps = st.multiselect("Capability", sorted({r["capability"] for r in ann.values()}))
    no_brackets = st.toggle("Accept intervals without [ ]", key="no_brackets",
                            help="Off: permissive parser. On: diag_no_brackets, which also reads intervals "
                                 "written as mm:ss,mm:ss. Changes the predicted intervals (timeline and filter "
                                 "below); the answer letter is the same with both.")
    parser = "diag_no_brackets" if no_brackets else "permissive"
    st.markdown("**Show only questions with**")
    f_correct = st.checkbox("correct answer", key="f_correct")
    f_wrong = st.checkbox("wrong answer", key="f_wrong",
                          help="Ticking both correct and wrong (or neither) shows every answer.")
    f_valid = st.checkbox("valid predicted interval", key="f_valid",
                          help=f"At least one predicted interval (visual or audio) readable by the {parser} parser.")

    def keep(q: int) -> bool:
        r = ann[q]
        if str(q) not in outputs or (levels and r["level"] not in levels) or (caps and r["capability"] not in caps):
            return False
        qq = questions.get(q) or {}
        if f_correct != f_wrong:  # exactly one ticked
            acc = qq.get("scores", {}).get(parser, {}).get("Acc.")
            if acc is None or (acc == 1) != f_correct:
                return False
        if f_valid:
            p = (qq.get("pred") or {}).get(parser) or {}
            if not (p.get("visual") or p.get("audio")):
                return False
        return True

    qa_ids = [q for q in sorted(ann) if keep(q)]
    st.caption(f"{len(qa_ids)} questions")
    if not qa_ids:
        st.stop()
    if st.session_state.get("qa") not in qa_ids:
        st.session_state["qa"] = qa_ids[0]

    def step(d: int):
        st.session_state["qa"] = qa_ids[(qa_ids.index(st.session_state["qa"]) + d) % len(qa_ids)]

    c1, c2 = st.columns(2)
    c1.button("◀ prev", on_click=step, args=(-1,), width="stretch")
    c2.button("next ▶", on_click=step, args=(1,), width="stretch")
    qa = st.selectbox("qa_id", qa_ids, key="qa",
                      format_func=lambda q: f"qa {q} · video {ann[q]['video_id']} · L{ann[q]['level']}")

note = example_view(run, qa, parser, source, zoom)
if note:
    hash_note.caption(note)
