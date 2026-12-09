"""Format errors of the model's output, on three levels, for several runs.

Usage: python format_errors.py            (writes ../assets/format_errors.{html,csv})

Every question gets
  first   the FIRST error that makes the authors' strict parser (scripts/eval_example.py
          parse_response) reject the output, checked top-down: output -> fields -> timestamps.
          Exclusive: the shares of a run sum to 100 %. "valid" = the strict parser accepts it.
  all     every error present (multi-label), plus "deviations": things the strict parser
          accepts but the prompt does not ask for.

Levels and categories (in the order they are checked):
  output      no_output       no text (prompt too long / inference error)
              cut             generation stopped by max_tokens (almost always a loop)
              free_text       no JSON object at all
              invalid_json    looks like JSON ("{" and "answer") but does not parse
              json_with_text  a valid JSON object, with other text around it
  fields      answer_bad      "answer" missing or not a single letter A-H
              list_missing    a requested evidence list missing or not a list
              item_bad        an evidence item that is not {"time": ...}
  timestamps  ts_other        not mm:ss (h:mm:ss, decimals, m:ss, unreadable)
              ts_point        a single time instead of an interval
              ts_order        end <= start (zero length or reversed)
              ts_brackets     "mm:ss,mm:ss" without the square brackets
  deviations  code_fence      output wrapped in ```json ... ```
              extra_keys      keys the prompt does not ask for
              empty_list      a requested evidence list that is empty
              letter_not_option   letter A-H but not among the question's options
              beyond_end      an interval ending after the end of the video (+1 s)

Requested keys follow the run's input_mode (av and v-avprompt: both lists, a: audio, v: visual,
t: none) or, for --drop-evidence runs, the fields the prompt asks (as in custom/score.py). Timestamp categories come from score.classify_timestamp. For
outputs with no parseable JSON (cut, invalid) the timestamps are read from every
"time": "..." in the raw text.
Check: the number of "valid" questions must equal the strict parser's count (printed).
"""
import collections
import csv
import json
import re
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve()
CUSTOM = HERE.parents[4]
ROOT = CUSTOM.parent
ASSETS = HERE.parents[1] / "assets"
sys.path.insert(0, str(CUSTOM))
import score  # noqa: E402
from runinfo import load_outputs, read_run_meta  # noqa: E402

OUT = CUSTOM / "output"
GROUPS = [
    ("Output format", "free output: max_tokens 2048 · constrained JSON: vLLM structured outputs, max_tokens 8192", [
        ("qwen3omni_av_greedy_full_lp", "free output"),
        ("qwen3omni_av_greedy-json_full_lp", "constrained JSON")]),
    ("Field order, free", "order in which the prompt asks for the three fields; free output", [
        ("qwen3omni_av_greedy_full_lp", "ans, v, a (paper)"),
        ("qwen3omni_av_greedy_full_order-ans-a-v_lp", "ans, a, v"),
        ("qwen3omni_av_greedy_full_order-v-a-ans_lp", "v, a, ans"),
        ("qwen3omni_av_greedy_full_order-a-v-ans_lp", "a, v, ans")]),
    ("Field order, JSON", "order in which the prompt asks for the three fields; constrained JSON", [
        ("qwen3omni_av_greedy-json_full_lp", "ans, v, a (paper)"),
        ("qwen3omni_av_greedy-json_full_order-ans-a-v_lp", "ans, a, v"),
        ("qwen3omni_av_greedy-json_full_order-v-a-ans_lp", "v, a, ans"),
        ("qwen3omni_av_greedy-json_full_order-a-v-ans_lp", "a, v, ans")]),
    ("Altered input", "same prompt (both lists), free output; audio / frames replaced (E3 and predicted-interval masking)", [
        ("qwen3omni_av_greedy_full_lp", "whole video"),
        ("qwen3omni_av-keepev_greedy_full_lp", "only GT a+v"),
        ("qwen3omni_av-keeprand_greedy_full_lp", "only random a+v"),
        ("qwen3omni_av-keepev-audio_greedy_full_lp", "only GT audio"),
        ("qwen3omni_av-keeprand-audio_greedy_full_lp", "only random audio"),
        ("qwen3omni_av-keepev-video_greedy_full_lp", "only GT video"),
        ("qwen3omni_av-keeprand-video_greedy_full_lp", "only random video"),
        ("qwen3omni_av-maskall_greedy_full_lp", "all masked"),
        ("qwen3omni_av-maskev-silence_greedy_full_lp", "GT audio silenced"),
        ("qwen3omni_av-maskrand-silence_greedy_full_lp", "random audio silenced"),
        ("qwen3omni_av-pmaskev-silence-black_greedy_full", "predicted a+v masked"),
        ("qwen3omni_av-pmaskrand-silence-black_greedy_full_k1", "shifted a+v masked")]),
    ("One input only", "each input has its own prompt (audio: only audio list, video: only visual list, text: only the letter); "
                       "deterministic E4 runs", [
        ("qwen3omni_av_greedy_full_lp", "audio + video · free"),
        ("qwen3omni_a_greedy_full_lp", "audio only · free"),
        ("qwen3omni_v_greedy_full_lp", "video only · free"),
        ("qwen3omni_t_greedy_full_lp", "text only · free"),
        ("qwen3omni_av_greedy-json_full_lp", "audio + video · JSON"),
        ("qwen3omni_a_greedy-json_full_lp", "audio only · JSON"),
        ("qwen3omni_v_greedy-json_full_lp", "video only · JSON"),
        ("qwen3omni_t_greedy-json_full_lp", "text only · JSON")]),
    ("Whole modality masked", "one input replaced whole (E4); the prompt does not ask for its list", [
        ("qwen3omni_av_greedy_full_lp", "nothing masked · free"),
        ("qwen3omni_av-amaskall-silence_greedy_full_lp", "audio silent · free"),
        ("qwen3omni_av-amaskall-noise_greedy_full_lp", "audio noise · free"),
        ("qwen3omni_av-vmaskall-black_greedy_full_lp", "video black · free"),
        ("qwen3omni_av-vmaskall-noise_greedy_full_lp", "video noise · free"),
        ("qwen3omni_av-amaskall-silence_greedy-json_full_lp", "audio silent · JSON"),
        ("qwen3omni_av-amaskall-noise_greedy-json_full_lp", "audio noise · JSON"),
        ("qwen3omni_av-vmaskall-black_greedy-json_full_lp", "video black · JSON"),
        ("qwen3omni_av-vmaskall-noise_greedy-json_full_lp", "video noise · JSON")]),
    ("One list asked", "audio and video intact; the prompt asks for one evidence list, answer first or last (E4)", [
        ("qwen3omni_av_greedy_full_lp", "both lists · ans, v, a · free"),
        ("qwen3omni_av-askv-ansfirst_greedy_full_lp", "video list · ans, v · free"),
        ("qwen3omni_av-askv-anslast_greedy_full_lp", "video list · v, ans · free"),
        ("qwen3omni_av-aska-ansfirst_greedy_full_lp", "audio list · ans, a · free"),
        ("qwen3omni_av-aska-anslast_greedy_full_lp", "audio list · a, ans · free"),
        ("qwen3omni_av-askv-ansfirst_greedy-json_full_lp", "video list · ans, v · JSON"),
        ("qwen3omni_av-askv-anslast_greedy-json_full_lp", "video list · v, ans · JSON"),
        ("qwen3omni_av-aska-ansfirst_greedy-json_full_lp", "audio list · ans, a · JSON"),
        ("qwen3omni_av-aska-anslast_greedy-json_full_lp", "audio list · a, ans · JSON")]),
    ("Qwen3-VL-8B", "a model without audio input (E5): video only, video with the video + audio prompt, text only", [
        ("qwen3omni_v_greedy_full_lp", "Qwen3-Omni, video only · free"),
        ("qwen3vl8b_v_greedy_full_lp", "video only · free"),
        ("qwen3vl8b_v-avprompt_greedy_full_lp", "video, av prompt · free"),
        ("qwen3vl8b_t_greedy_full_lp", "text only · free"),
        ("qwen3vl8b_v_greedy-json_full_lp", "video only · JSON"),
        ("qwen3vl8b_v-avprompt_greedy-json_full_lp", "video, av prompt · JSON"),
        ("qwen3vl8b_t_greedy-json_full_lp", "text only · JSON")]),
]

LEVELS = [
    ("Output", [("no_output", "no output (input too long)", "#7f1d1d"), ("cut", "cut by max_tokens", "#c0392b"),
                ("free_text", "no JSON (free text)", "#ef6f6c"), ("invalid_json", "broken JSON", "#f4a3a0"),
                ("json_with_text", "JSON + text around", "#fbd0cd")]),
    ("Fields", [("answer_bad", "answer not a letter", "#5b21b6"), ("list_missing", "list missing", "#8b5cf6"),
                ("item_bad", "item not {\"time\"}", "#c4b5fd")]),
    ("Timestamps", [("ts_other", "not mm:ss", "#92400e"), ("ts_point", "single time", "#d97706"),
                    ("ts_order", "end ≤ start", "#f59e0b"), ("ts_brackets", "no [ ]", "#fcd34d")]),
]
DEVIATIONS = [("code_fence", "```json fence"), ("extra_keys", "extra keys"), ("empty_list", "empty evidence list"),
              ("letter_not_option", "letter not among options"), ("beyond_end", "interval past video end")]
ERRORS = [c for _, cats in LEVELS for c, _, _ in cats]
LABEL = {c: l for _, cats in LEVELS for c, l, _ in cats} | dict(DEVIATIONS) | {"valid": "valid (strict)"}
COLOR = {c: col for _, cats in LEVELS for c, _, col in cats} | {"valid": "#2a9d8f"}
REQUESTED = {"av": ("visual_evidence", "audio_evidence"), "a": ("audio_evidence",),
             "v": ("visual_evidence",), "t": (), "v-avprompt": ("visual_evidence", "audio_evidence")}
TS_MAP = {"missing_brackets": "ts_brackets", "single_point": "ts_point", "zero_length": "ts_order",
          "end_before_start": "ts_order", "readable_non_strict": "ts_other", "other_unparseable": "ts_other",
          "beyond_video_end": "beyond_end"}
TIME_RE = re.compile(r'"time"\s*:\s*"([^"]*)"')


def whole_json(raw: str):
    """The object the strict parser would read, or None."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except Exception:  # noqa: BLE001
        return None
    return obj if isinstance(obj, dict) else None


def classify(rec: dict, requested: tuple, n_options: int) -> tuple[str, set, set]:
    raw = rec.get("raw_response") or ""
    if rec.get("status") != "ok" or not raw.strip():
        return "no_output", {"no_output"}, set()
    err, dev = set(), set()
    if rec.get("stop_cause") == "max_tokens_reached":
        err.add("cut")
    if "```" in raw:
        dev.add("code_fence")
    obj = whole_json(raw)
    if obj is None:
        obj = score._json_object(raw)
        if obj is not None:
            err.add("json_with_text")
        elif "cut" not in err:
            err.add("invalid_json" if "{" in raw and '"answer"' in raw else "free_text")
    times = []
    if obj is not None:
        ans = obj.get("answer")
        if not isinstance(ans, str) or not re.fullmatch(r"[A-H]", ans.strip().upper()):
            err.add("answer_bad")
        elif ord(ans.strip().upper()) - ord("A") >= n_options:
            dev.add("letter_not_option")
        if set(obj) - {"answer", *requested}:
            dev.add("extra_keys")
        for key in requested:
            items = obj.get(key)
            if not isinstance(items, list):
                err.add("list_missing")
                continue
            if not items:
                dev.add("empty_list")
            for it in items:
                if isinstance(it, dict) and "time" in it:
                    times.append(str(it["time"]))
                else:
                    err.add("item_bad")
    else:
        times = TIME_RE.findall(raw)
    for t in times:
        for c in score.classify_timestamp(t, rec.get("video_seconds")):
            if c in TS_MAP:
                (dev if TS_MAP[c] == "beyond_end" else err).add(TS_MAP[c])
    first = next((c for c in ERRORS if c in err), "valid")
    return first, err, dev


def analyse(run: str, ann: dict) -> dict:
    meta = read_run_meta(OUT / run)
    mode = str(meta["settings"].get("input_mode", "av")).strip('"')
    drop = meta["settings"].get("drop_evidence")
    requested = (tuple(f for f in drop["fields_asked"] if f != "answer") if isinstance(drop, dict)
                 else REQUESTED[mode])
    outs = load_outputs(OUT / run)
    first, every = collections.Counter(), collections.Counter()
    for qa, a in ann.items():
        rec = outs.get(str(qa)) or {"status": "missing"}
        f, e, d = classify(rec, requested, score.n_options(a))
        first[f] += 1
        every.update(e | d)
    # check against the strict parser
    res = json.load(open(OUT / run / "evaluation" / "results.json"))
    return {"run": run, "mode": mode, "n": len(ann), "first": first, "every": every, "res": res}


def strict_ok(res: dict) -> int:
    """Questions the scorer's strict mode parsed (pred.strict not null)."""
    return sum(1 for q in res["questions"] if (q.get("pred") or {}).get("strict") is not None)


CSS = """<!doctype html><html><head><meta charset='utf-8'><style>
:root{--bg:#ffffff;--fg:#191919;--muted:#666666;--line:#e5e7eb;--track:#f1f3f5}
@media (prefers-color-scheme: dark){:root{--bg:#0e1117;--fg:#efefef;--muted:#9c9c9c;--line:#30363d;--track:#1b2028}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;font-size:14px}
.toggle{display:inline-flex;flex-wrap:wrap;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-bottom:8px}
.toggle button{font:inherit;font-size:13px;padding:5px 12px;border:0;background:var(--bg);color:var(--muted);cursor:pointer}
.toggle button.on{background:var(--fg);color:var(--bg)}
.view{display:none}.view.on{display:block}
.cap{font-size:12px;color:var(--muted);margin:0 0 10px}
h4{font-size:13px;font-weight:600;margin:14px 0 6px}
.row{display:flex;align-items:center;gap:10px;margin:3px 0}
.rl{width:170px;text-align:right;color:var(--muted);font-size:13px;flex:none}
.stack{display:flex;flex:1;max-width:720px;height:20px;border-radius:3px;overflow:hidden;background:var(--track)}
.stack div{height:100%}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:12px;color:var(--muted);margin:8px 0 4px 180px;max-width:720px}
.legend b{font-weight:600;color:var(--fg);margin-right:2px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:baseline}
table{border-collapse:collapse;margin-top:4px}
th,td{padding:3px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;font-size:12px;color:var(--muted);text-align:left;vertical-align:bottom}
td.l{color:var(--muted);font-size:13px}
tr.lv td{font-weight:600;color:var(--fg);border-bottom:0;padding-top:10px;font-size:12px}
.cell{display:flex;align-items:center;gap:5px}
.track{width:70px;height:11px;background:var(--track);border-radius:0 3px 3px 0}
.bar{height:11px;border-radius:0 3px 3px 0}
.v{font-variant-numeric:tabular-nums;min-width:30px;text-align:right;font-size:13px}
</style></head><body>"""


def cell(v: float, top: float, col: str, tip: str) -> str:
    return (f"<td title='{escape(tip)}'><div class='cell'><div class='track'><div class='bar' "
            f"style='width:{100 * v / top:.1f}%;background:{col}'></div></div><span class='v'>{v:.1f}</span></div></td>")


def view(gi: int, cap: str, rows: list[tuple[str, dict]]) -> str:
    h = [f"<div class='view{' on' if gi == 0 else ''}' data-v='{gi}'><p class='cap'>{escape(cap)}</p>",
         "<h4>First error that blocks the strict parser (% of questions, sums to 100)</h4>"]
    for label, r in rows:
        segs = "".join(f"<div style='width:{100 * r['first'][c] / r['n']:.2f}%;background:{COLOR[c]}' "
                       f"title='{escape(label)} · {LABEL[c]}: {100 * r['first'][c] / r['n']:.1f}% ({r['first'][c]} of {r['n']})'></div>"
                       for c in ["valid"] + ERRORS if r["first"][c])
        h.append(f"<div class='row'><span class='rl'>{escape(label)}</span><div class='stack'>{segs}</div></div>")
    h.append("<div class='legend'><span><span class='sw' style='background:" + COLOR["valid"] + "'></span>valid</span>")
    for lv, cats in LEVELS:
        h.append(f"<span><b>{lv}:</b></span>" + "".join(
            f"<span><span class='sw' style='background:{col}'></span>{escape(l)}</span>" for _, l, col in cats))
    h.append("</div><h4>Every error present (% of questions; a question can have several)</h4><table><tr><th></th>")
    h += [f"<th>{escape(label)}</th>" for label, _ in rows] + ["</tr>"]
    top = max([100 * r["every"][c] / r["n"] for _, r in rows for c in ERRORS + [d for d, _ in DEVIATIONS]] + [1])
    for lv, cats in LEVELS + [("Not errors for the strict parser", [(d, l, "#94a3b8") for d, l in DEVIATIONS])]:
        h.append(f"<tr class='lv'><td colspan='{len(rows) + 1}'>{lv}</td></tr>")
        for c, l, col in cats:
            h.append(f"<tr><td class='l'>{escape(l)}</td>" + "".join(
                cell(100 * r["every"][c] / r["n"], top, col, f"{label} · {l}: {r['every'][c]} of {r['n']}")
                for label, r in rows) + "</tr>")
    h.append("</table></div>")
    return "".join(h)


def main():
    ann = {r["qa_id"]: r for r in json.load(open(ROOT / "data/test_file.json"))}
    cache = {}
    for _, _, runs in GROUPS:
        for run, _ in runs:
            if run not in cache:
                cache[run] = analyse(run, ann)
    for run, r in cache.items():
        so = strict_ok(r["res"])
        flag = "" if so is None or so == r["first"]["valid"] else "   <-- MISMATCH"
        print(f"{run:55s} mode={r['mode']:2s} valid={r['first']['valid']:4d} strict_parser={so}{flag}")
    ASSETS.mkdir(exist_ok=True)
    h = [CSS, "<div class='toggle'>"]
    h += [f"<button data-v='{i}'{' class=on' if i == 0 else ''}>{escape(g)}</button>" for i, (g, _, _) in enumerate(GROUPS)]
    h.append("</div>")
    h += [view(i, cap, [(label, cache[run]) for run, label in runs]) for i, (_, cap, runs) in enumerate(GROUPS)]
    h.append("""<script>document.querySelectorAll('.toggle button').forEach(b=>b.addEventListener('click',()=>{
document.querySelectorAll('.toggle button,.view').forEach(el=>el.classList.toggle('on',el.dataset.v===b.dataset.v));}));
</script></body></html>""")
    (ASSETS / "format_errors.html").write_text("".join(h))
    with open(ASSETS / "format_errors.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        cats = ["valid"] + ERRORS
        w.writerow(["run", "input_mode", "n"] + [f"first:{c}" for c in cats] + [f"every:{c}" for c in ERRORS + [d for d, _ in DEVIATIONS]])
        for run, r in cache.items():
            w.writerow([run, r["mode"], r["n"]] + [r["first"][c] for c in cats] + [r["every"][c] for c in ERRORS + [d for d, _ in DEVIATIONS]])


if __name__ == "__main__":
    main()
