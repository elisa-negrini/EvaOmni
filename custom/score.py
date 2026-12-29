#!/usr/bin/env python3
"""Score EvaOmni run outputs with the authors' own metric code.

Input: the records written by our adapter (output.jsonl: one or more records
per qa_id, the LAST one wins; the fields of "input"/"output" are read as if they
were top-level). Required fields per record:
    qa_id         int/str, matching data/test_file.json
    status        "ok" if inference returned text, anything else = failure
    raw_response  the model's raw text output

Two scoring modes, both delegating the metric maths to
scripts/eval_example.py::compute_grounded_scores (imported, not copied):

  strict      raw text is parsed with eval_example.parse_response: the whole
              prediction must be a valid JSON object with a letter A-H and two
              evidence lists whose timestamps are all "[mm:ss,mm:ss]" with
              end > start. Anything malformed -> the question scores zero.

  permissive  raw text is parsed with eval_gemini.parse_model_output (JSON,
              JSON embedded in prose, or a bare letter as last resort); each
              evidence interval is kept only if parse_evidence_interval can
              read it, unreadable intervals are dropped individually.

Modality ablation runs (input_mode v / a / t in the run's [settings]): the evidence
lists that the input's prompt does not ask for are scored as empty, in every mode
(strict: the JSON is re-validated with those lists set to []). So C.G. <= Acc/2 and
B.G. = 0 by construction; evaluation.txt adds the grounding of the given modality alone.

Questions missing from the results file, or with a failed status, score zero
and stay in the denominator (as in the paper, App. D.3).

Also reported: an "always A" baseline and the chance baseline computed per
question as 1/n_options. (Wilson intervals and the authors' Mean / Thr@0.3/0.5/0.7
were reported until 2026-12-01 and are no longer.)

Per scoring mode and level, besides Acc. / C.G. / B.G. (custom/NOTE.md, "Measures"):
  IoU_a, IoU_v       mean temporal IoU of the audio / visual prediction with the GT,
                     NOT multiplied by correctness (paper Table 5, columns A and V)
  R@0.3_a, R@0.3_v   % of questions whose audio / visual IoU >= 0.3 (Hit; Yan et al.)
  C,G / C,notG / notC,G / notC,notG   answer correct (C) x both IoUs >= 0.5 (G), % of
                     all questions (paper Table 5)

Descriptive measures (custom/intervals.py; video+audio runs only), on the predictions
read by the most tolerant parser (diag_no_brackets): number of intervals per modality,
loops, identical audio/visual lists, IoU / overlap / gap / length ratio between the
audio and visual prediction and between the audio and visual GT, "twins"
(IoU(pred_a, pred_v) >= 0.8) and their excess over the GT, the cross IoUs prediction x
GT of both modalities and the anchoring of twins. Per question in "intervals",
aggregated in "intervals_summary".

Answer probabilities (runs made with --answer-logprobs / --forced-answer-from;
custom/answer_probs.py): per question in "probs" (letters renormalised over the
question's options, p of the answer, p of the correct letter, margin, forced readout),
aggregated in "probs_summary" (tau = mean |logit p(answer)|, accuracy per confidence
threshold, agreement of the forced readout with the reference).

With --run-dir it reads the run's output.jsonl and writes the folder
<run>/evaluation/:
  results.json     summary per mode and level, per-capability metrics, baselines,
                   diagnostics, intervals_summary, probs_summary, input statistics,
                   and one entry per question (ground truth, prediction and scores in
                   every mode, intervals, probs)
  evaluation.txt   readable summary: every mode vs the paper's Table 2, grounding
                   detail, baselines, answer probabilities, intervals, diagnostics
It also appends a line to info.txt and rebuilds custom/output/RUNS.md.

Usage:
    python custom/score.py --run-dir custom/output/<run_name>
    python custom/score.py --results <file.jsonl> \
        [--annotation data/test_file.json] [--out <results.json>]
"""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runinfo import flatten, load_outputs, pretty_json, read_records, read_run_meta  # noqa: E402
import punctum_prompt  # noqa: E402
import answer_probs  # noqa: E402
import intervals as iv  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Original, unmodified author code.
eval_example = _load_module("evaomni_eval_example", REPO / "scripts" / "eval_example.py")
eval_gemini = _load_module("evaomni_eval_gemini", REPO / "scripts" / "eval_gemini.py")
compute_grounded_scores = eval_example.compute_grounded_scores
parse_evidence_interval = eval_example.parse_evidence_interval

MAIN_METRICS = ("Acc.", "C.G.", "B.G.")
# Grounding detail added to every summary block (see the module docstring).
GROUNDING_DETAIL = ("IoU_a", "IoU_v", "R@0.3_a", "R@0.3_v", "C,G", "C,notG", "notC,G", "notC,notG")
QUADRANT_IOU = 0.5  # paper Table 5: G = both modality IoUs >= 0.5
_OPTION_RE = re.compile(r"(?m)^\s*([A-Z])\.\s")


# ---------------------------------------------------------------- loading
def load_annotations(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_latest(results_path: Path) -> dict[str, dict]:
    """Last record per qa_id (records may be nested as in output.jsonl or flat)."""
    return {str(r["qa_id"]): flatten(r) for r in read_records(results_path) if r.get("qa_id") is not None}


# ---------------------------------------------------------------- parsing
def parse_strict(raw: str, qa_id) -> tuple[dict | None, str]:
    """eval_example.parse_response: all-or-nothing."""
    try:
        return eval_example.parse_response(raw, qa_id), ""
    except Exception as exc:  # noqa: BLE001 - any failure means "malformed"
        return None, f"{type(exc).__name__}: {exc}"


FREE_TEXT_ERR = "non-JSON output, only letter extracted"  # message emitted by eval_gemini


def _json_object(raw: str):
    """Locate the JSON object exactly as eval_gemini.parse_model_output does."""
    s = eval_gemini._strip_markdown_fence(raw or "")
    for candidate in (s, (eval_gemini._JSON_OBJ_RE.search(s) or [None])[0]):
        if candidate is None:
            continue
        try:
            obj = json.loads(candidate)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict):
            return obj
    return None


def answer_source(raw: str) -> str:
    """How the permissive parser obtains the letter (diagnostic only).

    json_letter        JSON object whose "answer" is a single letter A-H (any case)
    json_nonstandard   JSON object whose "answer" is something else; the letter is
                       the first isolated A-H in that field (may be the article "a")
    truncated_json     no complete JSON object (typically cut by max_tokens), but
                       an '"answer": "X"' field is readable and equals the letter
                       the fallback picked; kept in permissive_no_free_text
    free_text          no JSON object; the letter is the first isolated A-H
                       anywhere in the raw text (very likely the article "a")
    none               nothing recoverable
    """
    obj = _json_object(raw)
    if obj is not None:
        ans = str(obj.get("answer", "")).strip()
        if re.fullmatch(r"[A-Ha-h]", ans):
            return "json_letter"
        return "json_nonstandard" if eval_gemini._LETTER_RE.search(ans) or ans else "none"
    parsed, err = eval_gemini.parse_model_output(raw or "")
    if err != FREE_TEXT_ERR:
        return "none"
    # JSON cut off (e.g. max_tokens reached) whose "answer" field is readable and
    # is exactly the letter the fallback picked: not a spurious article "a".
    m = re.search(r'"answer"\s*:\s*"\s*([A-Ha-h])\s*"', raw or "")
    if m and m.group(1).upper() == parsed.get("answer"):
        return "truncated_json"
    return "free_text"


def parse_permissive(raw: str, qa_id) -> tuple[dict | None, str]:
    """eval_gemini.parse_model_output + per-interval salvage."""
    parsed, err = eval_gemini.parse_model_output(raw or "")
    answer = parsed.get("answer", "") if parsed else ""
    if not answer:
        return None, err or "no answer letter found"
    prediction = {"qa_id": qa_id, "answer": answer}
    dropped = 0
    for key in ("visual_evidence", "audio_evidence"):
        intervals = []
        for item in parsed.get(key, []):
            try:
                intervals.append(list(parse_evidence_interval(item.get("time", ""))))
            except Exception:  # noqa: BLE001
                dropped += 1
        prediction[key] = intervals
    note = err or ""
    if dropped:
        note = (note + "; " if note else "") + f"dropped {dropped} unreadable interval(s)"
    return prediction, note


def parse_permissive_no_free_text(raw: str, qa_id) -> tuple[dict | None, str]:
    """Permissive, but a letter recovered from non-JSON free text scores zero."""
    if answer_source(raw) == "free_text":
        return None, "free-text recovery excluded"
    return parse_permissive(raw, qa_id)


_TIME = r"\d+(?::\d{2}){1,2}(?:\.\d+)?"
_BARE_INTERVAL_RE = re.compile(rf"\s*({_TIME})\s*,\s*({_TIME})\s*")
_STRICT_INTERVAL_RE = re.compile(r"\[(\d{2,}):([0-5]\d),(\d{2,}):([0-5]\d)\]")
_SINGLE_POINT_RE = re.compile(rf"\s*\[?\s*{_TIME}\s*\]?\s*")


def add_missing_brackets(t: str) -> str:
    """'mm:ss,mm:ss' -> '[mm:ss,mm:ss]'. Anything else is returned unchanged, so
    single points and zero-length intervals stay invalid."""
    m = _BARE_INTERVAL_RE.fullmatch(t or "")
    return f"[{m.group(1)},{m.group(2)}]" if m else t


def parse_diag_no_brackets(raw: str, qa_id) -> tuple[dict | None, str]:
    """DIAGNOSTIC ONLY: permissive parsing, plus intervals written without the
    square brackets are accepted. Not a main score."""
    parsed, err = eval_gemini.parse_model_output(raw or "")
    answer = parsed.get("answer", "") if parsed else ""
    if not answer:
        return None, err or "no answer letter found"
    prediction, dropped = {"qa_id": qa_id, "answer": answer}, 0
    for key in ("visual_evidence", "audio_evidence"):
        intervals = []
        for item in parsed.get(key, []):
            try:
                intervals.append(list(parse_evidence_interval(add_missing_brackets(item.get("time", "")))))
            except Exception:  # noqa: BLE001
                dropped += 1
        prediction[key] = intervals
    return prediction, (f"dropped {dropped} unreadable interval(s)" if dropped else "")


PARSERS = {"strict": parse_strict, "permissive": parse_permissive,
           "permissive_no_free_text": parse_permissive_no_free_text,
           "diag_no_brackets": parse_diag_no_brackets}
MODES = tuple(PARSERS)
MAIN_MODES = ("strict", "permissive", "permissive_no_free_text")
DIAGNOSTIC_MODES = ("diag_no_brackets",)


# ---------------------------------------------------------------- format errors
def classify_timestamp(t: str, video_seconds: float | None) -> list[str]:
    """Format categories of one evidence timestamp (a list: e.g. a strict interval
    can also lie beyond the end of the video)."""
    t = "" if t is None else str(t)
    if _STRICT_INTERVAL_RE.fullmatch(t):
        cats, candidate = ["strict_ok"], t
    elif _BARE_INTERVAL_RE.fullmatch(t):
        cats, candidate = ["missing_brackets"], add_missing_brackets(t)
    elif _SINGLE_POINT_RE.fullmatch(t):
        return ["single_point"]
    else:
        try:  # readable by the authors' parser although not strict (e.g. decimals, h:mm:ss)
            parse_evidence_interval(t)
            cats, candidate = ["readable_non_strict"], t
        except Exception:  # noqa: BLE001
            return ["other_unparseable"]
    m = re.fullmatch(r"\[\s*([^,]+),\s*([^,]+)\s*\]", candidate)
    try:
        start, end = parse_evidence_interval(candidate)
    except Exception:  # noqa: BLE001
        if m:
            try:
                a, b = (parse_evidence_interval(f"[{m.group(1)},99999]")[0],
                        parse_evidence_interval(f"[{m.group(2)},99999]")[0])
                return cats + ["zero_length" if a == b else "end_before_start"]
            except Exception:  # noqa: BLE001
                pass
        return cats + ["other_unparseable"]
    if video_seconds is not None and end > video_seconds + 1.0:
        cats.append("beyond_video_end")
    return cats


def format_report(records: list[dict], results: dict[str, dict],
                  video_seconds: dict[str, float] | None = None) -> dict:
    """Counts of format problems: per question and per timestamp, with example qa_ids."""
    q_counts: dict[str, int] = {}
    t_counts: dict[str, int] = {}
    examples: dict[str, list] = {}

    def add(d, key, qa):
        d[key] = d.get(key, 0) + 1
        ex = examples.setdefault(key, [])
        if len(ex) < 10 and qa not in ex:
            ex.append(qa)

    for rec in records:
        qa = rec["qa_id"]
        res = results.get(str(qa))
        if not res or res.get("status") != "ok":
            add(q_counts, "no_output_or_infer_error", qa)
            continue
        raw = res.get("raw_response", "")
        qcats = set()
        cause = res.get("stop_cause") or ("length" if res.get("finish_reason") == "length" else "natural_stop")
        if cause != "natural_stop":
            qcats.add("generation_cut_" + cause)
        src = answer_source(raw)
        if src == "truncated_json":
            qcats.add("json_truncated")
        elif src == "free_text":
            qcats.add("no_json_free_text")
        elif src == "json_nonstandard":
            qcats.add("answer_not_single_letter")
        elif src == "none":
            qcats.add("no_answer")
        obj = _json_object(raw)
        if obj is not None:
            for key in ("visual_evidence", "audio_evidence"):
                items = obj.get(key)
                if not isinstance(items, list):
                    qcats.add(f"missing_{key}_list")
                    continue
                if not items:
                    qcats.add(f"empty_{key}_list")
                for it in items:
                    t = it.get("time") if isinstance(it, dict) else it
                    for c in classify_timestamp(t, (video_seconds or {}).get(rec["video_id"])):
                        add(t_counts, c, qa)
                        if c != "strict_ok":
                            qcats.add("has_" + c)
        if not qcats:
            qcats.add("fully_well_formed")
        for c in sorted(qcats):
            add(q_counts, c, qa)
    return {"n_questions": len(records),
            "questions_with": dict(sorted(q_counts.items(), key=lambda kv: -kv[1])),
            "timestamps": dict(sorted(t_counts.items(), key=lambda kv: -kv[1])),
            "example_qa_ids": examples}


# Modality ablation runs (run_qwen_omni.py --input-mode v/a/t): the repository's
# prompt for that input asks only for some evidence lists. The lists it does NOT
# ask for are scored as empty, whatever the model wrote there (coverage and IoU 0
# for that modality, so C.G. <= Acc/2 and B.G. = 0, consistent with the paper's
# Table 4 where audio-only / video-only rows have B.G. 0.0).
UNASKED_BY_INPUT = {"v": ("audio_evidence",), "a": ("visual_evidence",),
                    "t": ("visual_evidence", "audio_evidence")}
GIVEN_MODALITY = {"v": "visual", "a": "audio"}
# av runs with --drop-evidence (custom/run_qwen_omni.py): the prompt does not ask for
# that list either; scored as empty, grounding reported for the other modality.
DROPPED_FIELD = {"audio_evidence": ("audio_evidence",), "visual_evidence": ("visual_evidence",)}
KEPT_MODALITY = {"audio_evidence": "visual", "visual_evidence": "audio"}


def fill_unasked(raw: str, unasked) -> str:
    """Strict parsing of a unimodal answer: the JSON (same fence handling as
    eval_example.parse_response) with the unasked lists set to [], re-serialised.
    Anything that is not a JSON object is returned unchanged (it stays unparsable)."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except Exception:  # noqa: BLE001
        return raw
    if not isinstance(obj, dict):
        return raw
    return json.dumps({**obj, **{k: [] for k in unasked}})


def build_latest_for_scorer(records: list[dict], results: dict[str, dict], mode: str, unasked=()):
    """Convert our results into the {qa_id: {'status','prediction'}} shape
    expected by compute_grounded_scores. Also return parse diagnostics.
    unasked: evidence lists scored as empty (modality ablation runs)."""
    parser = PARSERS[mode]
    latest, diag = {}, {"ok": 0, "infer_error_or_missing": 0, "parse_fail": 0, "notes": {}}
    for rec in records:
        key = str(rec["qa_id"])
        res = results.get(key)
        if not res or res.get("status") != "ok":
            diag["infer_error_or_missing"] += 1
            continue
        raw = res.get("raw_response", "")
        if unasked and mode == "strict":
            raw = fill_unasked(raw, unasked)
        pred, note = parser(raw, rec["qa_id"])
        if pred is not None and unasked:
            pred.update({k: [] for k in unasked})
        if note:
            diag["notes"][key] = note
        if pred is None:
            diag["parse_fail"] += 1
            continue
        diag["ok"] += 1
        latest[key] = {"status": "ok", "prediction": pred}
    return latest, diag


# ---------------------------------------------------------------- stats
def n_options(rec: dict) -> int:
    return len(_OPTION_RE.findall(rec["options"])) or 8


def metrics_block(rows: list[dict], n_key: str = "n") -> dict:
    """Acc. / C.G. / B.G. (means of the authors' per-question scores) and the grounding
    detail, in %, over rows of compute_grounded_scores()["per_question"]. Failed or
    missing answers are in the rows with IoU 0 (the authors' convention)."""
    n = len(rows)
    out = {n_key: n}
    pct = lambda xs: 100 * math.fsum(xs) / n if n else 0.0  # noqa: E731
    for m in MAIN_METRICS:
        out[m] = pct(r["scores"][m] for r in rows)
    out["IoU_a"] = pct(r["audio_iou"] for r in rows)
    out["IoU_v"] = pct(r["visual_iou"] for r in rows)
    out["R@0.3_a"] = pct(r["audio_iou"] >= iv.HIT_IOU for r in rows)
    out["R@0.3_v"] = pct(r["visual_iou"] >= iv.HIT_IOU for r in rows)
    g = [min(r["audio_iou"], r["visual_iou"]) >= QUADRANT_IOU for r in rows]
    c = [bool(r["scores"]["Acc."]) for r in rows]
    out["C,G"] = pct(ci and gi for ci, gi in zip(c, g))
    out["C,notG"] = pct(ci and not gi for ci, gi in zip(c, g))
    out["notC,G"] = pct(not ci and gi for ci, gi in zip(c, g))
    out["notC,notG"] = pct(not ci and not gi for ci, gi in zip(c, g))
    return out


def summarise(grounded: dict) -> dict:
    """Overall + per-level metrics."""
    rows = grounded["per_question"]
    levels = sorted({str(r["level"]) for r in rows})
    result = {f"Level {lv}": metrics_block([r for r in rows if str(r["level"]) == lv]) for lv in levels}
    result["Overall"] = metrics_block(rows)
    return result


def by_capability(grounded: dict) -> dict:
    """Per-capability metrics ('count' as in the authors' breakdown)."""
    groups: dict[str, list] = {}
    for r in grounded["per_question"]:
        groups.setdefault(str(r["capability"]), []).append(r)
    return {cap: metrics_block(rows, "count") for cap, rows in groups.items()}


def _level_groups(records):
    groups = {"Overall": records}
    for lv in sorted({str(r["level"]) for r in records}):
        groups[f"Level {lv}"] = [r for r in records if str(r["level"]) == lv]
    return groups


def letter_distribution(records, letter_of) -> dict:
    """{group: {letter: count}}; letter_of(rec) -> letter or 'none'."""
    out = {}
    for name, subset in _level_groups(records).items():
        counts: dict[str, int] = {}
        for r in subset:
            k = letter_of(r) or "none"
            counts[k] = counts.get(k, 0) + 1
        out[name] = dict(sorted(counts.items()))
    return out


def answer_source_report(records, results) -> dict:
    """Where permissive answers come from; free-text letters and their accuracy."""
    by_source: dict[str, list] = {}
    for r in records:
        res = results.get(str(r["qa_id"]))
        if not res or res.get("status") != "ok":
            src, letter = "no_output", ""
        else:
            raw = res.get("raw_response", "")
            src = answer_source(raw)
            parsed, _ = eval_gemini.parse_model_output(raw or "")
            letter = (parsed or {}).get("answer", "")
        by_source.setdefault(src, []).append((r, letter))
    report = {}
    for src, items in sorted(by_source.items()):
        letters: dict[str, int] = {}
        for _, l in items:
            letters[l or "none"] = letters.get(l or "none", 0) + 1
        correct = sum(1 for r, l in items if l and l == r["answer"])
        report[src] = {"n": len(items), "correct": correct,
                       "acc_within_group": 100 * correct / len(items) if items else 0.0,
                       "letters": dict(sorted(letters.items())),
                       "qa_ids": [r["qa_id"] for r, _ in items] if src in ("free_text", "json_nonstandard") else None}
    return report


def score_mode(records, results, mode, unasked=()):
    latest, diag = build_latest_for_scorer(records, results, mode, unasked)
    grounded = compute_grounded_scores(records, latest)
    return {"summary": summarise(grounded),
            "modal": {str(r["qa_id"]): {k: r[k] for k in ("audio_coverage", "visual_coverage",
                                                         "audio_iou", "visual_iou")}
                      for r in grounded["per_question"]},
            "parsing": {"parsed": diag["ok"], "unparsable": diag["parse_fail"],
                        "failed_or_missing": diag["infer_error_or_missing"]},
            "by_capability": by_capability(grounded),
            "scores": {str(r["qa_id"]): r["scores"] for r in grounded["per_question"]},
            "preds": {k: v["prediction"] for k, v in latest.items()}}


def baselines(records):
    always_a = {str(r["qa_id"]): {"status": "ok", "prediction": {
        "qa_id": r["qa_id"], "answer": "A", "audio_evidence": [], "visual_evidence": []}}
        for r in records}
    a_summary = summarise(compute_grounded_scores(records, always_a))

    def chance(subset):
        return {"n": len(subset),
                "Acc.": 100 * math.fsum(1 / n_options(r) for r in subset) / len(subset)}

    levels = sorted({str(r["level"]) for r in records})
    ch = {f"Level {lv}": chance([r for r in records if str(r["level"]) == lv]) for lv in levels}
    ch["Overall"] = chance(records)
    return {"always_A": a_summary, "chance": ch}


# ---------------------------------------------------------------- results
def stop_cause_counts(records: list[dict], results: dict[str, dict]) -> dict:
    out: dict[str, int] = {}
    for r in records:
        res = results.get(str(r["qa_id"]))
        key = "no_output" if not res or res.get("status") != "ok" else res.get(
            "stop_cause", "length" if res.get("finish_reason") == "length" else "natural_stop")
        out[key] = out.get(key, 0) + 1
    return out


def _rounded(obj, nd: int = 3):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_rounded(v, nd) for v in obj]
    return obj


def _intervals(items) -> list:
    out = []
    for it in items or []:
        try:
            out.append(list(parse_evidence_interval(it["time"] if isinstance(it, dict) else it)))
        except Exception:  # noqa: BLE001
            pass
    return out


def given_modality_report(records, modes, modality: str) -> dict:
    """Unimodal runs: grounding of the ONE modality the model was given, per level.
    cov_grounded = mean(correct x coverage), iou_grounded = mean(correct x IoU)
    (C.G. and B.G. computed on that modality alone); also the mean coverage and IoU
    over the correct answers only."""
    out = {}
    for m in MODES:
        sc, md = modes[m]["scores"], modes[m]["modal"]
        per = {}
        for lv, rs in _level_groups(records).items():
            keys = [str(r["qa_id"]) for r in rs]
            ok = [k for k in keys if sc[k]["Acc."]]
            n = len(keys)
            per[lv] = {"n": n, "n_correct": len(ok),
                       "cov_grounded": 100 * math.fsum(sc[k]["Acc."] * md[k][f"{modality}_coverage"]
                                                       for k in keys) / n if n else 0.0,
                       "iou_grounded": 100 * math.fsum(sc[k]["Acc."] * md[k][f"{modality}_iou"]
                                                       for k in keys) / n if n else 0.0,
                       "mean_cov_if_correct": 100 * math.fsum(md[k][f"{modality}_coverage"] for k in ok)
                       / len(ok) if ok else 0.0,
                       "mean_iou_if_correct": 100 * math.fsum(md[k][f"{modality}_iou"] for k in ok)
                       / len(ok) if ok else 0.0}
        out[m] = per
    return {"modality": modality, "by_mode": out}


# ---------------------------------------------------------------- intervals (descriptive)
DESCRIPTIVE_MODE = "diag_no_brackets"  # most tolerant reading of the predicted intervals


def _raw_lists(raw: str) -> dict | None:
    """The evidence lists exactly as written ({"visual": [time strings] or None, "audio": ...}),
    or None when no JSON object can be read (e.g. output cut by max_tokens)."""
    obj = _json_object(raw)
    if obj is None:
        return None
    out = {}
    for m in ("visual", "audio"):
        items = obj.get(f"{m}_evidence")
        out[m] = [it.get("time") if isinstance(it, dict) else it for it in items] if isinstance(items, list) else None
    return out


def question_intervals(rec: dict, res: dict | None, pred: dict | None, t: float | None) -> dict:
    """Per-question descriptive block. pred: the DESCRIPTIVE_MODE prediction (or None).
    gt: annotated evidence; pred: None if the question has no successful output."""
    gt_a = iv.union(_intervals(rec["evidence"]["audio"]))
    gt_v = iv.union(_intervals(rec["evidence"]["visual"]))
    out = {"video_seconds": t,
           "gt": {"n_a": len(rec["evidence"]["audio"]), "n_v": len(rec["evidence"]["visual"]),
                  **iv.pair_stats(gt_a, gt_v, t)},
           "pred": None}
    if not res or res.get("status") != "ok":
        return out
    lists = _raw_lists(res.get("raw_response", ""))
    n_a = len(lists["audio"]) if lists and lists["audio"] is not None else None
    n_v = len(lists["visual"]) if lists and lists["visual"] is not None else None
    # runs before 2026-11-16 have only finish_reason (as in format_report / stop_cause_counts)
    cause = res.get("stop_cause") or ("length" if res.get("finish_reason") == "length" else "natural_stop")
    loop = cause != "natural_stop" or max(n_a or 0, n_v or 0) >= iv.LOOP_MIN_ITEMS
    p_a = iv.union(pred.get("audio_evidence", [])) if pred else []
    p_v = iv.union(pred.get("visual_evidence", [])) if pred else []
    both = iv.union(p_a + p_v)
    cross = {"a_gt_a": iv.iou(p_a, gt_a), "a_gt_v": iv.iou(p_a, gt_v),
             "v_gt_v": iv.iou(p_v, gt_v), "v_gt_a": iv.iou(p_v, gt_a)}
    anchor_a, anchor_v = iv.iou(both, gt_a), iv.iou(both, gt_v)
    lb = iv.length(both)
    # location-only index: share of the predicted time inside GT_a minus inside GT_v
    # (the IoU index also depends on how long each GT is)
    loc = ((iv.intersection_length(both, gt_a) - iv.intersection_length(both, gt_v)) / lb) if lb > 0 else None
    out["pred"] = {
        "n_a": n_a, "n_v": n_v, "loop": loop,
        "identical_lists": (lists["audio"] == lists["visual"]
                            if lists and lists["audio"] is not None and lists["visual"] is not None else None),
        "evaluable": bool(p_a) and bool(p_v) and not loop,
        **iv.pair_stats(p_a, p_v, t),
        "frac_video_a": iv.clipped_length(p_a, t) / t if t else None,
        "frac_video_v": iv.clipped_length(p_v, t) / t if t else None,
        "cross_iou": cross,
        "hit_a": cross["a_gt_a"] >= iv.HIT_IOU, "hit_v": cross["v_gt_v"] >= iv.HIT_IOU,
        # union of the audio and visual prediction vs each GT (anchoring of twins)
        "anchor": {"iou_gt_a": anchor_a, "iou_gt_v": anchor_v, "index": anchor_a - anchor_v,
                   "index_location": loc},
        "both_lists_nonempty": bool(p_a) and bool(p_v),
    }
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return math.fsum(xs) / len(xs) if xs else None


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = len(xs) // 2
    return xs[k] if len(xs) % 2 else (xs[k - 1] + xs[k]) / 2


def _share(k: int, n: int):
    return 100 * k / n if n else None


def _hist(values) -> dict:
    counts = {b: 0 for b in iv.BUCKETS}
    for v in values:
        counts[iv.bucket(v)] += 1
    return {b: c for b, c in counts.items() if c}


def intervals_group(items: list[dict], compact: bool = False) -> dict:
    """Aggregate of per-question interval blocks. Geometry means are over the
    'evaluable' questions (successful output, both predicted lists non-empty after the
    tolerant parser, no loop); GT values are on the SAME questions, so that predictions
    and GT are compared pairwise. Shares in %."""
    with_pred = [x for x in items if x["pred"] is not None]
    ev = [x for x in with_pred if x["pred"]["evaluable"]]
    P = lambda x: x["pred"]  # noqa: E731
    G = lambda x: x["gt"]  # noqa: E731

    def twins_block(t_twin):
        twins = sum(P(x)["iou"] >= t_twin for x in ev)
        same = sum(G(x)["iou"] >= t_twin for x in ev)
        blk = {"twins": _share(twins, len(ev)), "gt_same": _share(same, len(ev)),
               "excess": (_share(twins, len(ev)) - _share(same, len(ev))) if ev else None,
               "among_gt_separate": {}}
        for s in iv.SEPARATE_GRID:
            sep = [x for x in ev if G(x)["iou"] <= s]
            blk["among_gt_separate"][f"<={s}"] = {"n": len(sep),
                                                  "twins": _share(sum(P(x)["iou"] >= t_twin for x in sep), len(sep))}
        return blk

    main = twins_block(iv.TWIN_IOU)
    sep_main = [x for x in ev if G(x)["iou"] <= iv.SEPARATE_IOU]
    # sensitivity: loops included when their lists are readable (e.g. --constrained json runs)
    wl = [x for x in with_pred if P(x)["both_lists_nonempty"]]
    incl_loops = {"n": len(wl), "twins": _share(sum(P(x)["iou"] >= iv.TWIN_IOU for x in wl), len(wl)),
                  "gt_same": _share(sum(G(x)["iou"] >= iv.TWIN_IOU for x in wl), len(wl))}
    incl_loops["excess"] = (incl_loops["twins"] - incl_loops["gt_same"]) if wl else None
    out = {"n": len(items), "n_with_output": len(with_pred),
           "n_loop": sum(P(x)["loop"] for x in with_pred), "n_evaluable": len(ev),
           "identical_lists": _share(sum(P(x)["identical_lists"] is True for x in ev), len(ev)),
           "twins": main["twins"], "gt_same": main["gt_same"], "excess": main["excess"],
           "n_gt_separate": len(sep_main),
           "twins_among_gt_separate": main["among_gt_separate"][f"<={iv.SEPARATE_IOU}"]["twins"],
           "including_readable_loops": incl_loops}
    if compact:
        return out
    S = [x for x in sep_main if P(x)["iou"] >= iv.TWIN_IOU]
    hit_a = [P(x)["anchor"]["iou_gt_a"] > 0 for x in S]
    hit_v = [P(x)["anchor"]["iou_gt_v"] > 0 for x in S]
    geo = lambda get: {  # noqa: E731
        "iou": _mean(get(x)["iou"] for x in ev), "overlap": _mean(get(x)["overlap"] for x in ev),
        "gap_norm_median": _median(get(x)["gap_norm"] for x in ev),
        "centre_dist_norm_median": _median(get(x)["centre_dist_norm"] for x in ev),
        "log2_len_ratio": _mean(get(x)["log2_len_ratio"] for x in ev),
        "dur_a": _mean(get(x)["dur_a"] for x in ev), "dur_v": _mean(get(x)["dur_v"] for x in ev)}
    out.update({
        "pred": {**geo(P), "frac_video_a": _mean(P(x)["frac_video_a"] for x in ev),
                 "frac_video_v": _mean(P(x)["frac_video_v"] for x in ev)},
        "gt": {**geo(G), "share_same_ge_0.8": main["gt_same"],
               "share_separate_le_0.2": _share(len(sep_main), len(ev))},
        "cross_iou": {k: (100 * v if (v := _mean(P(x)["cross_iou"][k] for x in ev)) is not None else None)
                      for k in ("a_gt_a", "a_gt_v", "v_gt_v", "v_gt_a")},
        "sensitivity": {f">={t}": twins_block(t) for t in iv.TWIN_GRID},
        "anchoring_twins_gt_separate": {
            "n": len(S), "mean_index": _mean(P(x)["anchor"]["index"] for x in S),
            "mean_index_location": _mean(P(x)["anchor"]["index_location"] for x in S),
            "only_gt_a": sum(a and not v for a, v in zip(hit_a, hit_v)),
            "only_gt_v": sum(v and not a for a, v in zip(hit_a, hit_v)),
            "both": sum(a and v for a, v in zip(hit_a, hit_v)),
            "none": sum(not a and not v for a, v in zip(hit_a, hit_v))},
        "n_intervals": {"pred_a": _hist(P(x)["n_a"] for x in with_pred),
                        "pred_v": _hist(P(x)["n_v"] for x in with_pred),
                        "gt_a": _hist(G(x)["n_a"] for x in items), "gt_v": _hist(G(x)["n_v"] for x in items)},
    })
    return out


def intervals_summary(records: list[dict], blocks: dict[str, dict]) -> dict:
    by_level = {name: intervals_group([blocks[str(r["qa_id"])] for r in rs])
                for name, rs in _level_groups(records).items()}
    caps: dict[str, list] = {}
    for r in records:
        caps.setdefault(r["capability"], []).append(blocks[str(r["qa_id"])])
    return {"parser": DESCRIPTIVE_MODE,
            "thresholds": {"twin_iou": iv.TWIN_IOU, "separate_iou": iv.SEPARATE_IOU,
                           "hit_iou": iv.HIT_IOU, "loop_min_items": iv.LOOP_MIN_ITEMS},
            **by_level,
            "by_capability": {c: intervals_group(b, compact=True) for c, b in sorted(caps.items())}}


# ---------------------------------------------------------------- answer probabilities
CONFIDENCE_GRID = (0.3, 0.5, 0.7, 0.9)


def _letter_probs(letters: dict | None, answer: str | None, gt: str) -> dict | None:
    p = answer_probs.renormalise(letters) if letters else None
    if p is None:
        return None
    top = sorted(p.values(), reverse=True)
    return {"p": p, "argmax": max(p, key=p.get), "p_answer": p.get(answer) if answer else None,
            "p_gt": p.get(gt), "margin": top[0] - (top[1] if len(top) > 1 else 0.0)}


def question_probs(rec: dict, res: dict | None) -> dict | None:
    """Per-question probabilities (None if the run stored none)."""
    if not res or res.get("status") != "ok":
        return None
    out = {}
    alp = res.get("answer_logprobs")
    if isinstance(alp, dict):
        if alp.get("found"):
            answer = alp["chosen"].strip() if alp.get("chosen_is_letter") else None
            lp = _letter_probs(alp.get("letters"), answer, rec["answer"])
            out["generation"] = {"found": True, "answer": answer, **(lp or {}),
                                 "letter_mass": alp.get("letter_mass"),
                                 "missing_letters": alp.get("missing_letters")}
        else:
            out["generation"] = {"found": False, "reason": alp.get("reason")}
    fa = res.get("forced_answer")
    if isinstance(fa, dict):
        if fa.get("found"):
            ref = fa["reference_answer"]
            lp = _letter_probs(fa.get("letters"), ref, rec["answer"]) or {}
            blk = {"found": True, "reference_answer": ref, **lp, "letter_mass": fa.get("letter_mass"),
                   "prefix_tokens_match": fa.get("prefix_tokens_match")}
            ref_lp = _letter_probs(fa.get("reference_letters"), ref, rec["answer"])
            if ref_lp and lp.get("p_answer") is not None:
                # > 0: this run's input supports the reference answer less than the reference input did
                blk["reference_p_answer"] = ref_lp["p_answer"]
                blk["delta_logit"] = (answer_probs.clipped_logit(ref_lp["p_answer"])
                                      - answer_probs.clipped_logit(lp["p_answer"]))
            out["forced"] = blk
        else:
            out["forced"] = {"found": False, "reason": fa.get("reason")}
    return out or None


def probs_group(rows: list[tuple[dict, dict | None]]) -> dict | None:
    """rows: (annotation record, per-question probs block). None if no probabilities."""
    gen = [(r, q["generation"]) for r, q in rows if q and q.get("generation", {}).get("found")]
    frc = [(r, q["forced"]) for r, q in rows if q and "forced" in q]
    if not gen and not frc:
        return None
    out = {"n": len(rows)}
    if gen:
        pa = [(r, g) for r, g in gen if g.get("p_answer") is not None]
        out["generation"] = {
            "n_found": len(gen),
            "n_not_found": sum(1 for _, q in rows if q and q.get("generation") and not q["generation"].get("found")),
            "mean_p_answer": _mean(g["p_answer"] for _, g in pa),
            "median_p_answer": _median(g["p_answer"] for _, g in pa),
            "mean_p_gt": _mean(g.get("p_gt") for _, g in gen),
            "mean_margin": _mean(g.get("margin") for _, g in gen),
            "tau": _mean(abs(answer_probs.clipped_logit(g["p_answer"])) for _, g in pa),
            "mean_letter_mass": _mean(g.get("letter_mass") for _, g in gen),
            "n_with_missing_letters": sum(bool(g.get("missing_letters")) for _, g in gen),
            "acc_at_answer_position": _share(sum(g["answer"] == r["answer"] for r, g in pa), len(pa)),
            "by_confidence": {f">={t}": {"n": len(sel := [(r, g) for r, g in pa if g["p_answer"] >= t]),
                                         "acc": _share(sum(g["answer"] == r["answer"] for r, g in sel), len(sel))}
                              for t in CONFIDENCE_GRID},
        }
    if frc:
        ok = [(r, f) for r, f in frc if f.get("found")]
        # deltas only where the forced prompt ends with exactly the reference's tokens
        with_ref = [f for _, f in ok if "delta_logit" in f and f.get("prefix_tokens_match") is not False]
        out["forced"] = {
            "n": len(frc), "n_found": len(ok),
            "n_prefix_tokens_mismatch": sum(f.get("prefix_tokens_match") is False for _, f in ok),
            "mean_p_reference_answer": _mean(f.get("p_answer") for _, f in ok),
            "argmax_is_reference_answer": _share(sum(f.get("argmax") == f["reference_answer"] for _, f in ok), len(ok)),
            "n_with_reference_p": len(with_ref),
            "mean_delta_logit": _mean(f["delta_logit"] for f in with_ref),
            "mean_abs_delta_logit": _mean(abs(f["delta_logit"]) for f in with_ref),
            "max_abs_delta_p": max((abs(f["p_answer"] - f["reference_p_answer"]) for f in with_ref), default=None),
            "mean_abs_delta_p": _mean(abs(f["p_answer"] - f["reference_p_answer"]) for f in with_ref),
        }
    return out


def probs_summary(records: list[dict], blocks: dict[str, dict | None]) -> dict | None:
    out = {name: probs_group([(r, blocks.get(str(r["qa_id"]))) for r in rs])
           for name, rs in _level_groups(records).items()}
    return out if out.get("Overall") else None


def score_records(records: list[dict], results: dict[str, dict],
                  video_seconds: dict[str, float] | None = None, input_mode: str = "av",
                  dropped: str | None = None) -> dict:
    """Everything that results.json holds except run name and input statistics.
    Metric maths: scripts/eval_example.py::compute_grounded_scores (authors' code).
    input_mode v/a/t, or dropped (an av run's --drop-evidence field): the evidence lists
    the prompt does not ask for are scored as empty."""
    unasked = DROPPED_FIELD[dropped] if dropped else UNASKED_BY_INPUT.get(input_mode, ())
    given = KEPT_MODALITY[dropped] if dropped else GIVEN_MODALITY.get(input_mode)
    modes = {m: score_mode(records, results, m, unasked) for m in MODES}
    sources = answer_source_report(records, results)
    vsec = video_seconds or {}
    # Descriptive interval measures: video+audio runs only (in v/a/t runs one or both
    # lists are not asked for, so audio-vs-visual comparisons are meaningless).
    iblocks = ({str(r["qa_id"]): question_intervals(r, results.get(str(r["qa_id"])),
                                                    modes[DESCRIPTIVE_MODE]["preds"].get(str(r["qa_id"])),
                                                    vsec.get(r["video_id"]))
                for r in records} if not unasked else None)
    pblocks = {str(r["qa_id"]): question_probs(r, results.get(str(r["qa_id"]))) for r in records}
    questions = []
    for rec in records:
        key = str(rec["qa_id"])
        res = results.get(key) or {}
        ok = res.get("status") == "ok"
        q = {"qa_id": rec["qa_id"], "video_id": rec["video_id"], "level": rec["level"],
             "capability": rec["capability"], "status": res.get("status", "missing")}
        if res.get("error_type"):
            q["error_type"] = res["error_type"]
        q.update({
            "answer_source": answer_source(res.get("raw_response", "")) if ok else "no_output",
            "stop_cause": res.get("stop_cause") if ok else None,
            "prompt_tokens": res.get("prompt_tokens"),
            "n_output_tokens": res.get("n_output_tokens"),
            "gt": {"answer": rec["answer"], "visual": _intervals(rec["evidence"]["visual"]),
                   "audio": _intervals(rec["evidence"]["audio"])},
            "pred": {m: ({"answer": p["answer"], "visual": [list(i) for i in p.get("visual_evidence", [])],
                          "audio": [list(i) for i in p.get("audio_evidence", [])]}
                         if (p := modes[m]["preds"].get(key)) else None) for m in MODES},
            "scores": {m: {k: modes[m]["scores"][key][k] for k in MAIN_METRICS} for m in MODES},
        })
        if iblocks is not None:
            q["intervals"] = iblocks[key]
        questions.append(q)
    letters = {"gt": letter_distribution(records, lambda r: r["answer"])}
    for m in MODES:
        letters[m] = letter_distribution(records, lambda r, m=m: (modes[m]["preds"].get(str(r["qa_id"]))
                                                                   or {}).get("answer"))
    out = _rounded({
        "n_questions": len(records),
        "summary": {m: modes[m]["summary"] for m in MODES},
        "by_capability": {m: modes[m]["by_capability"] for m in MODES},
        "baselines": baselines(records),
        "diagnostics": {
            "parsing": {m: modes[m]["parsing"] for m in MODES},
            "answer_sources": {k: {"n": v["n"], "correct": v["correct"], "letters": v["letters"]}
                               for k, v in sources.items()},
            "stop_causes": stop_cause_counts(records, results),
            "format_errors": format_report(records, results, video_seconds),
            "letters": letters,
        },
        **({"input_mode": input_mode, "unasked_evidence_scored_empty": list(unasked)} if unasked else {}),
        **({"given_modality": given_modality_report(records, modes, given)} if given else {}),
        **({"intervals_summary": intervals_summary(records, iblocks)} if iblocks is not None else {}),
        "questions": questions,
    })
    # Probabilities keep 6 decimals (3 would turn p in [0.9995, 1) into 1.0 and hide the
    # small differences the forced readout is checked on).
    ps = probs_summary(records, pblocks)
    if ps:
        out = {**{k: v for k, v in out.items() if k != "questions"}, "probs_summary": _rounded(ps, 6),
               "questions": out["questions"]}
    for q in out["questions"]:
        if pblocks[str(q["qa_id"])] is not None:
            q["probs"] = _rounded(pblocks[str(q["qa_id"])], 6)
    return out


def score_file(results_path: Path, annotation: Path) -> dict:
    """Score a single results file against ALL annotation records."""
    return score_records(load_annotations(annotation), load_latest(results_path))


# ---------------------------------------------------------------- run folders
RUNS_MD = Path(__file__).resolve().parent / "output" / "RUNS.md"
EVAL_DIR = "evaluation"


def input_stats_summary(results: dict[str, dict], qa_ids: list[int]) -> dict:
    rows = [results[str(q)] for q in qa_ids if str(q) in results]
    ok = [r for r in rows if r.get("status") == "ok"]

    def rng(key):
        vals = [r[key] for r in ok if r.get(key) is not None]
        return [min(vals), max(vals)] if vals else None
    errors: dict[str, int] = {}
    for r in rows:
        if r.get("status") != "ok":
            errors[r.get("error_type", "error")] = errors.get(r.get("error_type", "error"), 0) + 1
    return {"n_questions": len(qa_ids), "n_recorded": len(rows), "n_ok": len(ok),
            "missing": len(qa_ids) - len(rows), "errors_by_type": errors,
            "prompt_tokens_min_max": rng("prompt_tokens"), "video_tokens_min_max": rng("video_tokens"),
            "audio_tokens_min_max": rng("audio_tokens"), "frames_min_max": rng("frames"),
            "video_seconds_min_max": rng("video_seconds"), "audio_seconds_min_max": rng("audio_seconds"),
            "context_fraction_max": max((r["context_fraction"] for r in ok if r.get("context_fraction")),
                                        default=None)}


def run_scores(run_dir: Path) -> dict | None:
    """{"summary": {mode: {level: metrics}}, "questions": {mode: {qa_id: scores}}} of a
    scored run (evaluation/results.json, or scores.json for runs before 2026-11-16)."""
    new, old = run_dir / EVAL_DIR / "results.json", run_dir / "scores.json"
    if new.exists():
        res = json.loads(new.read_text(encoding="utf-8"))
        if "summary" not in res:
            return None  # stats-only run
        ov_i = (res.get("intervals_summary") or {}).get("Overall") or {}
        ov_p = ((res.get("probs_summary") or {}).get("Overall") or {}).get("generation") or {}
        return {"summary": res["summary"],
                "questions": {m: {q["qa_id"]: q["scores"][m] for q in res["questions"]} for m in res["summary"]},
                "twins": ov_i.get("twins"), "mean_p_answer": ov_p.get("mean_p_answer")}
    if old.exists():
        sc = json.loads(old.read_text(encoding="utf-8"))
        modes = [m for m in MODES if m in sc]
        return {"summary": {m: sc[m]["summary"] for m in modes},
                "questions": {m: {r["qa_id"]: r["scores"] for r in sc[m]["per_question"]} for m in modes}}
    return None


def rebuild_runs_md() -> None:
    """Rewrite RUNS.md from every run folder in custom/output/ (folders starting
    with '_' are not runs). Rows come from info.txt + the evaluation results, so
    the index never drifts from the run folders."""
    fmt = lambda b: f"{b['Acc.']:.1f} / {b['C.G.']:.1f} / {b['B.G.']:.1f}"
    rows = []
    for d in sorted(RUNS_MD.parent.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        meta = read_run_meta(d)
        if meta is None:
            continue
        rt, st = meta["run"], meta["settings"]
        resp = load_outputs(d)
        n = st["subset_n"]
        n_ok = sum(1 for r in resp.values() if r.get("status") == "ok")
        sc = None if st.get("stats_only") else run_scores(d)
        if sc:
            ov = {m: v["Overall"] for m, v in sc["summary"].items()}
            cells = [fmt(ov["strict"]), fmt(ov["permissive"]),
                     f"{ov['permissive_no_free_text']['Acc.']:.1f}" if "permissive_no_free_text" in ov else "-",
                     fmt(ov["diag_no_brackets"]) if "diag_no_brackets" in ov else "-",
                     f"{sc['twins']:.1f}" if sc.get("twins") is not None else "-",
                     f"{sc['mean_p_answer']:.3f}" if sc.get("mean_p_answer") is not None else "-"]
        else:
            cells = ["(stats only)" if st.get("stats_only") else "(not scored)"] * 2 + ["-"] * 4
        desc = rt["description"].replace("|", "/").replace("\n", " ")
        rows.append((rt["started"], f"| {d.name} | {rt['started'][:16].replace('T', ' ')} | {n} | {desc} | "
                     + " | ".join(cells) + f" | {n_ok} / {n - n_ok} |\n"))
    head = ["# Runs\n", "\n",
            "Acc / C.G. / B.G. are percentages over the run's subset (failed questions = 0). The diag no-brackets "
            "column is DIAGNOSTIC ONLY (permissive + timestamps without square brackets accepted). "
            "twins % = questions whose predicted audio and visual intervals have IoU >= 0.8, among those with "
            "both lists non-empty and no loop (video+audio runs; tolerant parser). mean p(answer) = mean "
            "probability of the model's answer letter, renormalised over the options (runs with "
            "--answer-logprobs). See each run's evaluation/ folder for details.\n", "\n",
            "| run | date | n | description | strict Acc / C.G. / B.G. | permissive Acc / C.G. / B.G. "
            "| no-free-text Acc | diag no-brackets Acc / C.G. / B.G. | twins % | mean p(answer) | ok / failed |\n",
            "|---|---|---:|---|---|---|---:|---|---:|---:|---|\n"]
    RUNS_MD.write_text("".join(head + [r for _, r in sorted(rows)]), encoding="utf-8")


# EvaOmni paper (arXiv:2610.28444v2), Table 2: Acc. / C.G. / B.G. in %, all 1027 questions.
PAPER_TABLE2 = {
    "Qwen3-Omni-Instruct-30B-A3B": {
        "Level 1": (28.6, 5.1, 0.6), "Level 2": (22.4, 3.4, 0.4),
        "Level 3": (22.2, 2.4, 0.1), "Overall": (25.2, 4.0, 0.4)},
    "Qwen3-Omni-Thinking-30B-A3B": {
        "Level 1": (26.3, 11.4, 4.8), "Level 2": (24.4, 6.2, 1.2),
        "Level 3": (21.6, 4.1, 0.6), "Overall": (24.8, 8.3, 2.8)},
}
# Table 6(d): Acc. of Qwen3-Omni-Instruct-30B-A3B with one input only; a question
# counts as correct only if it is correct in both of two independent runs.
PAPER_TABLE6D = {"a": 18.2, "v": 12.5}
INPUT_LABELS = {"v": "video frames, no audio", "a": "audio track, no frames",
                "t": "question and options, no video, no audio"}
MODE_LABELS = {"strict": "STRICT", "permissive": "PERMISSIVE",
               "permissive_no_free_text": "PERMISSIVE, NO FREE TEXT",
               "diag_no_brackets": "DIAGNOSTIC ONLY: permissive + timestamps without [] accepted"}
LEVELS = ("Level 1", "Level 2", "Level 3", "Overall")


def _f(v, fmt="{:.1f}", none="-"):
    """Format v; None -> '-' padded to the field width of fmt (keeps table columns aligned)."""
    if v is not None:
        return fmt.format(v)
    m = re.match(r"\{:[+-]?(\d+)", fmt)
    return none.rjust(int(m.group(1))) if m else none


def format_grounding_detail(res: dict) -> list[str]:
    L = ["", "GROUNDING DETAIL, over all questions (failed = 0): IoU_a / IoU_v = mean IoU x 100, not multiplied "
             "by correctness; R@0.3 = % with IoU >= 0.3; quadrants = % of questions, C = correct, G = both IoUs >= 0.5",
         f"  {'':26s}" + "".join(f"{k.replace('not', '¬'):>9s}" for k in GROUNDING_DETAIL)]
    for mode in ("strict", "permissive", DESCRIPTIVE_MODE):
        for lv in LEVELS:
            b = res["summary"][mode].get(lv)
            if b is not None:
                L.append(f"  {mode:17s}{lv:9s}" + "".join(f"{b[k]:9.1f}" for k in GROUNDING_DETAIL))
    return L


def format_probs(ps: dict | None) -> list[str]:
    if not ps:
        return []
    L = ["", "ANSWER PROBABILITIES (letters renormalised over the question's options; custom/answer_probs.py)"]
    if any((ps.get(lv) or {}).get("generation") for lv in LEVELS):
        L.append(f"  generation   {'n':>5s}{'p(ans)':>8s}{'median':>8s}{'p(GT)':>8s}{'margin':>8s}{'tau':>7s}"
                 f"{'mass':>7s}{'acc@pos':>9s}   acc (n) at p(ans) >= 0.3 / 0.5 / 0.7 / 0.9")
        for lv in LEVELS:
            g = (ps.get(lv) or {}).get("generation")
            if not g:
                continue
            conf = " / ".join(f"{_f(c['acc'])} ({c['n']})" for c in g["by_confidence"].values())
            L.append(f"  {lv:12s} {g['n_found']:5d}{_f(g['mean_p_answer'], '{:8.3f}')}"
                     f"{_f(g['median_p_answer'], '{:8.3f}')}{_f(g['mean_p_gt'], '{:8.3f}')}"
                     f"{_f(g['mean_margin'], '{:8.3f}')}{_f(g['tau'], '{:7.2f}')}{_f(g['mean_letter_mass'], '{:7.3f}')}"
                     f"{_f(g['acc_at_answer_position'], '{:9.1f}')}   {conf}")
        ov = ps["Overall"].get("generation") or {}
        if ov:
            L.append(f"  answer position not found: {ov['n_not_found']}; questions with a letter outside the "
                     f"top-20: {ov['n_with_missing_letters']}")
    fo = (ps.get("Overall") or {}).get("forced")
    if fo:
        L += ["  forced readout (reference run's text before its answer letter, on this run's input):",
              f"    n {fo['n']}, found {fo['n_found']}, prefix tokens mismatching {fo['n_prefix_tokens_mismatch']}, "
              f"mean p(reference answer) {_f(fo['mean_p_reference_answer'], '{:.3f}')}, "
              f"argmax = reference answer {_f(fo['argmax_is_reference_answer'])}%",
              f"    vs the reference's own p (n {fo['n_with_reference_p']}, prefix tokens matching): mean delta logit "
              f"{_f(fo['mean_delta_logit'], '{:+.4f}')}, mean |delta logit| {_f(fo['mean_abs_delta_logit'], '{:.4f}')}, "
              f"mean |delta p| {_f(fo['mean_abs_delta_p'], '{:.4f}')}, max |delta p| {_f(fo['max_abs_delta_p'], '{:.4f}')}"
              "   (delta logit = logit p_reference - logit p_this_run; > 0 = less support here)"]
    return L


def format_intervals(isum: dict | None) -> list[str]:
    if not isum:
        return []
    th = isum["thresholds"]
    L = ["", f"INTERVALS (descriptive; parser {isum['parser']}; custom/intervals.py). twins = IoU(pred audio, pred "
             f"visual) >= {th['twin_iou']}; GT same = IoU(GT audio, GT visual) >= {th['twin_iou']}; GT separate = "
             f"IoU <= {th['separate_iou']}; loop = >= {th['loop_min_items']} intervals or cut by max_tokens.",
         "  Shares in % of the 'evaluable' questions (output, both predicted lists non-empty, no loop); n, loops, "
         "eval, GT sep = counts; IoU p / IoU GT = mean IoU(audio, visual) of prediction / GT on the same questions.",
         f"  {'':12s}{'n':>6s}{'loops':>6s}{'eval':>6s}{'identical':>10s}{'twins':>7s}{'GT same':>8s}{'excess':>8s}"
         f"{'GT sep':>7s}{'twins|sep':>10s}{'IoU p':>7s}{'IoU GT':>7s}"]
    for lv in LEVELS:
        g = isum.get(lv)
        if not g:
            continue
        L.append(f"  {lv:12s}{g['n']:6d}{g['n_loop']:6d}{g['n_evaluable']:6d}{_f(g['identical_lists'], '{:10.1f}')}"
                 f"{_f(g['twins'], '{:7.1f}')}{_f(g['gt_same'], '{:8.1f}')}{_f(g['excess'], '{:+8.1f}')}"
                 f"{g['n_gt_separate']:7d}{_f(g['twins_among_gt_separate'], '{:10.1f}')}"
                 f"{_f(g['pred']['iou'], '{:7.2f}')}{_f(g['gt']['iou'], '{:7.2f}')}")
    ov = isum.get("Overall")
    if ov:
        cx = ov["cross_iou"]
        an = ov["anchoring_twins_gt_separate"]
        il = ov["including_readable_loops"]
        L += [f"  Overall, loops included when their lists are readable (n {il['n']}): twins {_f(il['twins'])}, "
              f"GT same {_f(il['gt_same'])}, excess {_f(il['excess'], '{:+.1f}')}",
              f"  Overall, evaluable questions only, {isum['parser']} parser (NOT the IoU_a / IoU_v above, which are "
              f"over all questions): mean IoU x 100 pred_a-GT_a {_f(cx['a_gt_a'])}, pred_a-GT_v {_f(cx['a_gt_v'])}, "
              f"pred_v-GT_v {_f(cx['v_gt_v'])}, pred_v-GT_a {_f(cx['v_gt_a'])}",
              f"    pred: overlap {_f(ov['pred']['overlap'], '{:.2f}')}, log2 len ratio a/v "
              f"{_f(ov['pred']['log2_len_ratio'], '{:+.2f}')}, video claimed a/v {_f(ov['pred']['frac_video_a'], '{:.3f}')}"
              f" / {_f(ov['pred']['frac_video_v'], '{:.3f}')}; GT: overlap {_f(ov['gt']['overlap'], '{:.2f}')}, "
              f"log2 len ratio a/v {_f(ov['gt']['log2_len_ratio'], '{:+.2f}')}",
              f"    twins with separate GT (n {an['n']}): anchoring, mean of IoU(P, GT_a) - IoU(P, GT_v) "
              f"{_f(an['mean_index'], '{:+.3f}')} (also depends on the GT lengths), mean of share of P inside GT_a "
              f"- inside GT_v {_f(an['mean_index_location'], '{:+.3f}')} (location only); P = union of the audio and "
              f"visual prediction; P overlaps only GT_a {an['only_gt_a']}, only GT_v {an['only_gt_v']}, both "
              f"{an['both']}, neither {an['none']} questions",
              "    n intervals per question, pred a / pred v / GT a / GT v: "
              + " / ".join(json.dumps(ov["n_intervals"][k]) for k in ("pred_a", "pred_v", "gt_a", "gt_v"))]
    return L


def format_evaluation(res: dict, title: str, scored: str, meta: dict | None = None) -> str:
    """Plain-text evaluation report: every scoring mode vs the paper's Table 2."""
    st = (meta or {}).get("settings", {})
    paper_model = ("Qwen3-Omni-Thinking-30B-A3B" if "Thinking" in st.get("model", "")
                   else "Qwen3-Omni-Instruct-30B-A3B")
    paper = PAPER_TABLE2[paper_model]
    L = [f"EvaOmni evaluation: {title}"]
    if meta:
        L += [meta["run"]["description"], "",
              f"Model    : {st['model']}",
              f"Subset   : {st['subset']} (n={st['subset_n']})   decoding: {st['decoding']}   "
              f"input: {st['input_mode']}   seed: {st['seed']}"]
    imode = st.get("input_mode", "av")
    unimodal = imode in UNASKED_BY_INPUT
    show_diff = not unimodal
    L += [f"Scored   : {scored}",
          f"Paper    : Table 2, {paper_model} (all 1027 questions)"]
    if unimodal:
        L += [f"INPUT    : {imode} only ({INPUT_LABELS[imode]}). The PAPER rows are Table 2 (video+audio input),",
              "           shown for reference only, no differences printed.",
              f"           Paper Table 6(d), {paper_model}, this input: {PAPER_TABLE6D.get(imode, 'not reported')}"
              + (" (Acc. only; a question counts only if correct in BOTH of two runs:"
                 " custom/tools/both_runs_acc.py RUN1 RUN2)" if imode in PAPER_TABLE6D else
                 " (Table 6(d) text-only uses other models)"),
              "           Evidence lists the prompt does not ask for are scored as empty: "
              "C.G. <= Acc./2, B.G. = 0."]
    if st.get("drop_evidence"):
        L += [f"PROMPT   : {st['drop_evidence']['field']} not asked (--drop-evidence); that list is scored as "
              "empty, so C.G. <= Acc./2 and B.G. = 0. See the grounding of the other modality below."]
    L += ["Values in %. Failed or missing answers count 0." + (" In brackets: ours - paper." if show_diff else ""),
          ""]
    if res["n_questions"] != 1027:
        L += [f"WARNING: {res['n_questions']} questions, not the full benchmark; "
              "the paper's numbers are on all 1027 questions.", ""]
    L += [f"{'':12s}{'Acc.':>14s}{'C.G.':>14s}{'B.G.':>14s}{'n':>7s}", "PAPER"]
    for lv in LEVELS:
        L.append(f"  {lv:10s}" + "".join(f"{v:14.1f}" for v in paper[lv]))
    for mode, summ in res["summary"].items():
        d = res["diagnostics"]["parsing"][mode]
        L += ["", f"{MODE_LABELS.get(mode, mode)}   (parsed {d['parsed']}, unparsable {d['unparsable']}, "
                  f"failed/missing {d['failed_or_missing']})"]
        for lv in LEVELS:
            b = summ.get(lv)
            if b is None:
                continue
            cells = "".join((f"{f'{b[m]:.1f} ({b[m] - q:+.1f})':>14s}" if show_diff else f"{b[m]:14.1f}")
                            for m, q in zip(MAIN_METRICS, paper[lv]))
            L.append(f"  {lv:10s}{cells}{b['n']:7d}")
    L += format_grounding_detail(res)
    if "given_modality" in res:
        gm = res["given_modality"]
        L += ["", f"GROUNDING OF THE GIVEN MODALITY ({gm['modality']}) ALONE",
              "  cov-grounded = mean(correct x coverage), IoU-grounded = mean(correct x IoU) on this modality;",
              "  'if correct' = mean coverage / IoU over the correct answers only",
              f"  {'':26s}{'Acc.':>7s}{'cov-grnd':>10s}{'IoU-grnd':>10s}{'cov|ok':>8s}{'IoU|ok':>8s}"]
        for mode in ("strict", "diag_no_brackets"):
            for lv in LEVELS:
                if lv not in gm["by_mode"][mode] or lv not in res["summary"][mode]:
                    continue  # subset without this level (e.g. check10-l1)
                b, s = gm["by_mode"][mode][lv], res["summary"][mode][lv]
                L.append(f"  {mode[:14]:14s} {lv:10s} {s['Acc.']:7.1f}{b['cov_grounded']:10.1f}"
                         f"{b['iou_grounded']:10.1f}{b['mean_cov_if_correct']:8.1f}{b['mean_iou_if_correct']:8.1f}")
    bl = res["baselines"]
    L += ["", "BASELINES (Acc.)"]
    for lv in LEVELS:
        if lv in bl["chance"]:
            L.append(f"  {lv:10s}  always 'A' {bl['always_A'][lv]['Acc.']:5.1f}   "
                     f"chance {bl['chance'][lv]['Acc.']:5.1f}")
    L += format_probs(res.get("probs_summary"))
    L += format_intervals(res.get("intervals_summary"))
    dg = res["diagnostics"]
    L += ["", "DIAGNOSTICS",
          "  answer sources (permissive): " + json.dumps(
              {k: {"n": v["n"], "correct": v["correct"]} for k, v in dg["answer_sources"].items()}),
          "  stop causes: " + json.dumps(dg["stop_causes"]),
          "  format, questions with: " + json.dumps(dg["format_errors"]["questions_with"]),
          "  format, timestamps: " + json.dumps(dg["format_errors"]["timestamps"]),
          "  letters, overall counts:"]
    for name, dist in dg["letters"].items():
        L.append(f"    {name:24s} " + json.dumps(dist["Overall"]))
    return "\n".join(L) + "\n"


def score_run_dir(run_dir: Path, annotation: Path) -> None:
    meta = read_run_meta(run_dir)
    if meta is None:
        sys.exit(f"{run_dir}: no run settings in info.txt (not a run folder?)")
    records_all = load_annotations(annotation)
    subset = meta["settings"]["subset"]
    if subset == "full":
        qa_ids = sorted(r["qa_id"] for r in records_all)
    else:
        subset_file = Path(__file__).resolve().parent / "subsets" / f"{subset}.json"
        qa_ids = json.loads(subset_file.read_text())["qa_ids"]
    keep = set(qa_ids)
    records = [r for r in records_all if r["qa_id"] in keep]
    results = load_outputs(run_dir)
    for key in ("gt_shift", "video_shuffle"):
        # --gt-position / --shuffle: pieces of the video were moved, so the GT times are those of the new video.
        # Questions with no output keep the original GT (they score zero anyway).
        if not meta["settings"].get(key):
            continue
        import gt_shift  # only here: it needs torch
        shifts = {q: r[key] for q, r in results.items() if r.get(key)}
        lost = [q for q, r in results.items() if r.get("status") == "ok" and q not in shifts]
        if lost:
            sys.exit(f"{run_dir}: {key} run, but no new GT times recorded for {lost[:10]}")
        records = [gt_shift.shifted_record(r, shifts[str(r["qa_id"])]) if str(r["qa_id"]) in shifts else r
                   for r in records]
    if meta["settings"].get("prompt_key") == punctum_prompt.PROMPT_KEY:
        # PunctumOmni's prompt (run_qwen_omni.py --prompt-style punctum): its two-line answer becomes our
        # JSON with the one interval in both lists (custom/punctum_prompt.py); the original text is kept
        for r in results.values():
            if isinstance(r.get("raw_response"), str):
                r["raw_response_original"] = r["raw_response"]
                r["raw_response"] = punctum_prompt.convert(r["raw_response"])
    conv = {punctum_prompt.PROMPT_KEY_TWO: punctum_prompt.convert_two}.get(meta["settings"].get("prompt_key"))
    if "evidence" in ((meta["settings"].get("field_order") or {}).get("order") or []):
        conv = punctum_prompt.convert_joint  # run P2 (--field-order e-ans): one list, copied to both
    if conv is not None:
        # run P1 (PunctumOmni's prompt with two evidence lines) or P2 (our JSON with one "evidence" list):
        # rewritten as our JSON; the original text is kept
        for r in results.values():
            if isinstance(r.get("raw_response"), str):
                r["raw_response_original"] = r["raw_response"]
                r["raw_response"] = conv(r["raw_response"])
    scored = datetime.now().astimezone().isoformat(timespec="seconds")
    head = {"run": run_dir.name, "scored": scored}
    stats = input_stats_summary(results, qa_ids)
    ev = run_dir / EVAL_DIR
    ev.mkdir(exist_ok=True)
    if meta["settings"].get("stats_only"):
        res = {**head, "input": stats}
        text = None
    else:
        vsec = {r["video_id"]: r["video_seconds"] for r in results.values() if r.get("video_seconds")}
        scored_part = score_records(records, results, vsec, meta["settings"].get("input_mode", "av"),
                                    (meta["settings"].get("drop_evidence") or {}).get("field"))
        questions = scored_part.pop("questions")
        res = {**head, **scored_part, "input": _rounded(stats), "questions": questions}
        text = format_evaluation(res, run_dir.name, scored, meta)
        (ev / "evaluation.txt").write_text(text, encoding="utf-8")
    (ev / "results.json").write_text(pretty_json(res) + "\n", encoding="utf-8")
    with (run_dir / "info.txt").open("a", encoding="utf-8") as f:
        f.write(f"\nScored       : {scored}  -> {EVAL_DIR}/"
                + ("" if text else "  (stats-only run: input statistics only)") + "\n")
    rebuild_runs_md()
    if text:
        print(text)
    print(f"Wrote {ev}/ and updated {RUNS_MD}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", type=Path, help="a run folder in custom/output/ (preferred)")
    src.add_argument("--results", type=Path, help="a single results JSONL scored against all 1027 questions")
    ap.add_argument("--annotation", type=Path, default=REPO / "data" / "test_file.json")
    ap.add_argument("--out", type=Path, default=None,
                    help="with --results: where to write the JSON report (default: results.json next to it)")
    args = ap.parse_args()
    if args.run_dir:
        score_run_dir(args.run_dir, args.annotation)
        return
    if not args.results.exists():
        sys.exit(f"results file not found: {args.results}")
    out = score_file(args.results, args.annotation)
    print(format_evaluation(out, str(args.results), datetime.now().astimezone().isoformat(timespec="seconds")))
    dest = args.out or args.results.with_name("results.json")
    dest.write_text(pretty_json(out) + "\n", encoding="utf-8")
    print(f"Full report: {dest}")


if __name__ == "__main__":
    main()
