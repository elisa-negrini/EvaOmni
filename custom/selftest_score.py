#!/usr/bin/env python3
"""Self-test for custom/score.py using synthetic result files.

  (a) annotations as predictions           -> 100 on every metric, both modes
  (b) wrong letter + perfect GT evidence   -> 0 on every metric, both modes
  (c) half of the questions missing        -> missing rows count zero (denominator = 1027)
  (d) parser edge cases on single questions (strict vs permissive behaviour)

Writes its fixtures to a temporary folder (deleted at exit). Exit code != 0 on failure.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402

REPO = score.REPO
ANN = REPO / "data" / "test_file.json"
_TMP = tempfile.TemporaryDirectory(prefix="evaomni_selftest_")
OUT = Path(_TMP.name)
records = score.load_annotations(ANN)
failures: list[str] = []


def check(cond: bool, msg: str):
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def gt_raw(rec, answer=None):
    ev = rec["evidence"]
    return json.dumps({
        "answer": answer or rec["answer"],
        "visual_evidence": [{"time": e["time"]} for e in ev["visual"]],
        "audio_evidence": [{"time": e["time"]} for e in ev["audio"]],
    })


def write(name, rows):
    p = OUT / f"{name}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p


def wrong_letter(rec):
    letters = score._OPTION_RE.findall(rec["options"])
    return next(l for l in letters if l != rec["answer"] and l <= "H")


# (a) ground truth as prediction
print("\n(a) annotations as predictions")
out_a = score.score_file(write("gt", [{"qa_id": r["qa_id"], "status": "ok", "raw_response": gt_raw(r)}
                                      for r in records]), ANN)
print(score.format_evaluation(out_a, "selftest (a)", "now"))
for mode in ("strict", "permissive"):
    for blk_name, blk in out_a["summary"][mode].items():
        check(all(math.isclose(blk[m], 100.0) for m in score.MAIN_METRICS + ("IoU_a", "IoU_v", "R@0.3_a",
                                                                              "R@0.3_v", "C,G"))
              and blk["C,notG"] == blk["notC,G"] == blk["notC,notG"] == 0.0,
              f"{mode} {blk_name}: Acc/C.G./B.G./IoU/R@0.3/C,G = 100, other quadrants 0")

# (b) wrong letter, perfect evidence
print("\n(b) wrong answers with perfect evidence")
out_b = score.score_file(write("wrong", [{"qa_id": r["qa_id"], "status": "ok",
                                          "raw_response": gt_raw(r, wrong_letter(r))} for r in records]), ANN)
for mode in ("strict", "permissive"):
    for blk_name, blk in out_b["summary"][mode].items():
        check(all(blk[m] == 0.0 for m in score.MAIN_METRICS) and math.isclose(blk["notC,G"], 100.0)
              and math.isclose(blk["IoU_a"], 100.0) and blk["C,G"] == 0.0,
              f"{mode} {blk_name}: Acc/C.G./B.G. = 0, IoU = 100, all in quadrant notC,G")

# (c) missing rows + failed inference keep the denominator
print("\n(c) half missing, a few infer_error")
half = records[: len(records) // 2]
rows = [{"qa_id": r["qa_id"], "status": "ok", "raw_response": gt_raw(r)} for r in half]
rows += [{"qa_id": r["qa_id"], "status": "infer_error", "raw_response": ""} for r in records[-5:]]
out_c = score.score_file(write("half", rows), ANN)
exp = 100 * len(half) / len(records)
for mode in ("strict", "permissive"):
    check(math.isclose(out_c["summary"][mode]["Overall"]["Acc."], exp, abs_tol=1e-3),
          f"{mode}: overall Acc = {exp:.2f} (n=1027 in denominator)")

# (d) parser edge cases on qa_id of record 0
print("\n(d) parser edge cases")
r0 = records[0]
qa, gt = r0["qa_id"], r0["answer"]
v = r0["evidence"]["visual"][0]["time"]
a = r0["evidence"]["audio"][0]["time"]
cases = {
    # name: (raw, strict_correct, permissive_correct, permissive_BG_should_be_1)
    "fenced json": (f'```json\n{{"answer":"{gt}","visual_evidence":[{{"time":"{v}"}}],'
                    f'"audio_evidence":[{{"time":"{a}"}}]}}\n```', 1, 1, True),
    "bare letter": (f"The answer is {gt}.", 0, 1, False),
    "json in prose": (f'Sure! {{"answer":"{gt}","visual_evidence":[{{"time":"{v}"}}],'
                      f'"audio_evidence":[{{"time":"{a}"}}]}} hope it helps', 0, 1, True),
    "one bad interval": (f'{{"answer":"{gt}","visual_evidence":[{{"time":"{v}"}},{{"time":"[xx]"}}],'
                         f'"audio_evidence":[{{"time":"{a}"}}]}}', 0, 1, True),
    "answer with text": (f'{{"answer":"{gt}. 1 time","visual_evidence":[],"audio_evidence":[]}}', 0, 1, False),
    "missing audio list": (f'{{"answer":"{gt}","visual_evidence":[{{"time":"{v}"}}]}}', 0, 1, False),
}
for name, (raw, s_exp, p_exp, bg1) in cases.items():
    res = {str(qa): {"qa_id": qa, "status": "ok", "raw_response": raw}}
    one = [r0]
    s = score.compute_grounded_scores(one, score.build_latest_for_scorer(one, res, "strict")[0])
    p = score.compute_grounded_scores(one, score.build_latest_for_scorer(one, res, "permissive")[0])
    s_acc = s["per_question"][0]["scores"]["Acc."]
    p_q = p["per_question"][0]["scores"]
    check(s_acc == s_exp and p_q["Acc."] == p_exp and (p_q["B.G."] == 1.0) == bg1,
          f"{name!r}: strict Acc={s_acc} (exp {s_exp}), permissive Acc={p_q['Acc.']} "
          f"(exp {p_exp}), permissive B.G.={p_q['B.G.']:.2f}")

# (e) answer-source classification and the no-free-text variant
print("\n(e) answer sources")
src_cases = {
    # raw: (expected source, permissive letter, permissive_no_free_text keeps it?)
    f'{{"answer":"{gt}","visual_evidence":[],"audio_evidence":[]}}': ("json_letter", gt, True),
    f'{{"answer":"{gt.lower()}","visual_evidence":[],"audio_evidence":[]}}': ("json_letter", gt, True),
    '{"answer":"a man is talking","visual_evidence":[],"audio_evidence":[]}': ("json_nonstandard", "A", True),
    "I think it is a man talking, so the answer is E.": ("free_text", "A", False),
    "No idea.": ("none", "", False),
    '```json\n{"answer": "E", "visual_evidence": [{"time": "00:14"}, {"time": "00:2':
        ("truncated_json", "E", True),
}
for raw, (exp_src, exp_letter, kept) in src_cases.items():
    src = score.answer_source(raw)
    pred, _ = score.parse_permissive(raw, qa)
    pred_nf, _ = score.parse_permissive_no_free_text(raw, qa)
    letter = pred["answer"] if pred else ""
    check(src == exp_src and letter == exp_letter and (pred_nf is not None) == kept,
          f"{raw[:45]!r}: source={src} (exp {exp_src}), letter={letter!r} (exp {exp_letter!r}), "
          f"kept without free text={pred_nf is not None}")

mixed = [{"qa_id": r["qa_id"], "status": "ok", "raw_response": gt_raw(r)} for r in records[:10]]
mixed += [{"qa_id": r["qa_id"], "status": "ok", "raw_response": "Looking at a scene, answer " + r["answer"]}
          for r in records[10:20]]
out_e = score.score_file(write("mixed", mixed), ANN)
fs = out_e["diagnostics"]["answer_sources"]["free_text"]
check(fs["n"] == 10 and fs["letters"] == {"A": 10}, f"free_text n={fs['n']}, letters={fs['letters']}")
exp_nf = 100 * 10 / len(records)
check(math.isclose(out_e["summary"]["permissive_no_free_text"]["Overall"]["Acc."], exp_nf, abs_tol=1e-3),
      f"permissive_no_free_text overall Acc = {exp_nf:.2f} (only the 10 JSON answers)")
dist = out_e["diagnostics"]["letters"]["permissive"]["Overall"]
check(sum(dist.values()) == len(records) and dist.get("none") == len(records) - 20,
      f"pred letter distribution sums to 1027, none={dist.get('none')}")

# (f) interval geometry (custom/intervals.py) against the authors' temporal_iou
print("\n(f) interval geometry")
import random  # noqa: E402

import intervals as iv  # noqa: E402

rng = random.Random(0)
agree = True
for _ in range(2000):
    sets = [[(s, s + rng.uniform(0.5, 30)) for s in (rng.uniform(0, 300) for _ in range(rng.randint(1, 4)))]
            for _ in range(2)]
    ours = iv.iou(iv.union(sets[0]), iv.union(sets[1]))
    agree &= math.isclose(ours, score.eval_example.temporal_iou(sets[0], sets[1]), abs_tol=1e-9)
check(agree, "iou(union(a), union(b)) == eval_example.temporal_iou(a, b) on 2000 random interval sets")
A, V = iv.union([[10, 20]]), iv.union([[12, 15]])
check(math.isclose(iv.iou(A, V), 0.3) and iv.overlap(A, V) == 1.0 and iv.gap(A, V) == 0.0,
      "3 s inside 10 s: IoU 0.3, overlap 1, gap 0")
check(iv.gap(iv.union([[0, 5]]), iv.union([[8, 9], [30, 40]])) == 3.0 and iv.iou(iv.union([[0, 5]]),
      iv.union([[5, 9]])) == 0.0, "gap = closest points (3 s); touching intervals: IoU 0, merged in a union")
check(iv.union([[0, 5], [5, 7], [9, 8]]) == [[0.0, 7.0]], "union merges touching, drops end <= start")
check(iv.iou([], []) is None and iv.iou([], A) == 0.0 and iv.overlap([], A) is None, "empty sets")
st = iv.pair_stats(iv.union([[0, 10]]), iv.union([[20, 25]]), 100.0)
check(math.isclose(st["gap_norm"], 0.1) and math.isclose(st["centre_dist_norm"], 0.175)
      and st["log2_len_ratio"] == 1.0, "pair_stats: gap/T, centre distance/T, log2 length ratio")
check([iv.bucket(n) for n in (None, 0, 3, 4, 9, 10, 100)] == ["unknown", "0", "3", "4-9", "4-9", "10+", "10+"],
      "n-interval buckets")

# loop flag: stop_cause, and finish_reason="length" of runs before 2026-11-16
r0 = records[0]
ok_raw = {"status": "ok", "raw_response": gt_raw(r0)}
pred0 = score.parse_diag_no_brackets(gt_raw(r0), r0["qa_id"])[0]
check(not score.question_intervals(r0, ok_raw, pred0, 300.0)["pred"]["loop"]
      and score.question_intervals(r0, {**ok_raw, "stop_cause": "max_tokens_reached"}, pred0, 300.0)["pred"]["loop"]
      and score.question_intervals(r0, {**ok_raw, "finish_reason": "length"}, pred0, 300.0)["pred"]["loop"],
      "loop flag: natural stop no; max_tokens_reached yes; legacy finish_reason=length yes")

# GT as prediction: predicted geometry == GT geometry, cross IoU same modality = 100
ia = out_a["intervals_summary"]["Overall"]
check(ia["n_evaluable"] == len(records) and math.isclose(ia["excess"], 0.0, abs_tol=1e-9)
      and math.isclose(ia["cross_iou"]["a_gt_a"], 100.0) and math.isclose(ia["cross_iou"]["v_gt_v"], 100.0),
      f"GT as prediction: all evaluable, twins excess 0, cross IoU same modality 100 (excess {ia['excess']})")
same_strings = sum([e["time"] for e in r["evidence"]["audio"]] == [e["time"] for e in r["evidence"]["visual"]]
                   for r in records)
check(math.isclose(ia["identical_lists"], 100 * same_strings / len(records), abs_tol=1e-3),  # rounded to 3 dp
      f"identical lists = GT questions with identical audio/visual time strings ({same_strings})")

# On a real run: cross IoU pred-vs-GT of the same modality == the authors' IoU (diag parser)
REAL = score.REPO / "custom" / "output" / "qwen3omni_av_greedy_maxtok-2048"
if REAL.exists():
    res_real = score.load_outputs(REAL)
    vsec = {r["video_id"]: r["video_seconds"] for r in res_real.values() if r.get("video_seconds")}
    out_r = score.score_records(records, res_real, vsec)
    modal = score.score_mode(records, res_real, "diag_no_brackets")["modal"]
    mism = [q["qa_id"] for q in out_r["questions"] if q["intervals"]["pred"] is not None and (
        abs((q["intervals"]["pred"]["cross_iou"]["a_gt_a"] or 0) - modal[str(q["qa_id"])]["audio_iou"]) > 1e-3
        or abs((q["intervals"]["pred"]["cross_iou"]["v_gt_v"] or 0) - modal[str(q["qa_id"])]["visual_iou"]) > 1e-3)]
    check(not mism, f"real run: cross IoU same modality == authors' audio/visual IoU (mismatches {mism[:5]})")
    print("\n".join(score.format_intervals(out_r["intervals_summary"])))

# (g) answer probabilities in the scorer
print("\n(g) answer probabilities")
r0 = records[0]
letters = {L: None for L in "ABCDEFGH"}
letters.update({"A": math.log(0.5), "B": math.log(0.3), "C": math.log(0.1)})
ref_letters = dict(letters, A=math.log(0.8), B=math.log(0.1))
res = {"status": "ok", "raw_response": gt_raw(r0, "A"),
       "answer_logprobs": {"found": True, "chosen": "A", "chosen_is_letter": True, "letters": letters,
                           "letter_mass": 0.9, "missing_letters": list("DEFGH")},
       "forced_answer": {"found": True, "reference_answer": "A", "letters": letters, "letter_mass": 0.9,
                         "reference_letters": ref_letters, "prefix_tokens_match": True}}
qp = score.question_probs(r0, res)
g, f = qp["generation"], qp["forced"]
check(math.isclose(g["p_answer"], 0.5 / 0.9) and math.isclose(g["margin"], 0.2 / 0.9) and g["argmax"] == "A",
      f"generation: p(answer) {g['p_answer']:.4f} = 0.5/0.9, margin 0.2/0.9")
check(math.isclose(g["p_gt"], (letters[r0['answer']] is not None and math.exp(letters[r0['answer']]) / 0.9) or 0.0),
      f"generation: p(GT letter {r0['answer']})")
exp_dl = math.log(0.8 / 0.2) - math.log((0.5 / 0.9) / (1 - 0.5 / 0.9))  # reference mass 1.0, this run 0.9
check(math.isclose(f["delta_logit"], exp_dl), f"forced: delta logit {f['delta_logit']:.4f} = {exp_dl:.4f}")
ps = score.probs_group([(r0, qp)])
check(math.isclose(ps["generation"]["tau"], abs(math.log((0.5 / 0.9) / (0.4 / 0.9)))), "tau = |logit p(answer)|")
check(score.question_probs(r0, {"status": "ok", "raw_response": "x"}) is None, "no logprobs stored -> no probs block")

print("\n" + ("ALL TESTS PASSED" if not failures else f"{len(failures)} FAILURE(S)"))
sys.exit(1 if failures else 0)
