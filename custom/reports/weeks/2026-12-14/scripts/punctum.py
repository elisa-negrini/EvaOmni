"""PunctumOmni (Punctum3-Omni-SFT) on EVA-Omni, next to Qwen3-Omni. Writes next to this folder:
  assets/punctum_main.csv     Acc. / C.G. / B.G. / IoU / Hit per run
  assets/punctum_letters.csv  share of answers A-D and accuracy by position of the correct letter

Runs (all 1027 questions, failed = 0, parser permissive, our scorer custom/score.py):
  Punctum3-Omni-SFT, Qwen3-Omni   PunctumOmni's own code (github.com/abdurad/PunctumOmni), their prompt
                                  ("Evidence: [MM:SS - MM:SS]" + "Answer: X"), <= 64 frames; the one
                                  interval is scored as both the audio and the visual list
                                  (custom/punctum_to_ours.py; results in
                                  /nfs/data_lambda/enegrini/PunctumOmni/results/evaomni/<run>/ours/)
  Qwen3-Omni, our pipeline        qwen3omni_av_greedy_full_lp (free output) and
                                  qwen3omni_av_greedy-json_full_lp (constrained JSON): our prompt with
                                  separate audio and video lists, all frames at 1 FPS

Columns:
  Acc., C.G., B.G.   paper's metrics x 100
  IoU a / IoU v      mean temporal IoU of the predicted audio / visual intervals with the GT (x 100),
                     not multiplied by correctness
  Hit a / Hit v      % of questions with that IoU >= 0.3

Run:  <av_env python> custom/reports/weeks/2026-12-14/scripts/punctum.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
ASSETS = WEEK / "assets"
PUNCTUM = Path("/nfs/data_lambda/enegrini/PunctumOmni/results/evaomni")
RUNS = [  # label, setup, results.json
    ("Punctum3-Omni-SFT", "their code: 1 interval, ≤ 64 frames", PUNCTUM / "punctum3_sft" / "ours" / "results.json"),
    ("Qwen3-Omni", "their code: 1 interval, ≤ 64 frames", PUNCTUM / "qwen3omni_base" / "ours" / "results.json"),
    ("Qwen3-Omni", "ours: 2 lists, all frames, free output",
     CUSTOM / "output" / "qwen3omni_av_greedy_full_lp" / "evaluation" / "results.json"),
    ("Qwen3-Omni", "ours: 2 lists, all frames, JSON",
     CUSTOM / "output" / "qwen3omni_av_greedy-json_full_lp" / "evaluation" / "results.json"),
]
COLS = [("Acc.", "Acc."), ("C.G.", "C.G."), ("B.G.", "B.G."), ("IoU a", "IoU_a"), ("IoU v", "IoU_v"),
        ("Hit a", "R@0.3_a"), ("Hit v", "R@0.3_v")]


def main():
    rows = []
    for label, setup, path in RUNS:
        o = json.loads(path.read_text(encoding="utf-8"))["summary"]["permissive"]["Overall"]
        rows.append([label, setup] + [f"{o[k]:.1f}" for _, k in COLS])
    with (ASSETS / "punctum_main.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "setup"] + [c for c, _ in COLS])
        w.writerows(rows)

    # letters: their-code runs only (same prompt and options for both models)
    letters = []
    first = json.loads(RUNS[0][2].read_text(encoding="utf-8"))["questions"]
    gt = {q["qa_id"]: q["gt"]["answer"] for q in first}
    n_ad = sum(a in "ABCD" for a in gt.values())
    letters.append(["correct letter (GT)", f"{100 * n_ad / len(gt):.0f}", "", ""])
    for label, _, path in RUNS[:2]:
        qs = json.loads(path.read_text(encoding="utf-8"))["questions"]
        ans = {q["qa_id"]: ((q.get("pred") or {}).get("permissive") or {}).get("answer") for q in qs}
        share = 100 * sum((a or "") in list("ABCD") for a in ans.values()) / len(ans)
        acc = {h: [ans[q] == g for q, g in gt.items() if g in h] for h in ("ABCD", "EFGH")}
        letters.append([label, f"{share:.0f}"] + [f"{100 * sum(v) / len(v):.1f}" for v in acc.values()])
    with (ASSETS / "punctum_letters.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["", "answers A–D (%)", "Acc. when correct is A–D", "Acc. when correct is E–H"])
        w.writerows(letters)
    for p in ("punctum_main.csv", "punctum_letters.csv"):
        print((ASSETS / p).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
