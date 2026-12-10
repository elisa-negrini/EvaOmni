#!/usr/bin/env python3
"""Rescore a PunctumOmni evaluation run (their code, github.com/abdurad/PunctumOmni) with our scorer.

Their EVA-Omni prompt asks for two lines, "Evidence: [MM:SS - MM:SS]" and "Answer: X", and their
scorer copies the one interval to both the audio and the visual list. This script rewrites each
response as the JSON our prompt asks for, with the same interval(s) in both lists:
    {"answer": "X", "visual_evidence": [{"time": "[mm:ss,mm:ss]"}], "audio_evidence": [same]}
then runs custom/score.py --results on it, so the run gets our Acc. / C.G. / B.G. / IoU / Hit.

Differences from their scorer, both deliberate (our rules):
  * a response with more than one interval keeps all of them (theirs: the whole response is invalid,
    answer included);
  * the answer letter is read even if the interval is missing or unreadable (theirs: invalid).
The raw response is kept in "raw_response_original".

Usage (av_env), with a PunctumOmni results folder:
  python custom/punctum_to_ours.py /nfs/data_lambda/enegrini/PunctumOmni/results/evaomni/punctum3_sft
writes <folder>/ours/output.jsonl and <folder>/ours/results.json (+ the evaluation text on stdout).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INTERVAL = re.compile(r"(\d+):([0-5]\d)\s*[-–—,]\s*(\d+):([0-5]\d)")
ANSWER = re.compile(r"^\s*Answer\s*:\s*([A-H])\b", re.M | re.I)


def convert(raw: str) -> str:
    times = [f"[{int(a):02d}:{b},{int(c):02d}:{d}]" for a, b, c, d in INTERVAL.findall(raw)]
    letters = ANSWER.findall(raw)
    obj = {}
    if letters:
        obj["answer"] = letters[-1].upper()
    obj["visual_evidence"] = [{"time": t} for t in times]
    obj["audio_evidence"] = [{"time": t} for t in times]
    return json.dumps(obj, ensure_ascii=False)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run = Path(sys.argv[1])
    rows = []
    for f in sorted((run / "predictions").glob("*/predictions.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            ok = r.get("status") == "success" and isinstance(r.get("model_answer"), str)
            rows.append({"qa_id": int(r["question_id"]), "status": "ok" if ok else "error",
                         "raw_response": convert(r["model_answer"]) if ok else "",
                         "raw_response_original": r.get("model_answer")})
    out = run / "ours"
    out.mkdir(exist_ok=True)
    dest = out / "output.jsonl"
    with dest.open("w", encoding="utf-8") as s:
        for r in rows:
            s.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} responses converted -> {dest}", flush=True)
    subprocess.run([sys.executable, str(REPO / "custom" / "score.py"), "--results", str(dest),
                    "--out", str(out / "results.json")], check=True, cwd=REPO)


if __name__ == "__main__":
    main()
