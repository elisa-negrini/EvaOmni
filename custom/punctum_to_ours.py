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
The annotation file is the one the run used, found by its sha256 (settings.json: annotations_sha256)
among data/test_file.json, the option variants custom/subsets/options_*.json (custom/option_variants.py)
and the annotation files of the mask sets (custom/punctum_masks.py; video_id = qa_id, rest unchanged).
writes <folder>/ours/output.jsonl and <folder>/ours/results.json (+ the evaluation text on stdout).
"""
from __future__ import annotations

import hashlib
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
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    candidates = [REPO / "data" / "test_file.json", *sorted((REPO / "custom" / "subsets").glob("options_*.json")),
                  *sorted(Path("/nfs/data_lambda/enegrini/tmp/punctum_masked").glob("*/annotations.json"))]
    match = [c for c in candidates if hashlib.sha256(c.read_bytes()).hexdigest() == settings["annotations_sha256"]]
    if not match:
        sys.exit(f"no annotation file with the run's sha256 among {[str(c) for c in candidates]}")
    annotation = str(match[0])
    if "punctum_masked" in annotation:
        # mask sets: same questions, GT and options; only video_id (= qa_id, one file per question)
        # differs, and our scorer reads video_id for the video lengths: score on the original file
        annotation = str(REPO / "data" / "test_file.json")
    print(f"annotations: {annotation}", flush=True)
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
                    "--out", str(out / "results.json"), "--annotation", annotation], check=True, cwd=REPO)


if __name__ == "__main__":
    main()
