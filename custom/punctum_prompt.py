"""PunctumOmni's EVA-Omni prompt and answer format, for our pipeline (run_qwen_omni.py --prompt-style
punctum) and our scorer (score.py converts the answers of such runs).

AV_PROMPT is copied verbatim (generated, not retyped) from github.com/abdurad/PunctumOmni, commit
8b74e280d37709f1431e0fd60b494f33909d45ae, evaluation/benchmarks/common.py (sha256 of the string below:
6a18ce3c9762821d847aa85c7efef4066f708ef843420534c1eb7732c5dbb985). Their build_av_prompt fills it with question, options ('\n'-joined, as in
test_file.json) and last_letter (the last option letter). Their Qwen3 path adds no system message.

Answer format: two lines, "Evidence: [MM:SS - MM:SS]" and "Answer: X". convert() rewrites it as the
JSON our prompt asks for, with the same interval(s) in both lists (their scorer applies the one interval
to both modalities):
    {"answer": "X", "visual_evidence": [{"time": "[mm:ss,mm:ss]"}], "audio_evidence": [same]}
AV_PROMPT_TWO (--prompt-style punctum2, run P1) is AV_PROMPT with the evidence line split into
"Audio evidence: [MM:SS - MM:SS]" and "Visual evidence: [MM:SS - MM:SS]" (built by exact, asserted
replacements in _two_lines(); every other character unchanged); convert_two() reads the two lines
into the two lists. Purpose: one interval vs two with the same wording.
Differences from their scorer, both deliberate (our rules): every interval found is kept (theirs: a
response with two intervals is invalid, answer included), and the letter is read even without a valid
interval (theirs: invalid).
"""
from __future__ import annotations

import json
import re

PROMPT_KEY = "punctum_av"
AV_PROMPT_SHA256 = "6a18ce3c9762821d847aa85c7efef4066f708ef843420534c1eb7732c5dbb985"
AV_PROMPT = '\n            You must answer the multiple-choice question using the video and audio.\n\n            QUESTION:\n            {question}\n\n            OPTIONS:\n            {options}\n\n            STRICT OUTPUT RULES:\n            - Your response MUST contain exactly 2 lines.\n            - Line 1 MUST be exactly in this format:\n            Evidence: [MM:SS - MM:SS]\n            - Line 2 MUST be exactly in this format:\n            Answer: X\n            - X MUST be exactly one uppercase letter from A to {last_letter}.\n            - Use square brackets [ ] around the timestamps.\n            - Use the exact separator " - " between the timestamps.\n            - Do NOT use parentheses ( ).\n            - Do NOT use quotation marks.\n            - Do NOT write anything before "Evidence:".\n            - Do NOT write anything after the answer letter.\n            - Do NOT provide explanations.\n            - Do NOT provide multiple evidence timestamps.\n            - Do NOT provide multiple answers.\n            - Do NOT add markdown, bullets, or extra whitespace.\n\n            Your entire response MUST match this exact pattern:\n\n            Evidence: [MM:SS - MM:SS]\n            Answer: X\n\n            For example, if the evidence is from 00:00 to 01:49 and the correct answer is A, your response MUST be:\n\n            Evidence: [00:00 - 01:49]\n            Answer: A\n\n            Now answer the question.\n            '

INTERVAL = re.compile(r"(\d+):([0-5]\d)\s*[-–—,]\s*(\d+):([0-5]\d)")
ANSWER = re.compile(r"^\s*Answer\s*:\s*([A-H])\b", re.M | re.I)


def convert(raw: str) -> str:
    """Their two-line answer -> our JSON answer (see the module docstring)."""
    times = [f"[{int(a):02d}:{b},{int(c):02d}:{d}]" for a, b, c, d in INTERVAL.findall(raw)]
    letters = ANSWER.findall(raw)
    obj = {}
    if letters:
        obj["answer"] = letters[-1].upper()
    obj["visual_evidence"] = [{"time": t} for t in times]
    obj["audio_evidence"] = [{"time": t} for t in times]
    return json.dumps(obj, ensure_ascii=False)


PROMPT_KEY_TWO = "punctum_av_two"
_I = "\n            "  # the template's line indent


def _two_lines(t: str) -> str:
    reps = [
        ("- Your response MUST contain exactly 2 lines.", "- Your response MUST contain exactly 3 lines."),
        ("- Line 1 MUST be exactly in this format:" + _I + "Evidence: [MM:SS - MM:SS]" + _I
         + "- Line 2 MUST be exactly in this format:" + _I + "Answer: X",
         "- Line 1 MUST be exactly in this format:" + _I + "Audio evidence: [MM:SS - MM:SS]" + _I
         + "- Line 2 MUST be exactly in this format:" + _I + "Visual evidence: [MM:SS - MM:SS]" + _I
         + "- Line 3 MUST be exactly in this format:" + _I + "Answer: X"),
        ('- Do NOT write anything before "Evidence:".', '- Do NOT write anything before "Audio evidence:".'),
        ("- Do NOT provide multiple evidence timestamps.", "- Do NOT provide more than one timestamp per evidence line."),
        ("Your entire response MUST match this exact pattern:\n" + _I + "Evidence: [MM:SS - MM:SS]" + _I + "Answer: X",
         "Your entire response MUST match this exact pattern:\n" + _I + "Audio evidence: [MM:SS - MM:SS]" + _I
         + "Visual evidence: [MM:SS - MM:SS]" + _I + "Answer: X"),
        ("if the evidence is from 00:00 to 01:49 and the correct answer is A",
         "if the audio evidence is from 00:00 to 01:49, the visual evidence is from 00:10 to 01:30 and the correct answer is A"),
        ("Evidence: [00:00 - 01:49]" + _I + "Answer: A",
         "Audio evidence: [00:00 - 01:49]" + _I + "Visual evidence: [00:10 - 01:30]" + _I + "Answer: A"),
    ]
    for a, b in reps:
        if t.count(a) != 1:
            raise AssertionError(f"punctum_prompt._two_lines: {a!r} not found exactly once")
        t = t.replace(a, b)
    return t


AV_PROMPT_TWO = _two_lines(AV_PROMPT)
_LINE = {k: re.compile(rf"^\s*{k}\s+evidence\s*:(.*)$", re.M | re.I) for k in ("Audio", "Visual")}


def convert_two(raw: str) -> str:
    """P1's three-line answer -> our JSON answer (each evidence line to its own list)."""
    obj = {}
    letters = ANSWER.findall(raw)
    if letters:
        obj["answer"] = letters[-1].upper()
    for k, field in (("Visual", "visual_evidence"), ("Audio", "audio_evidence")):
        times = []
        for line in _LINE[k].findall(raw):
            times += [f"[{int(a):02d}:{b},{int(c):02d}:{d}]" for a, b, c, d in INTERVAL.findall(line)]
        obj[field] = [{"time": t} for t in times]
    return json.dumps(obj, ensure_ascii=False)


def convert_joint(raw: str) -> str:
    """Run P2 (--field-order e-ans: one "evidence" list, then the answer) -> our JSON with that list in
    both the audio and the visual list. Unparsable JSON is returned unchanged (scored as usual)."""
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw
    if not isinstance(obj, dict) or "evidence" not in obj:
        return raw
    ev = obj.pop("evidence")
    obj["visual_evidence"] = ev
    obj["audio_evidence"] = ev
    return json.dumps(obj, ensure_ascii=False)
