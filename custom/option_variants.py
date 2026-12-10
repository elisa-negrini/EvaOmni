#!/usr/bin/env python3
"""Option-format variants of data/test_file.json, to test a model's preference for some letters
(PunctumOmni was trained on 4-option questions and answers A-D far more often than E-H).

  four      4 options: the correct one + 3 distractors drawn among the others, the correct one at a
            uniformly drawn position A-D (both drawn with a seed from qa_id, so the file is the same
            at every run). Distractors keep their relative order. Chance = 25%.
  reversed  the same options in reverse order, relabelled A.. (8 options: A<->H, B<->G, ...).
            Same difficulty as the original; only the positions change.

Only "options" and "answer" change; every other field (evidence, level, ...) is kept. Options are
split on the lines that start with a label "X. ", so options written over several lines stay whole
(qa 649). Writes custom/subsets/options_<variant>.json (a full annotation file, 1027 questions).

Usage: python custom/option_variants.py
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LABEL = re.compile(r"^([A-Z])\.\s+", re.M)


def split_options(text: str) -> list[tuple[str, str]]:
    """[(letter, option text without its label)], multi-line options kept whole."""
    starts = list(LABEL.finditer(text))
    return [(m.group(1), text[m.end():(starts[i + 1].start() if i + 1 < len(starts) else len(text))].rstrip("\n"))
            for i, m in enumerate(starts)]


def relabel(texts: list[str]) -> str:
    return "\n".join(f"{chr(65 + i)}. {t}" for i, t in enumerate(texts))


def four(rec: dict) -> dict:
    opts = split_options(rec["options"])
    letters = [l for l, _ in opts]
    assert letters == [chr(65 + i) for i in range(len(opts))], rec["qa_id"]
    texts = dict(opts)
    rng = random.Random(f"four-{rec['qa_id']}")
    others = [l for l in letters if l != rec["answer"]]
    keep = sorted(rng.sample(others, 3))
    pos = rng.randrange(4)
    order = keep[:pos] + [rec["answer"]] + keep[pos:]
    return {**rec, "options": relabel([texts[l] for l in order]), "answer": chr(65 + pos)}


def reversed_(rec: dict) -> dict:
    opts = split_options(rec["options"])
    letters = [l for l, _ in opts]
    assert letters == [chr(65 + i) for i in range(len(opts))], rec["qa_id"]
    texts = [t for _, t in opts][::-1]
    new = len(opts) - 1 - letters.index(rec["answer"])
    return {**rec, "options": relabel(texts), "answer": chr(65 + new)}


def main():
    data = json.loads((REPO / "data" / "test_file.json").read_text(encoding="utf-8"))
    for name, fn in (("four", four), ("reversed", reversed_)):
        out = [fn(r) for r in data]
        dest = REPO / "custom" / "subsets" / f"options_{name}.json"
        dest.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        pos = {}
        for r in out:
            pos[r["answer"]] = pos.get(r["answer"], 0) + 1
        print(f"{dest.relative_to(REPO)}: {len(out)} questions, correct letter {dict(sorted(pos.items()))}")


if __name__ == "__main__":
    main()
