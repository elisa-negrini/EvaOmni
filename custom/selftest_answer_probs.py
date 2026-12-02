#!/usr/bin/env python3
"""Self-test for custom/answer_probs.py, on CPU, with the real Qwen3-Omni tokenizer.

  (a) every option letter A-I is a single token
  (b) on the raw outputs of existing runs (free and --constrained json): the answer
      position is found, the token there is the answer letter, and chat template +
      answer_prefix re-tokenises to exactly template tokens + the generated prefix tokens
  (c) other layouts: compact JSON, evidence-first JSON, no answer field
  (d) generation_block / reference_prefix / forced_block / renormalise on synthetic logprobs

Usage: python custom/selftest_answer_probs.py      (exit code != 0 on failure)
Needs the tokenizer in the Hugging Face cache (HF_HOME as in run_qwen_omni.py).
"""
from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path

CUSTOM = Path(__file__).resolve().parent
sys.path.insert(0, str(CUSTOM))
os.environ.setdefault("HF_HOME", str(CUSTOM.parents[1] / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import answer_probs as ap  # noqa: E402
from runinfo import load_outputs  # noqa: E402

MODEL_ID = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
MODEL_REVISION = "26291f793822fb6be9555850f06dfe95f2d7e695"
RUNS = ["qwen3omni_av_greedy_maxtok-2048", "qwen3omni_av_greedy-json_full"]
failures: list[str] = []


def check(cond: bool, msg: str):
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def main():
    from transformers import Qwen3OmniMoeProcessor  # what the worker uses
    processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tok = processor.tokenizer
    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
    decode_one = lambda t: tok.decode([t], skip_special_tokens=False)  # noqa: E731
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    template = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "Question?"}]}],
        tokenize=False, add_generation_prompt=True)
    t_ids = enc(template)

    print("\n(a) letters are single tokens")
    ids = ap.letter_token_ids(tok, list("ABCDEFGHI"))
    check(ids == {L: 32 + i for i, L in enumerate("ABCDEFGHI")}, f"letter ids {ids}")

    print("\n(b) raw outputs of existing runs")
    for run in RUNS:
        outs = load_outputs(CUSTOM / "output" / run)
        if not outs:
            print(f"  (skip: {run} not found)")
            continue
        n = found = letter_ok = retok_ok = 0
        bad = []
        for qa, r in outs.items():
            raw = r.get("raw_response")
            if r.get("status") != "ok" or not raw:
                continue
            n += 1
            gen = enc(raw)  # stands in for the generated token ids
            i = ap.locate_answer(gen, decode)
            m = ap.ANSWER_FIELD_RE.search(raw)
            if i is None:
                if m:
                    bad.append(qa)
                continue
            found += 1
            letter_ok += bool(re.fullmatch(r"[A-I]", decode_one(gen[i])))
            prefix = decode(gen[:i])
            retok_ok += enc(template + prefix) == t_ids + gen[:i]
        check(n > 0 and found == n, f"{run}: answer position found in {found}/{n} outputs"
              + (f" (missing although the field exists: {bad[:5]})" if bad else ""))
        check(letter_ok == found, f"{run}: token at the position is a letter in {letter_ok}/{found}")
        check(retok_ok == found, f"{run}: template + answer_prefix re-tokenises exactly in {retok_ok}/{found}")

    print("\n(c) other layouts")
    cases = {
        "compact": ('{"answer": "C", "visual_evidence": [], "audio_evidence": []}', "C"),
        "evidence first": ('{\n  "visual_evidence": [\n    {"time": "[00:10,00:20]"}\n  ],\n  "audio_evidence": '
                           '[\n    {"time": "[00:10,00:20]"}\n  ],\n  "answer": "F"\n}', "F"),
        "no space": ('{"answer":"B"}', "B"),
    }
    for name, (text, letter) in cases.items():
        gen = enc(text)
        i = ap.locate_answer(gen, decode)
        check(i is not None and decode_one(gen[i]) == letter, f"{name}: letter {letter} located")
    check(ap.locate_answer(enc("The answer is B."), decode) is None, "no JSON field -> None")

    print("\n(d) blocks on synthetic logprobs")
    letters = ap.letter_token_ids(tok, list("ABCDEFGH"))
    text = '```json\n{\n  "answer": "D",\n  "visual_evidence": []\n}\n```'
    gen = enc(text)
    i = ap.locate_answer(gen, decode)
    lp_pos = {letters["D"]: math.log(0.6), letters["A"]: math.log(0.2), letters["B"]: math.log(0.1),
              9999: math.log(0.05)}  # C, E, F, G, H missing; one non-letter token
    lps = [{t: 0.0} for t in gen]
    lps[i] = lp_pos
    blk = ap.generation_block(gen, lps, decode, decode_one, letters)
    check(blk["found"] and blk["chosen"] == "D" and blk["chosen_is_letter"], "generation_block: chosen D")
    check(math.isclose(blk["letter_mass"], 0.9, abs_tol=1e-6), f"letter mass 0.9 ({blk['letter_mass']})")
    check(blk["missing_letters"] == list("CEFGH"), f"missing letters {blk['missing_letters']}")
    check(blk["answer_prefix"].endswith('"answer": "'), "answer_prefix ends with the field opening")
    p = ap.renormalise(blk["letters"])
    check(math.isclose(p["D"], 0.6 / 0.9) and p["C"] == 0.0 and math.isclose(sum(p.values()), 1.0),
          "renormalise over the letters (missing -> 0)")
    check(ap.generation_block(gen, None, decode, decode_one, letters)["found"] is False, "no logprobs -> not found")

    ref = {"status": "ok", "answer_logprobs": blk, "raw_response": text}
    info = ap.reference_prefix(ref, list("ABCDEFGH"))
    check(info["ok"] and info["source"] == "answer_logprobs" and info["reference_answer"] == "D",
          "reference_prefix from answer_logprobs")
    info_raw = ap.reference_prefix({"status": "ok", "raw_response": text}, list("ABCDEFGH"))
    check(info_raw["ok"] and info_raw["source"] == "raw_response" and info_raw["prefix"] == blk["answer_prefix"],
          "reference_prefix from raw text = same prefix")
    check(not ap.reference_prefix({"status": "error"}, list("ABCD"))["ok"], "failed reference -> not ok")
    check(not ap.reference_prefix({"status": "ok", "raw_response": '{"answer": "Z"}'}, list("ABCD"))["ok"],
          "non-option reference letter -> not ok")
    check(not ap.reference_prefix({"status": "ok", "raw_response": "B"}, list("ABCD"))["ok"],
          "no answer field -> not ok")

    prompt_ids = t_ids + blk["answer_prefix_token_ids"]
    fb = ap.forced_block(info, prompt_ids, lp_pos, letters, decode_one)
    check(fb["found"] and fb["prefix_tokens_match"] is True and fb["reference_answer"] == "D",
          "forced_block: prefix tokens match")
    fb2 = ap.forced_block(info, t_ids + [1, 2, 3], lp_pos, letters, decode_one)
    check(fb2["prefix_tokens_match"] is False, "forced_block: mismatching tail detected")
    check(ap.forced_block(info_raw, prompt_ids, lp_pos, letters, decode_one)["prefix_tokens_match"] is None,
          "forced_block: no reference token ids -> match unknown (None)")
    check(math.isclose(ap.clipped_logit(1.0), math.log((1 - 1e-4) / 1e-4)), "logit clipped at 1 - 1e-4")
    check(math.isclose(ap.clipped_logit(0.5), 0.0, abs_tol=1e-12), "logit(0.5) = 0")

    print(f"\n{'ALL PASSED' if not failures else f'{len(failures)} FAILURE(S)'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
