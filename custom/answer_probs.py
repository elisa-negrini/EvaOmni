"""Probability of the answer letter (run_qwen_omni.py --answer-logprobs / --forced-answer-from).

Pure functions (no vLLM, no GPU): custom/selftest_answer_probs.py tests them with the
real tokenizer.

Where the probability is read
  The output schema of every EvaOmni prompt has a field  "answer": "<letter>".  The
  letter is ONE token in the Qwen3-Omni tokenizer ('A'..'I' = ids 32..40) and the
  token before it is ' "' (checked 2026-12-01), so "the answer position" is the first
  generated token whose preceding text ends with  "answer"<spaces>:<spaces>"  .
  At that position vLLM returns the top-k log-probabilities (k = 20, the maximum of
  vLLM 0.17.1); we keep those of the question's option letters.

  vLLM's logprobs_mode is the default "raw_logprobs": log-softmax of the logits BEFORE
  temperature and penalties. With --constrained json, however, the grammar mask is
  applied to the logits before that (vLLM 0.17.1 V1: gpu_model_runner applies the
  structured-output bitmask before calling the sampler; checked 2026-12-01): at the
  answer position only the tokens the schema allows keep a finite log-probability, so
  letter_mass = 1 by construction there. The probabilities renormalised over the
  letters are the same with or without the mask (the mask only removes tokens that the
  renormalisation drops anyway) PROVIDED every letter is among the returned tokens: in
  the unconstrained generation only the top-20 are returned, and a letter outside them
  counts 0 (bounded by the 20th token's probability; counted in missing_letters).
  The forced readout never uses the grammar and returns the WHOLE vocabulary
  (logprobs=-1, LLM(max_logprobs=-1), which only lifts vLLM's validation cap), so no
  letter is ever missing there.

Two readouts
  answer_logprobs  during the normal generation: p(letters | this run's input), at the
                   position where the model wrote its own answer.
  forced_answer    a separate 1-token request whose prompt is this run's prompt + the
                   REFERENCE run's own output up to the answer position ("answer_prefix"):
                   p(letters | this run's input, the reference's text before the letter).
                   Used to measure how much the probability of the reference answer
                   changes when the input changes (masking; ReGAP of Yan et al.).

Renormalisation over the question's letters is done at scoring time (custom/score.py):
the records keep the raw log-probabilities (null = letter not in the top-k).
"""
from __future__ import annotations

import math
import re

TOP_K = 20  # generation: vLLM 0.17.1 max_logprobs default (ModelConfig.max_logprobs = 20)
FORCED_LOGPROBS = -1  # forced readout (1 token): the whole vocabulary
ANSWER_FIELD_END_RE = re.compile(r'"answer"\s*:\s*"$')
ANSWER_FIELD_RE = re.compile(r'"answer"\s*:\s*"')
P_CLIP = 1e-4  # Yan et al., App. A: probabilities clipped at 1e-4 from 0 and 1 before the logit


def letter_token_ids(tokenizer, letters: list[str]) -> dict[str, int]:
    """{'A': 32, ...}; every letter must be exactly one token."""
    out = {}
    for letter in letters:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"option letter {letter!r} is not a single token: {ids}")
        out[letter] = ids[0]
    return out


def locate_answer(token_ids: list[int], decode) -> int | None:
    """Index of the first generated token that follows  "answer": "  , or None.

    decode(ids) -> text. Finds the end of the first field opening in the whole text,
    then (binary search on the decoded length of the prefixes) the token that starts
    there. The position must fall on a token boundary (it does for Qwen3-Omni: ' "' is
    its own token); otherwise, or if nothing follows the opening, None."""
    token_ids = list(token_ids)
    text = decode(token_ids)
    m = ANSWER_FIELD_RE.search(text)
    if not m:
        return None
    target = m.end()
    lo, hi = 0, len(token_ids)
    while lo < hi:  # smallest i whose decoded prefix reaches the end of the opening
        mid = (lo + hi) // 2
        if len(decode(token_ids[:mid])) >= target:
            hi = mid
        else:
            lo = mid + 1
    if lo >= len(token_ids) or decode(token_ids[:lo]) != text[:target]:
        return None
    return lo


def _top(lp: dict[int, float], decode_one, k: int = 5) -> list:
    return [[decode_one(t), round(v, 4)] for t, v in sorted(lp.items(), key=lambda kv: -kv[1])[:k]]


def letters_block(lp: dict[int, float], letter_ids: dict[str, int], decode_one) -> dict:
    """Log-probabilities of the letters at one position (None = not in the top-k),
    their total probability mass and the 5 most likely tokens (diagnostic)."""
    letters = {L: (lp[t] if t in lp else None) for L, t in letter_ids.items()}  # full precision
    mass = math.fsum(math.exp(v) for v in letters.values() if v is not None)
    return {"letters": letters, "letter_mass": mass,
            "missing_letters": [L for L, v in letters.items() if v is None],
            "top5": _top(lp, decode_one)}


def generation_block(token_ids: list[int], logprobs: list[dict[int, float]] | None, decode, decode_one,
                     letter_ids: dict[str, int]) -> dict:
    """output.answer_logprobs of a generated answer.

    token_ids: generated token ids; logprobs: one {token_id: logprob} per generated
    token (vLLM's CompletionOutput.logprobs converted to floats)."""
    if not logprobs:
        return {"found": False, "reason": "no logprobs returned"}
    i = locate_answer(token_ids, decode)
    if i is None:
        return {"found": False, "reason": 'no \'"answer": "\' field at a token boundary'}
    if i >= len(logprobs):
        return {"found": False, "reason": "answer position beyond the returned logprobs"}
    chosen = decode_one(token_ids[i])
    block = {"found": True, "token_index": i, "chosen": chosen,
             "chosen_is_letter": token_ids[i] in letter_ids.values(),
             "answer_prefix": decode(token_ids[:i]), "answer_prefix_token_ids": list(token_ids[:i])}
    block.update(letters_block(logprobs[i], letter_ids, decode_one))
    return block


def reference_prefix(ref: dict | None, letters: list[str]) -> dict:
    """What the forced readout needs from the reference run's (flattened) record:
    the text before the answer letter and the reference answer letter.

    Preferred source: the reference's answer_logprobs (exact generated tokens).
    Fallback (reference run made without --answer-logprobs): the raw text up to the
    end of the first  "answer": "  ; the reference letter is the next character."""
    if not ref or ref.get("status") != "ok":
        return {"ok": False, "reason": "no successful answer in the reference run"}
    alp = ref.get("answer_logprobs")
    if isinstance(alp, dict) and alp.get("found"):
        letter = alp["chosen"].strip()
        if letter not in letters:
            return {"ok": False, "reason": f"reference answer token {alp['chosen']!r} is not an option letter"}
        return {"ok": True, "source": "answer_logprobs", "prefix": alp["answer_prefix"],
                "prefix_token_ids": alp.get("answer_prefix_token_ids"), "reference_answer": letter,
                "reference_letters": alp.get("letters"), "reference_letter_mass": alp.get("letter_mass")}
    raw = ref.get("raw_response") or ""
    m = ANSWER_FIELD_RE.search(raw)
    if not m:
        return {"ok": False, "reason": 'no \'"answer": "\' field in the reference output'}
    letter = raw[m.end():m.end() + 1]
    if letter not in letters:
        return {"ok": False, "reason": f"reference answer {raw[m.end():m.end() + 10]!r} is not an option letter"}
    return {"ok": True, "source": "raw_response", "prefix": raw[:m.end()], "prefix_token_ids": None,
            "reference_answer": letter, "reference_letters": None, "reference_letter_mass": None}


def forced_block(ref_info: dict, prompt_token_ids: list[int], lp: dict[int, float] | None,
                 letter_ids: dict[str, int], decode_one) -> dict:
    """output.forced_answer of the 1-token forced request."""
    block = {"reference_answer": ref_info["reference_answer"], "prefix_source": ref_info["source"],
             "reference_letters": ref_info.get("reference_letters"),
             "reference_letter_mass": ref_info.get("reference_letter_mass")}
    ids = ref_info.get("prefix_token_ids")
    # The forced prompt is text (chat template + prefix) re-tokenised by vLLM: check that
    # its last tokens are exactly the tokens the reference generated.
    block["prefix_tokens_match"] = (list(prompt_token_ids[-len(ids):]) == list(ids)) if ids else None
    if lp is None:
        block.update(found=False, reason="no logprobs returned")
        return block
    block["found"] = True
    block.update(letters_block(lp, letter_ids, decode_one))
    return block


# ---------------------------------------------------------------- scoring helpers
def renormalise(letters: dict[str, float | None]) -> dict[str, float] | None:
    """Probabilities over the option letters, summing to 1. A letter outside the
    top-k gets 0 (its true probability is below the k-th token's)."""
    probs = {L: (math.exp(v) if v is not None else 0.0) for L, v in letters.items()}
    total = math.fsum(probs.values())
    if total <= 0:
        return None
    return {L: p / total for L, p in probs.items()}


def clipped_logit(p: float) -> float:
    p = min(max(p, P_CLIP), 1 - P_CLIP)
    return math.log(p / (1 - p))
