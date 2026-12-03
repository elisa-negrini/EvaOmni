"""Masking of the model's OWN predicted evidence, audio and video together
(--pred-mask, custom/slurm/pmask.sbatch; custom/NOTE.md "Masking the predicted intervals").

For one question, the intervals that a reference run predicted (its audio_evidence
and visual_evidence) are masked in the same request, each in its own stream:

  target "evidence"  audio replaced on the predicted AUDIO intervals +/- pad,
                     frames replaced on the predicted VISUAL intervals +/- pad
                     (frame k hit if start - pad <= t_k < end + pad, widened to
                     whole frame pairs, as custom/video_mask.py). Outside its own
                     intervals each stream is untouched: audio plays normally under
                     a masked visual interval unless the audio prediction covers it;
  target "random"    placebo: the same segments (same number, same lengths, per
                     stream), moved by ONE random shift common to audio and video,
                     so the audio-video layout of the prediction is kept (twins stay
                     twins, separated intervals stay separated by the same gap). The
                     shift is a whole number of frame pairs; a valid shift keeps every
                     segment inside the video and away from the excluded zone =
                     predicted audio U predicted visual U GT audio U GT visual, all
                     +/- pad (in pair units for the frames, in samples for the audio).
                     Shifts are drawn uniformly among the valid ones, seed from
                     (qa_id, --pred-mask-seed). If no shift is valid: each stream is
                     placed on its own (same lengths, uniform positions outside the
                     excluded zone and non-overlapping), flagged placebo_fallback; if
                     even that does not fit, nothing is masked (control_infeasible).

  fill "silence-black"  audio zeros (custom/audio_mask.apply_mask, 10 ms fades) +
                        black frames (custom/video_mask.apply_mask);
  fill "noise-noise"    white Gaussian noise with the RMS of the whole original track +
                        Gaussian frames with the per-channel mean/std of the whole
                        original video (same generators as the GT masking runs).

The predicted intervals are read from the reference run's evaluation/results.json,
parser diag_no_brackets (the most tolerant one, as the INTERVALS measures of
custom/score.py: where the model points does not depend on the brackets). A
question with no predicted interval (failed answer, loop cut by max_tokens,
empty lists) is left unmasked and flagged no_pred_intervals.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

import audio_mask
import video_mask

SR = audio_mask.SR
PAIR = video_mask.PAIR
SEED = 20261202     # fixed: placebo positions depend only on (qa_id, k), noise only on qa_id
TARGETS = ("evidence", "random")
FILLS = {"silence-black": ("silence", "black"), "noise-noise": ("noise", "noise")}
PARSER = "diag_no_brackets"
REF_COPY = "pred_mask_reference.json"   # frozen predicted intervals, in the run folder


def _seed(qa_id, what: str) -> int:
    return int(hashlib.sha256(f"{SEED}-pred-{qa_id}-{what}".encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------ reference predictions
def extract_reference(results: dict) -> dict:
    """{qa_id (str): {"audio": [[s, e]], "visual": [[s, e]], "status", "loop"}} from a
    results.json (custom/score.py). Lists are empty when nothing could be parsed."""
    out = {}
    for q in results["questions"]:
        p = (q.get("pred") or {}).get(PARSER) or {}
        iv = ((q.get("intervals") or {}).get("pred") or {})
        out[str(q["qa_id"])] = {"audio": [list(map(float, x)) for x in (p.get("audio") or [])],
                                "visual": [list(map(float, x)) for x in (p.get("visual") or [])],
                                "status": q.get("status"), "loop": bool(iv.get("loop"))}
    return out


def reference_bytes(run_dir: Path) -> bytes:
    """Canonical JSON of the predicted intervals of a run (what gets frozen and hashed)."""
    results = json.loads((run_dir / "evaluation" / "results.json").read_text(encoding="utf-8"))
    return json.dumps(extract_reference(results), sort_keys=True, indent=0).encode()


# ------------------------------------------------------------------ segments
def _clip_sorted(intervals) -> list[tuple[float, float]]:
    return [(min(s, e), max(s, e)) for s, e in intervals]


def audio_segments(intervals, n_samples: int, pad: float) -> list[tuple[int, int]]:
    """Intervals (s) -> sample ranges [a, b): +/- pad, clipped to the track, merged."""
    segs = []
    for s, e in _clip_sorted(intervals):
        a = max(0, round((s - pad) * SR))
        b = min(n_samples, round((e + pad) * SR))
        if b > a:
            segs.append((a, b))
    return audio_mask._merge(segs)


def video_pairs(intervals, times: list[float], pad: float) -> list[tuple[int, int]]:
    """Intervals (s) -> pair ranges [ga, gb): frames with s - pad <= t_k < e + pad,
    widened to whole pairs, merged (same rule as video_mask.evidence_pairs)."""
    n_pairs = len(times) // PAIR
    segs = []
    for s, e in _clip_sorted(intervals):
        hit = [k for k, tk in enumerate(times[:n_pairs * PAIR]) if s - pad <= tk < e + pad]
        if hit:
            segs.append((hit[0] // PAIR, hit[-1] // PAIR + 1))
    return audio_mask._merge(segs)


def gt_intervals(rec: dict) -> list[tuple[float, float]]:
    return [audio_mask.parse_time(e["time"]) for m in ("audio", "visual") for e in rec["evidence"][m]]


def _overlaps(segs, excluded) -> bool:
    return any(a < eb and ea < b for a, b in segs for ea, eb in excluded)


def _place_independent(lengths: list[int], excluded: list[tuple[int, int]], n: int,
                       rng: random.Random) -> list[tuple[int, int]] | None:
    """Segments of these lengths at uniform positions in [0, n), outside `excluded`
    and non-overlapping (longest first; same scheme as audio_mask.random_segments,
    with the exclusion zone given separately)."""
    placed: list[tuple[int, int]] = []
    for length in sorted(lengths, reverse=True):
        free, pos = [], 0
        for a, b in audio_mask._merge(list(excluded) + placed):
            if a > pos:
                free.append((pos, a))
            pos = max(pos, b)
        if pos < n:
            free.append((pos, n))
        starts = [(a, b - length) for a, b in free if b - a >= length]
        total = sum(e - s + 1 for s, e in starts)
        if total == 0:
            return None
        u = rng.randrange(total)
        for s, e in starts:
            if u <= e - s:
                placed.append((s + u, s + u + length))
                break
            u -= e - s + 1
    return sorted(placed)


def placebo(a_segs, v_pairs, a_excl, v_excl, n_samples: int, n_pairs: int, pair_s: float,
            rng: random.Random) -> tuple[list, list, dict]:
    """(audio segments, video pairs, info) of the placebo. One shift of m pairs moves the
    frames by m pairs and the audio by round(m * pair_s * SR) samples."""
    def shifted(m):
        da = round(m * pair_s * SR)
        return [(a + da, b + da) for a, b in a_segs], [(a + m, b + m) for a, b in v_pairs]

    valid = []
    for m in range(-n_pairs, n_pairs + 1):
        if m == 0:
            continue
        sa, sv = shifted(m)
        if any(a < 0 or b > n_samples for a, b in sa) or any(a < 0 or b > n_pairs for a, b in sv):
            continue
        if _overlaps(sa, a_excl) or _overlaps(sv, v_excl):
            continue
        valid.append(m)
    info = {"n_valid_shifts": len(valid)}
    if valid:
        m = rng.choice(valid)
        sa, sv = shifted(m)
        info.update(shift_pairs=m, shift_s=round(m * pair_s, 3), placebo_fallback=False, control_infeasible=False)
        return sa, sv, info
    sa = _place_independent([b - a for a, b in a_segs], a_excl, n_samples, rng) if a_segs else []
    sv = _place_independent([b - a for a, b in v_pairs], v_excl, n_pairs, rng) if v_pairs else []
    if sa is None or sv is None:
        info.update(placebo_fallback=True, control_infeasible=True)
        return [], [], info
    info.update(placebo_fallback=True, control_infeasible=False)
    return sa, sv, info


# ------------------------------------------------------------------ per question
def mask_for_question(rec: dict, pred: dict | None, wav: np.ndarray, frames, times: list[float],
                      target: str, fill: str, pad: float, k: int = 1):
    """(masked copy of wav, masked copy of frames, info for output.jsonl). Inputs are never
    modified. pred = the reference's entry for this question (extract_reference)."""
    if len(times) != frames.shape[0]:
        raise ValueError(f"{len(times)} frame timestamps for {frames.shape[0]} frames")
    a_fill, v_fill = FILLS[fill]
    sec = lambda x: round(x / SR, 3)  # noqa: E731
    pred = pred or {"audio": [], "visual": [], "status": None, "loop": False}
    n_samples, n_pairs = len(wav), frames.shape[0] // PAIR
    info: dict = {"target": target, "fill": fill,
                  "reference": {"audio_s": pred["audio"], "visual_s": pred["visual"],
                                "status": pred["status"], "loop": pred["loop"]}}
    a_segs = audio_segments(pred["audio"], n_samples, pad)
    v_pairs = video_pairs(pred["visual"], times, pad)
    info["no_pred_intervals"] = not pred["audio"] and not pred["visual"]
    if target == "random":
        info["seed_k"] = k
        if a_segs or v_pairs:
            zone = [*pred["audio"], *pred["visual"], *gt_intervals(rec)]
            a_excl = audio_segments(zone, n_samples, pad)
            v_excl = video_pairs(zone, times, pad)
            pair_s = (times[-1] - times[0]) / (len(times) - 1) * PAIR if len(times) > 1 else float(PAIR)
            info["evidence_audio_s"] = [[sec(a), sec(b)] for a, b in a_segs]
            info["evidence_video_frames"] = [[a * PAIR, b * PAIR] for a, b in v_pairs]
            a_segs, v_pairs, pinfo = placebo(a_segs, v_pairs, a_excl, v_excl, n_samples, n_pairs, pair_s,
                                             random.Random(_seed(rec["qa_id"], f"k{k}-positions")))
            info["placebo"] = pinfo
    v_segs = [(a * PAIR, b * PAIR) for a, b in v_pairs]

    noise_rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))) if a_fill == "noise" and a_segs else 0.0
    out_wav = audio_mask.apply_mask(wav, a_segs, a_fill, noise_rms, _seed(rec["qa_id"], "audio-noise")) \
        if a_segs else wav
    mean = std = None
    if v_fill == "noise" and v_segs:
        mean, std = video_mask.video_stats(frames)
    out_frames = video_mask.apply_mask(frames, v_segs, v_fill, mean, std, _seed(rec["qa_id"], "video-noise")) \
        if v_segs else frames

    info["audio"] = {"segments_s": [[sec(a), sec(b)] for a, b in a_segs],
                     "masked_seconds": sec(sum(b - a for a, b in a_segs)),
                     **({"noise_rms": round(noise_rms, 6)} if a_fill == "noise" and a_segs else {}),
                     "audio_sha256": audio_mask.waveform_sha256(out_wav)}
    info["video"] = {"segments_frames": [list(s) for s in v_segs],
                     "segments_s": [[round(times[a], 3), round(times[b - 1], 3)] for a, b in v_segs],
                     "masked_frames": sum(b - a for a, b in v_segs),
                     "masked_fraction": round(sum(b - a for a, b in v_segs) / frames.shape[0], 4),
                     **({"noise_mean": mean, "noise_std": std} if mean is not None else {}),
                     "frames_sha256": video_mask.frames_sha256(out_frames)}
    return out_wav, out_frames, info


def settings_entry(target: str, fill: str, pad: float, k: int, reference_run: str, ref_bytes: bytes) -> dict:
    """What goes into [settings] of info.txt."""
    a_fill, v_fill = FILLS[fill]
    entry = {
        "target": target,
        "fill": fill,
        "pad_s": pad,
        "seed": SEED,
        "reference_run": reference_run,
        "reference_parser": f"evaluation/results.json, pred.{PARSER} (most tolerant parser)",
        "reference_sha256": hashlib.sha256(ref_bytes).hexdigest(),
        "reference_frozen_copy": f"{REF_COPY} in this run folder (read by the workers and on --resume)",
        "where": ("custom/pred_mask.py, on per-question copies of the 16 kHz waveform and of the frame "
                  "tensor from qwen_omni_utils, just before the request; same length, same number of frames"),
        "segments": ("evidence: audio on the predicted audio intervals +/- pad (samples), frames on the "
                     "predicted visual intervals +/- pad (start - pad <= t_k < end + pad, widened to whole "
                     "frame pairs); each stream only on its own intervals"
                     if target == "evidence"
                     else "random: the evidence segments moved by one shift of whole frame pairs common to "
                          "audio and video, uniform among the shifts that keep everything inside the video and "
                          "outside pred_a U pred_v U GT_a U GT_v (+/- pad); seed from (qa_id, k); if none: "
                          "independent placement per stream (placebo_fallback); if that does not fit either: "
                          "no mask (control_infeasible)"),
        "no_prediction": "questions with no predicted interval: no mask, no_pred_intervals=true",
        "audio_fill": ("zeros" if a_fill == "silence"
                       else "white Gaussian noise, RMS of the whole original track, seed from qa_id, clip [-1, 1]"),
        "audio_fade": f"linear, {audio_mask.FADE_S} s inside each segment",
        "video_fill": ("zeros" if v_fill == "black"
                       else "white Gaussian noise per pixel and frame, per-channel mean/std of the whole "
                            "original video, seed from qa_id, rounded, clip [0, 255]"),
    }
    if target == "random":
        entry["placebo_k"] = k
    return entry
