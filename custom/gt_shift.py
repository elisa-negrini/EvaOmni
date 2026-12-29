"""Move the GT evidence in time: cut the video once and paste the cut piece at the other end.

Question behind it: is grounding bad when the GT is late because of WHERE it is (the model), or are those
questions hard in themselves (the dataset)? The same question is asked with the GT in the first and in the
last minute; content, length, number of frames and prompt do not change, only the position does.

One hard cut, at frame c, on a per-question copy of what qwen_omni_utils returns, for frames and audio:
    new frames = frames[c:] + frames[:c]
    new audio  = audio[t_c : t_c + (N - c) s] + audio[: t_c]          t_c = real time (s) of frame c
N = number of frames (1 per second, even). The first audio piece is trimmed (or padded with silence, less
than 1 s) to exactly N - c seconds, so the second piece starts together with frame 0. No fade.

  "first"  the first GT piece (audio or visual, whichever comes first) starts between 10 and 59 s
  "last"   the last GT piece ends at least 10 s before the end and lies within the last 60 s; if it is
           longer than 50 s only its end does (10 to 59 s before the end)
  "zero"   c = 0: nothing moves (test: must give the answers of the unshifted run)

GT pieces = union of all the audio and visual intervals. The cut never falls inside or between them: all
the GT is on one side, so its order and inner distances never change. c is even (the model merges frames
2g and 2g+1: the pairs stay the same) and never 0, except for "zero". Among the valid cuts one is drawn at
random, seeded by qa_id and position. A cut at the end of the video stays at least MARGIN s from the GT when possible.

custom/score.py reads the shifted GT from each record (input.gt_shift.evidence).
"""
from __future__ import annotations

import hashlib
import random

import numpy as np
import torch

import intervals as iv
from audio_mask import SR, parse_time

SEED = 20261223
POSITIONS = ("first", "last", "zero")
NEAR, FAR = 10, 59   # s from the start (first) or from the end (last)
MINUTE = 60
MARGIN = 2           # s between the GT and a cut on its far side, when the video allows it


def gt_intervals(rec: dict) -> dict[str, list[tuple[int, int]]]:
    return {m: [parse_time(e["time"]) for e in rec["evidence"][m]] for m in ("visual", "audio")}


def new_time(t: float, c: int, t_c: float, n: int, after: bool) -> float:
    """Time t of the original -> time in the shifted video. after: t belongs to the piece after the cut."""
    return t - t_c if after else t + (n - c)


def valid_cuts(gt: list[list[float]], times: list[float], position: str) -> list[int]:
    """Even cut frames that bring the GT (sorted union) to the position, with all the GT on one side."""
    n, (s0, e0), (s1, e1) = len(times), gt[0], gt[-1]
    for margin in (MARGIN, 0):
        out = []
        for c in range(2, n - 1, 2):
            if times[c] <= s0 - (margin if position == "last" else 0):
                after = True
            elif times[c] >= e1 + (margin if position == "first" else 0):
                after = False
            else:
                continue
            f = lambda t: new_time(t, c, times[c], n, after)  # noqa: B023, E731
            if position == "first":
                ok = NEAR <= f(s0) <= FAR
            else:
                ok = NEAR <= n - f(e1) <= FAR and (e1 - s1 > MINUTE - NEAR or n - f(s1) <= MINUTE)
            if ok:
                out.append(c)
        if out:
            return out
    return []


def shift_for_question(rec: dict, wave: np.ndarray, frames: torch.Tensor, times: list[float],
                       position: str) -> tuple[np.ndarray, torch.Tensor, dict]:
    """(shifted copy of the audio, of the frames, info for output.jsonl). The inputs are not modified."""
    n = frames.shape[0]
    if len(times) != n or n % 2:
        raise ValueError(f"{len(times)} timestamps for {n} frames (must be equal and even)")
    by_mod = gt_intervals(rec)
    gt = iv.union(by_mod["visual"] + by_mod["audio"])
    if position == "zero":
        c = 0
    else:
        cuts = valid_cuts(gt, times, position)
        if not cuts:
            raise ValueError(f"no valid cut for qa {rec['qa_id']} ({position})")
        seed = int(hashlib.sha256(f"{SEED}-{rec['qa_id']}-{position}".encode()).hexdigest()[:8], 16)
        c = random.Random(seed).choice(cuts)
    t_c = times[c]
    after = t_c <= gt[0][0]
    a = round(t_c * SR)
    head = wave[a:] if c == 0 else wave[a:a + (n - c) * SR]
    pad = 0 if c == 0 else (n - c) * SR - len(head)
    new_wave = np.concatenate([head, np.zeros(pad, wave.dtype), wave[:a]])
    new_frames = torch.cat([frames[c:], frames[:c]])
    mmss = lambda t: f"{int(t) // 60:02d}:{int(t) % 60:02d}"  # noqa: E731
    move = lambda t: round(new_time(t, c, t_c, n, after))  # noqa: E731
    info = {"position": position, "cut_frame": c, "cut_s": t_c, "video_frames": n,
            "gt_side": "after the cut (moved earlier)" if after else "before the cut (moved later)",
            "gt_moved_by_s": move(gt[0][0]) - round(gt[0][0]), "junction_s": n - c,
            "audio_padded_samples": pad,
            "evidence": {m: [f"[{mmss(move(s))},{mmss(move(e))}]" for s, e in by_mod[m]] for m in by_mod}}
    return new_wave, new_frames, info


def shifted_record(rec: dict, info: dict) -> dict:
    """The annotation record with the GT times of the shifted video (for custom/score.py)."""
    ev = {m: [{**e, "time": t} for e, t in zip(rec["evidence"][m], info["evidence"][m], strict=True)]
          for m in ("visual", "audio")}
    return {**rec, "evidence": {**rec["evidence"], **ev}}


def settings_entry(position: str) -> dict:
    """What goes into [settings] of info.txt."""
    return {"position": position, "seed": SEED, "from_edge_s": [NEAR, FAR], "margin_s": MARGIN,
            "where": ("custom/gt_shift.py, on a per-question copy of frames and audio from qwen_omni_utils, just "
                      "before the request: one hard cut at the same second, the cut piece pasted at the other end"),
            "scoring": "against the GT times moved by the same shift (input.gt_shift.evidence)"}
