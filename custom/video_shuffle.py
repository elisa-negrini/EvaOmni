"""Shuffle the video in pieces: does the model need the order, or does it only look for the content?

The video is split into pieces of PIECE frames (1 per second, so 10 s), frames and audio together, and the
pieces are put in random order, on a per-question copy of what qwen_omni_utils returns. Inside a piece
nothing changes. Hard cuts, no fade.

  "gtfixed"  (run A) the pieces that touch the GT (audio or visual) stay where they are, the others are
             shuffled among the remaining places: same GT times, only the rest of the video is out of order.
             The last piece, when shorter than PIECE, also stays
  "all"      (run B) everything is shuffled, the GT moves too. Pieces touched by the same GT interval stay
             attached, so no interval is ever cut; separate GT intervals can change order and distance
  "zero"     nothing moves (test: must give the answers of the unshuffled run)

No shuffled piece keeps its place in the order (seeded by qa_id and mode). With fewer than 2 pieces to shuffle the
video stays as it is (n_moved = 0 in the record). Pieces have an even number of frames: the model merges
frames 2g and 2g+1, and the pairs stay the same.

Audio: output frame k keeps the time of frame k in the original video, so the geometry of the input does not
change. In some videos (odd length) one step between two frames is 2 s instead of 1: the audio of a piece is then
trimmed, or padded with silence, to fit its place (reported in the record).

custom/score.py reads the GT of the shuffled video from each record (input.video_shuffle.evidence).
"""
from __future__ import annotations

import hashlib
import random

import numpy as np
import torch

import intervals as iv
from audio_mask import SR
from gt_shift import gt_intervals

SEED = 20261228
MODES = ("gtfixed", "all", "zero")
PIECE = 10  # frames = seconds


def pieces_of(n: int, piece: int) -> list[tuple[int, int]]:
    return [(i, min(i + piece, n)) for i in range(0, n, piece)]


def touched(pieces: list[tuple[int, int]], edge: list[float], s: float, e: float) -> list[int]:
    """Pieces that share some time with [s, e). edge[k] = time of frame k, edge[n] = end of the audio."""
    hit = [k for k, (a, b) in enumerate(pieces) if s < edge[b] and max(e, s + 1) > edge[a]]
    return hit or [len(pieces) - 1]  # GT past the end of the video


def derangement(k: int, rng: random.Random) -> list[int]:
    """Random permutation of range(k), k >= 2, with nothing in its own place."""
    while True:
        p = rng.sample(range(k), k)
        if all(i != x for i, x in enumerate(p)):
            return p


def new_order(gt: list[list[float]], n: int, edge: list[float], mode: str, piece: int, seed) -> tuple[list[tuple[int, int]], int]:
    """(source frame ranges in the new order, how many were shuffled)."""
    pieces = pieces_of(n, piece)
    rng = random.Random(int(hashlib.sha256(f"{SEED}-{seed}-{mode}".encode()).hexdigest()[:8], 16))
    hits = [touched(pieces, edge, s, e) for s, e in gt]
    if mode == "gtfixed":
        fixed = {k for h in hits for k in h}
        if pieces[-1][1] - pieces[-1][0] < piece:
            fixed.add(len(pieces) - 1)
        free = [k for k in range(len(pieces)) if k not in fixed]
        order = list(range(len(pieces)))
        if len(free) < 2:
            return pieces, 0
        for i, j in enumerate(derangement(len(free), rng)):
            order[free[i]] = free[j]
        return [pieces[k] for k in order], len(free)
    if mode == "all":
        glued = {k for h in hits for k in h[1:]}  # attached to the piece before
        units: list[tuple[int, int]] = []
        for k, (a, b) in enumerate(pieces):
            if k in glued:
                units[-1] = (units[-1][0], b)
            else:
                units.append((a, b))
        if len(units) < 2:
            return units, 0
        return [units[k] for k in derangement(len(units), rng)], len(units)
    return pieces, 0


def shuffle_for_question(rec: dict, wave: np.ndarray, frames: torch.Tensor, times: list[float], mode: str,
                         piece: int = PIECE) -> tuple[np.ndarray, torch.Tensor, dict]:
    """(shuffled copy of the audio, of the frames, info for output.jsonl). The inputs are not modified."""
    n = frames.shape[0]
    if len(times) != n or n % 2 or piece % 2:
        raise ValueError(f"{len(times)} timestamps for {n} frames, pieces of {piece} (must be equal and even)")
    by_mod = gt_intervals(rec)
    gt = iv.union([(s, max(e, s + 1)) for m in by_mod for s, e in by_mod[m]])
    edge = [*times, max(len(wave) / SR, times[-1])]
    order, moved = new_order(gt, n, edge, mode, piece, rec["qa_id"])
    at = lambda k: len(wave) if k == n else round(edge[k] * SR)  # noqa: E731  frame -> audio sample
    new_wave = np.zeros_like(wave)
    place, out, trimmed, padded = [], 0, 0, 0  # place: (source first, source end, new first)
    for a, b in order:
        src, room = wave[at(a):at(b)], at(out + b - a) - at(out)
        k = min(len(src), room)
        new_wave[at(out):at(out) + k] = src[:k]
        trimmed, padded = max(trimmed, len(src) - k), max(padded, room - k)
        place.append((a, b, out))
        out += b - a
    assert out == n
    new_frames = torch.cat([frames[a:b] for a, b, _ in place])

    def move(s: float, e: float) -> tuple[int, int]:
        """GT interval -> its time in the shuffled video, with the piece that holds its start."""
        a, _, o = next((p for p in place if edge[p[0]] <= s < edge[p[1]]), max(place, key=lambda p: p[1]))
        d = edge[o] - edge[a]
        return round(s + d), round(e + d)

    mmss = lambda t: f"{t // 60:02d}:{t % 60:02d}"  # noqa: E731
    info = {"mode": mode, "piece_frames": piece, "video_frames": n, "n_pieces": len(order), "n_moved": moved,
            "order": [a for a, _ in order], "audio_trimmed_max_samples": trimmed, "audio_padded_max_samples": padded,
            "evidence": {m: [f"[{mmss(s)},{mmss(e)}]" for s, e in (move(*x) for x in by_mod[m])] for m in by_mod}}
    return new_wave, new_frames, info


def settings_entry(mode: str, piece: int) -> dict:
    """What goes into [settings] of info.txt."""
    return {"mode": mode, "piece_frames": piece, "seed": SEED,
            "where": ("custom/video_shuffle.py, on a per-question copy of frames and audio from qwen_omni_utils, just "
                      "before the request: pieces of frames and audio in random order, hard cuts"),
            "scoring": "against the GT times of the shuffled video (input.video_shuffle.evidence)"}
