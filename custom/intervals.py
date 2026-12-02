"""Geometry of evidence intervals, shared by custom/score.py and custom/tools/gt_stats.py.

A modality's evidence is a list of [start, end] intervals in seconds. As in the
authors' B.G. (scripts/eval_example.py: merge_intervals / temporal_iou), every measure
works on the UNION of the intervals: overlapping or touching intervals are merged and
counted once. No interval is clipped to the video length (so IoUs here equal the
authors' IoUs), except in frac_video, which is about how much of THIS video is claimed.

Measures between two unions A and V (e.g. audio and visual evidence of one question):
  iou          |A n V| / |A u V|                     None if both are empty
  overlap      |A n V| / min(|A|, |V|)               1 if one lies inside the other
               (Szymkiewicz-Simpson overlap coefficient); None if either is empty
  gap          0 if A and V overlap or touch, otherwise the distance between their
               closest points (s); gap_norm = gap / video length.  None if either is empty
  centre_dist_norm  |centre(A) - centre(V)| / video length, centre = duration-weighted
               mean of the segment midpoints. With several segments the centre can fall
               where there is no evidence: secondary measure
  log2_len_ratio    log2(|A| / |V|): 0 same length, +1 A twice as long, -1 half
"""
from __future__ import annotations

import math

# Thresholds (fixed here so every script uses the same ones).
TWIN_IOU = 0.8          # "twin" intervals: IoU(audio, visual) >= 0.8
SEPARATE_IOU = 0.2      # "separate" GT: IoU(audio GT, visual GT) <= 0.2
TWIN_GRID = (0.7, 0.8, 0.9)       # sensitivity analysis
SEPARATE_GRID = (0.1, 0.2, 0.3)
HIT_IOU = 0.3           # Hit / R@0.3 (Yan et al.): IoU(prediction, GT) >= 0.3
LOOP_MIN_ITEMS = 10     # a list with >= 10 intervals, or a generation cut by max_tokens = loop


def union(intervals) -> list[list[float]]:
    """Sorted, merged union; intervals with end <= start are dropped."""
    out: list[list[float]] = []
    for s, e in sorted((float(s), float(e)) for s, e in intervals or [] if e > s):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(u) -> float:
    return math.fsum(e - s for s, e in u)


def intersection_length(a, b) -> float:
    """|A n B| of two unions (as returned by union())."""
    return math.fsum(max(0.0, min(ae, be) - max(as_, bs)) for as_, ae in a for bs, be in b)


def iou(a, b) -> float | None:
    la, lb = length(a), length(b)
    inter = intersection_length(a, b)
    uni = la + lb - inter
    return inter / uni if uni > 0 else None


def overlap(a, b) -> float | None:
    if not a or not b:
        return None
    return intersection_length(a, b) / min(length(a), length(b))


def gap(a, b) -> float | None:
    if not a or not b:
        return None
    best = math.inf
    for as_, ae in a:
        for bs, be in b:
            best = min(best, max(0.0, bs - ae, as_ - be))
    return best


def centre(u) -> float | None:
    total = length(u)
    if total <= 0:
        return None
    return math.fsum((e - s) * (s + e) / 2 for s, e in u) / total


def clipped_length(u, t_max: float) -> float:
    return math.fsum(max(0.0, min(e, t_max) - max(s, 0.0)) for s, e in u)


def _div(x, t):
    return None if x is None or not t else x / t


def pair_stats(a, v, video_seconds: float | None) -> dict:
    """Measures between two unions a (audio) and v (visual)."""
    la, lv = length(a), length(v)
    ca, cv = centre(a), centre(v)
    return {"dur_a": la, "dur_v": lv,
            "iou": iou(a, v), "overlap": overlap(a, v),
            "gap_norm": _div(gap(a, v), video_seconds),
            "centre_dist_norm": _div(abs(ca - cv) if ca is not None and cv is not None else None, video_seconds),
            "log2_len_ratio": math.log2(la / lv) if la > 0 and lv > 0 else None}


def bucket(n: int | None) -> str:
    """Histogram bucket of a number of intervals."""
    if n is None:
        return "unknown"
    if n <= 3:
        return str(n)
    return "4-9" if n < LOOP_MIN_ITEMS else f"{LOOP_MIN_ITEMS}+"


BUCKETS = ("0", "1", "2", "3", "4-9", f"{LOOP_MIN_ITEMS}+", "unknown")
