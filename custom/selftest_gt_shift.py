#!/usr/bin/env python3
"""Self-test for custom/gt_shift.py (CPU). Exit code != 0 on failure.
Run: python custom/selftest_gt_shift.py [first] [last] [video ids]   (needs av_env/bin in PATH: ffmpeg)

  (a) all 1027 questions, "first" and "last", on synthetic frames and audio that carry their own time:
      GT where it should be, order / lengths / distances of all the GT intervals kept, every GT second
      shows the same frame and the same audio as before, frame pairs kept, nothing lost or repeated
  (b) "zero": identical arrays and GT
  (c) the draw: reproducible, spread over the allowed range
  (d) real videos through qwen_omni_utils (normal, odd length, over the 768-frame cap)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gt_shift as gs  # noqa: E402
import intervals as iv  # noqa: E402
import video_mask  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SR = gs.SR
failures: list[str] = []
# parts to run (all by default); they are independent, so they can run in parallel processes
PARTS = set(sys.argv[1:] or ["first", "last", "190", "179", "036"])


def check(cond: bool, msg: str):
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


recs = json.loads((REPO / "data/test_file.json").read_text(encoding="utf-8"))
secs = {q["qa_id"]: q["video_seconds"] for q in
        json.loads((REPO / "custom/dataset_stats/gt_stats.json").read_text(encoding="utf-8"))["questions"]}
CHK = 100  # synthetic audio is checked at 100 points per second


def same_content(rec, info, wave, frames, times, w2, f2) -> bool:
    """Every GT second: same frame and same audio at the moved time (frames: skip if resampled, 768 cap)."""
    old, new = gs.gt_intervals(rec), gs.gt_intervals(gs.shifted_record(rec, info))
    index = {round(t): k for k, t in enumerate(times)}
    for m in old:
        for (s, e), (s2, e2) in zip(old[m], new[m], strict=True):
            for t in range(s, e):
                t2 = t - s + s2
                a, b = wave[t * SR:(t + 1) * SR], w2[t2 * SR:(t2 + 1) * SR]
                if len(a) == SR and not np.array_equal(a, b):
                    return False
                if t in index and len(times) == round(times[-1]) + 1 and not torch.equal(frames[index[t]], f2[t2]):
                    return False
    return True


print("\n(a) all the questions, synthetic")
for pos in PARTS & {"first", "last"}:
    bad, edge, cuts, sides, long_, pads, tight = Counter(), [], [], Counter(), 0, [], 0
    for r in recs:
        T = int(secs[r["qa_id"]])
        times = [float(i) for i in video_mask.frame_indices(T, 1.0, 1.0)]
        n = len(times)
        frames = torch.tensor(times).view(-1, 1, 1, 1)
        wave = np.repeat(np.arange(T * CHK, dtype=np.float32), SR // CHK)
        try:
            w2, f2, info = gs.shift_for_question(r, wave, frames, times, pos)
        except ValueError as e:
            bad[str(e)] += 1
            continue
        old, new = gs.gt_intervals(r), gs.gt_intervals(gs.shifted_record(r, info))
        flat = lambda g: g["visual"] + g["audio"]  # noqa: E731
        moves = {b[0] - a[0] for a, b in zip(flat(old), flat(new))} | {b[1] - a[1] for a, b in zip(flat(old), flat(new))}
        u = iv.union(flat(new))
        bad["not one common shift"] += len(moves) != 1
        bad["GT outside the video"] += u[0][0] < 0 or u[-1][1] > n + 1
        if pos == "first":
            edge.append(u[0][0]); bad["position"] += not 10 <= u[0][0] <= 59  # noqa: E702
        else:
            d = n - u[-1][1]
            edge.append(d); bad["position"] += not 10 <= d <= 59  # noqa: E702
            fits = u[-1][1] - u[-1][0] <= 50
            long_ += not fits
            bad["last piece outside the last minute"] += fits and u[-1][0] < n - 60
        c = info["cut_frame"]
        cuts.append(c); sides[info["gt_side"]] += 1; pads.append(info["audio_padded_samples"])  # noqa: E702
        bad["cut odd or zero"] += c % 2 or c == 0
        bad["frames lost or repeated"] += sorted(f2.flatten().tolist()) != times
        bad["pairs"] += sorted(map(tuple, f2.view(-1, 2).tolist())) != sorted(map(tuple, frames.view(-1, 2).tolist()))
        bad["frame 0 not aligned with audio 0"] += not np.array_equal(w2[(n - c) * SR:], wave[:round(times[c] * SR)])
        bad["content"] += not same_content(r, info, wave, frames, times, w2, f2)
    bad = {k: v for k, v in bad.items() if v}
    print(f"  {pos}: {len(cuts)} questions, {dict(sides)}; seconds from the edge: min {min(edge)}, median "
          f"{np.median(edge)}, max {max(edge)}; last piece over 50 s: {long_}; largest padding {max(pads) / SR:.2f} s")
    check(not bad and len(cuts) == len(recs), f"{pos}: all checks on {len(recs)} questions {bad or ''}")

print("\n(b) zero")
r, times = recs[0], [float(i) for i in range(292)]
wave, frames = np.random.default_rng(0).normal(size=293 * SR).astype(np.float32), torch.arange(292.).view(-1, 1, 1, 1)
w2, f2, info = gs.shift_for_question(r, wave, frames, times, "zero")
check(np.array_equal(w2, wave) and torch.equal(f2, frames)
      and gs.gt_intervals(gs.shifted_record(r, info)) == gs.gt_intervals(r), "same audio, frames and GT")

print("\n(c) draw")
a, b = (gs.shift_for_question(r, wave, frames, times, "first")[2] for _ in range(2))
check(a == b, "same question, same cut")

print("\n(d) real videos")
from qwen_omni_utils import process_mm_info  # noqa: E402
by_video = {}
for r in recs:
    by_video.setdefault(r["video_id"], r)
for vid in sorted(PARTS - {"first", "last"}):
    r, path = by_video[vid], str(REPO / f"data/resized_video/{vid}.mp4")
    audios, _, videos = process_mm_info([{"role": "user", "content": [{"type": "video", "video": path, "fps": 1.0}]}],
                                        use_audio_in_video=True)
    times, wave, frames = video_mask.frame_times(path, 1.0), audios[0], videos[0]
    h = wave.copy()
    for pos in ("first", "last"):
        w2, f2, info = gs.shift_for_question(r, wave, frames, times, pos)
        c, n = info["cut_frame"], len(times)
        ok = (f2.shape == frames.shape and f2.dtype == frames.dtype and w2.dtype == wave.dtype
              and torch.equal(f2[:n - c], frames[c:]) and torch.equal(f2[n - c:], frames[:c])
              and np.array_equal(w2[(n - c) * SR:], wave[:round(times[c] * SR)])
              and same_content(r, info, wave, frames, times, w2, f2))
        check(ok, f"video {vid} qa {r['qa_id']} {pos}: cut {info['cut_s']:.0f}/{n}, "
                  f"{r['evidence']['visual'][0]['time']} -> {info['evidence']['visual'][0]}, "
                  f"audio {len(wave) / SR:.2f} -> {len(w2) / SR:.2f} s, padded {info['audio_padded_samples'] / SR:.2f} s")
    check(np.array_equal(h, wave), "the shared audio is not modified")

print(f"\n{'FAILED: ' + str(failures) if failures else 'all passed'}")
sys.exit(bool(failures))
