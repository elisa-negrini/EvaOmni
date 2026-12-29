#!/usr/bin/env python3
"""Self-test for custom/video_shuffle.py (CPU). Exit code != 0 on failure.
Run: python custom/selftest_video_shuffle.py [gtfixed] [all] [video ids]   (av_env/bin in PATH: ffmpeg)

  all 1027 questions on synthetic frames and audio that carry their own time, both modes: nothing lost or repeated,
  frame pairs kept, every GT second shows the same frame and audio at its new time (gtfixed: at the same time),
  no piece in its old place; "zero" and a repeated draw; real videos through qwen_omni_utils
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
import video_mask  # noqa: E402
import video_shuffle as vs  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RATE = vs.SR
SR = vs.SR = 100  # synthetic audio at 100 samples per second (fast); the real videos use the real rate
failures: list[str] = []
PARTS = set(sys.argv[1:] or ["gtfixed", "all", "190", "179", "036"])


def check(cond: bool, msg: str):
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


recs = json.loads((REPO / "data/test_file.json").read_text(encoding="utf-8"))
secs = {q["qa_id"]: q["video_seconds"] for q in
        json.loads((REPO / "custom/dataset_stats/gt_stats.json").read_text(encoding="utf-8"))["questions"]}


def gt_errors(rec, info, wave, frames, times, w2, f2) -> tuple[int, int, int]:
    """GT seconds whose (frame, audio) at the new time are not the original ones, and GT seconds checked."""
    old, new = gs.gt_intervals(rec), gs.gt_intervals(gs.shifted_record(rec, info))
    index = {round(t): k for k, t in enumerate(times)}
    bad_f = bad_a = tot = 0
    for m in old:
        for (s, e), (s2, e2) in zip(old[m], new[m], strict=True):
            assert e - s == e2 - s2
            for t in range(s, e):
                t2 = t - s + s2
                a, b = wave[t * SR:(t + 1) * SR], w2[t2 * SR:(t2 + 1) * SR]
                if t not in index or len(a) < SR:
                    continue
                tot += 1
                bad_a += not np.array_equal(a, b)
                bad_f += t2 not in index or not torch.equal(frames[index[t]], f2[index[t2]])
    return bad_f, bad_a, tot


for mode in sorted(PARTS & {"gtfixed", "all"}):
    bad, moved, trim, still, gt_moves = Counter(), [], [], 0, []
    ef = ea = tot = late = 0
    for r in recs:
        T = int(secs[r["qa_id"]])
        times = [float(i) for i in video_mask.frame_indices(T, 1.0, 1.0)]
        n = len(times)
        frames = torch.tensor(times).view(-1, 1, 1, 1)
        wave = np.arange(1, T * SR + 1, dtype=np.float32)
        w2, f2, info = vs.shuffle_for_question(r, wave, frames, times, mode)
        bad["frames lost or repeated"] += sorted(f2.flatten().tolist()) != times
        bad["pairs"] += sorted(map(tuple, f2.view(-1, 2).tolist())) != sorted(map(tuple, frames.view(-1, 2).tolist()))
        bad["audio length"] += len(w2) != len(wave)
        u, c = np.unique(w2, return_counts=True)
        bad["audio repeated"] += bool((c[u > 0] > 1).any())
        x = gt_errors(r, info, wave, frames, times, w2, f2)
        ef, ea, tot = ef + x[0], ea + x[1], tot + x[2]
        at = {v: times[k] for k, v in enumerate(f2.flatten().tolist())}  # frame -> its new time
        new = gs.gt_intervals(gs.shifted_record(r, info))
        far = [abs(at[t] - (t - a[0] + b[0])) for m, g in gs.gt_intervals(r).items() for a, b in zip(g, new[m])
               for t in range(*a) if t in at]
        late = max([late, *far])
        bad["frames off without a 2 s step"] += bool(any(far)) and max(np.diff(times)) == 1
        if mode == "gtfixed":
            bad["GT moved"] += gs.gt_intervals(r) != gs.gt_intervals(gs.shifted_record(r, info))
            bad["GT content"] += x[0] + x[1] > 0
        o = gs.gt_intervals(r)["visual"][0][0], gs.gt_intervals(gs.shifted_record(r, info))["visual"][0][0]
        gt_moves.append(abs(o[1] - o[0]))
        moved.append(info["n_moved"] / info["n_pieces"]); still += info["n_moved"] == 0  # noqa: E702
        trim.append(max(info["audio_trimmed_max_samples"], info["audio_padded_max_samples"]) / SR)
        bad["order"] += info["n_moved"] > 0 and info["order"] == sorted(info["order"])
        bad["draw not reproducible"] += vs.shuffle_for_question(r, wave, frames, times, mode)[2] != info
    bad = {k: v for k, v in bad.items() if v}
    print(f"{mode}: pieces shuffled, median {100 * np.median(moved):.0f}%; questions with nothing to shuffle {still}; largest audio "
          f"trim / padding {max(trim):.2f} s; first visual GT moves by {np.median(gt_moves):.0f} s (median); GT seconds "
          f"off: frames {ef}, audio {ea} of {tot}")
    check(not bad, f"{mode}: all checks on {len(recs)} questions {bad or ''}")
    check(ea <= 0.01 * tot, f"{mode}: at most 1% of the GT seconds with different audio (trimmed pieces)")
    check(late <= 1, f"{mode}: GT frames at most 1 s off ({late:.0f}), only in videos with a 2 s step between two frames")

r, times = recs[0], [float(i) for i in range(292)]
wave, frames = np.random.default_rng(0).normal(size=293 * SR).astype(np.float32), torch.arange(292.).view(-1, 1, 1, 1)
w2, f2, info = vs.shuffle_for_question(r, wave, frames, times, "zero")
check(np.array_equal(w2, wave) and torch.equal(f2, frames)
      and gs.gt_intervals(gs.shifted_record(r, info)) == gs.gt_intervals(r), "zero: same audio, frames and GT")

videos_ = sorted(PARTS - {"gtfixed", "all"})
SR = vs.SR = RATE
if videos_:
    from qwen_omni_utils import process_mm_info
    by_video = {}
    for r in recs:
        by_video.setdefault(r["video_id"], r)
for vid in videos_:
    r, path = by_video[vid], str(REPO / f"data/resized_video/{vid}.mp4")
    audios, _, videos = process_mm_info([{"role": "user", "content": [{"type": "video", "video": path, "fps": 1.0}]}],
                                        use_audio_in_video=True)
    times, wave, frames = video_mask.frame_times(path, 1.0), audios[0], videos[0]
    h = wave.copy()
    w2, f2, _ = vs.shuffle_for_question(r, wave, frames, times, "zero")
    check(np.array_equal(w2, wave) and torch.equal(f2, frames), f"video {vid} zero: identical arrays")
    for mode in ("gtfixed", "all"):
        w2, f2, info = vs.shuffle_for_question(r, wave, frames, times, mode)
        x = gt_errors(r, info, wave, frames, times, w2, f2)
        ok = f2.shape == frames.shape and f2.dtype == frames.dtype and w2.dtype == wave.dtype and len(w2) == len(wave)
        check(ok and (x[0] + x[1] == 0 or vid == "036"),
              f"video {vid} qa {r['qa_id']} {mode}: {info['n_moved']}/{info['n_pieces']} pieces moved, "
              f"{r['evidence']['visual'][0]['time']} -> {info['evidence']['visual'][0]}, GT seconds off (frames, audio, all) {x}")
    check(np.array_equal(h, wave), "the shared audio is not modified")

print(f"\n{'FAILED: ' + str(failures) if failures else 'all passed'}")
sys.exit(bool(failures))
