#!/usr/bin/env python3
"""Self-test for custom/pred_mask.py on synthetic inputs (no GPU, no video file).

  (a) evidence: audio masked only on pred_a +/- pad, frames only on pred_v +/- pad (whole
      pairs); audio under a masked visual interval untouched, and vice versa
  (b) placebo of a twin prediction: same lengths, audio and video moved together (still twins)
  (c) placebo of a separated prediction: same lengths, same audio-video gap
  (d) placebo: inside the track, outside pred_a U pred_v U GT (+/- pad), deterministic,
      same positions for both fills, different for k=1 and k=2
  (e) no shift possible: independent placement (placebo_fallback); nothing fits: no mask
  (f) no predicted interval: inputs unchanged, flagged
  (g) noise fill: audio and frames changed only inside the segments
  (h) the real reference (qwen3omni_av_greedy_full_lp): extraction, and evidence + placebo
      on all 1027 questions with tracks of each video's length (counts of fallback /
      infeasible / unmasked)

Exit code != 0 on failure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pred_mask as pm  # noqa: E402

CUSTOM = Path(__file__).resolve().parent
ANN = CUSTOM.parent / "data" / "test_file.json"
REF = CUSTOM / "output" / "qwen3omni_av_greedy_full_lp"
SR = pm.SR
failures: list[str] = []


def check(cond: bool, msg: str):
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def make(seconds: int, hw: int = 2):
    """Synthetic 1-FPS video of `seconds` frames (even) and a non-zero waveform."""
    n = seconds - seconds % 2
    rng = np.random.default_rng(0)
    wav = (rng.standard_normal(seconds * SR) * 0.1).astype(np.float32) + 0.05
    frames = torch.from_numpy(rng.integers(1, 255, (n, 3, hw, hw)).astype(np.float32))
    return wav, frames, [float(k) for k in range(n)]


def rec(qa_id, gt_a=(), gt_v=()):
    fmt = lambda s, e: f"[{s // 60:02d}:{s % 60:02d},{e // 60:02d}:{e % 60:02d}]"  # noqa: E731
    return {"qa_id": qa_id, "evidence": {"audio": [{"time": fmt(*x)} for x in gt_a],
                                         "visual": [{"time": fmt(*x)} for x in gt_v]}}


def pred(a=(), v=(), loop=False):
    return {"audio": [list(map(float, x)) for x in a], "visual": [list(map(float, x)) for x in v],
            "status": "ok", "loop": loop}


def masked_audio(orig, out):   # sample ranges where out differs from orig
    d = np.flatnonzero(orig != out)
    return (int(d[0]), int(d[-1]) + 1) if len(d) else None


def masked_frames(orig, out):
    return [k for k in range(orig.shape[0]) if not torch.equal(orig[k], out[k])]


wav, frames, times = make(120)
w0, f0 = wav.copy(), frames.clone()

print("(a) evidence")
r = rec(1, gt_a=[(100, 105)], gt_v=[(100, 105)])
p = pred(a=[(10, 15)], v=[(40, 42)])
ow, of, info = pm.mask_for_question(r, p, wav, frames, times, "evidence", "silence-black", 1.0)
check(np.array_equal(wav, w0) and torch.equal(frames, f0), "inputs not modified")
check(np.all(ow[9 * SR + 200:16 * SR - 200] == 0), "audio zero on pred_a +/- 1 s (inside the fades)")
check(masked_audio(wav, ow) == (9 * SR, 16 * SR), "audio changed exactly on [9, 16) s")
check(np.array_equal(ow[39 * SR:44 * SR], wav[39 * SR:44 * SR]), "audio untouched under the visual interval")
mf = masked_frames(frames, of)
check(mf == [38, 39, 40, 41, 42, 43], f"frames 39..42 widened to pairs 38..43 (got {mf})")
check(all(float(of[k].abs().sum()) == 0 for k in mf), "masked frames black")
check(info["audio"]["segments_s"] == [[9.0, 16.0]] and info["video"]["segments_frames"] == [[38, 44]],
      "info segments")

print("(b) placebo, twin prediction")
p = pred(a=[(30, 34)], v=[(30, 34)])
r = rec(2, gt_a=[(60, 70)], gt_v=[(80, 85)])
ow, of, info = pm.mask_for_question(r, p, wav, frames, times, "random", "silence-black", 1.0, k=1)
a = masked_audio(wav, ow); mf = masked_frames(frames, of)  # noqa: E702
ev = pm.mask_for_question(r, p, wav, frames, times, "evidence", "silence-black", 1.0)
ea, ef = masked_audio(wav, ev[0]), masked_frames(frames, ev[1])
check(not info["placebo"]["placebo_fallback"], "a common shift exists")
check(a[1] - a[0] == ea[1] - ea[0] and len(mf) == len(ef), "same audio length and frame count as evidence")
sh = info["placebo"]["shift_pairs"]
check(a[0] - ea[0] == round(sh * 2 * SR) and mf[0] - ef[0] == 2 * sh, "audio and video moved by the same shift")
print(f"    shift {sh} pairs; audio {a[0] / SR:.1f}-{a[1] / SR:.1f} s, frames {mf[0]}-{mf[-1]}")

print("(c) placebo, separated prediction")
p = pred(a=[(10, 12)], v=[(50, 60)])
r = rec(3)
ow, of, info = pm.mask_for_question(r, p, wav, frames, times, "random", "silence-black", 1.0, k=1)
ev = pm.mask_for_question(r, p, wav, frames, times, "evidence", "silence-black", 1.0)
a, ea = masked_audio(wav, ow), masked_audio(wav, ev[0])
mf, ef = masked_frames(frames, of), masked_frames(frames, ev[1])
check(a[1] - a[0] == ea[1] - ea[0] and len(mf) == len(ef), "same lengths")
check(mf[0] - a[0] / SR == ef[0] - ea[0] / SR, "same audio-video gap as the prediction")

print("(d) placebo constraints, determinism")
ok_zone = ok_inside = True
pos = {}
for qa in range(50):
    gt = (int(5 + qa % 60), int(8 + qa % 60))
    r = rec(100 + qa, gt_a=[gt], gt_v=[(gt[0] + 20, gt[1] + 22)])
    p = pred(a=[(70, 74), (90, 91)], v=[(70, 74)])
    for k in (1, 2):
        for fill in pm.FILLS:
            ow, of, info = pm.mask_for_question(r, p, wav, frames, times, "random", fill, 1.0, k=k)
            pos[(qa, k, fill)] = (json.dumps(info["audio"]["segments_s"]), json.dumps(info["video"]["segments_s"]))
            zone = [(70, 74), (90, 91), gt, (gt[0] + 20, gt[1] + 22)]
            for s, e in info["audio"]["segments_s"]:
                ok_inside &= 0 <= s and e <= 120
                ok_zone &= not any(s < ze + 1 and zs - 1 < e for zs, ze in zone)
            for fa, fb in info["video"]["segments_frames"]:
                ok_inside &= 0 <= fa and fb <= len(times)
                ok_zone &= not any(fa < ze + 1 and zs - 1 <= fb - 1 for zs, ze in zone)
check(ok_inside, "placebo inside the track and the frames")
check(ok_zone, "placebo outside pred_a U pred_v U GT (+/- pad)")
check(all(pos[(q, k, "silence-black")] == pos[(q, k, "noise-noise")] for q in range(50) for k in (1, 2)),
      "same positions for both fills")
check(sum(pos[(q, 1, "silence-black")] != pos[(q, 2, "silence-black")] for q in range(50)) >= 40,
      "k=1 and k=2 differ (>= 40/50)")
r = rec(7, gt_a=[(5, 8)])
p = pred(a=[(70, 74)], v=[(70, 74)])
x1 = pm.mask_for_question(r, p, wav, frames, times, "random", "noise-noise", 1.0, k=1)
x2 = pm.mask_for_question(r, p, wav, frames, times, "random", "noise-noise", 1.0, k=1)
check(x1[2] == x2[2] and np.array_equal(x1[0], x2[0]) and torch.equal(x1[1], x2[1]), "deterministic")

print("(e) fallback and infeasible")
w20, f20, t20 = make(20)
p = pred(a=[(0, 1)], v=[(16, 17)])
r = rec(8)
ow, of, info = pm.mask_for_question(r, p, w20, f20, t20, "random", "silence-black", 1.0, k=1)
check(info["placebo"]["n_valid_shifts"] == 0 and info["placebo"]["placebo_fallback"]
      and not info["placebo"]["control_infeasible"], "no common shift -> independent placement")
check(info["audio"]["masked_seconds"] == 2.0 and info["video"]["masked_frames"] == 4,
      "fallback keeps the lengths")
p = pred(a=[(0, 18)], v=[(0, 18)])
ow, of, info = pm.mask_for_question(r, p, w20, f20, t20, "random", "silence-black", 1.0, k=1)
check(info["placebo"]["control_infeasible"] and np.array_equal(ow, w20) and torch.equal(of, f20),
      "nothing fits -> no mask, control_infeasible")

print("(f) no predicted interval")
for target in pm.TARGETS:
    ow, of, info = pm.mask_for_question(rec(9), pred(loop=True), wav, frames, times, target, "noise-noise", 1.0)
    check(info["no_pred_intervals"] and ow is wav and of is frames
          and info["audio"]["masked_seconds"] == 0 and info["video"]["masked_frames"] == 0,
          f"{target}: unchanged, no_pred_intervals")

print("(g) noise fill")
p = pred(a=[(10, 15)], v=[(40, 42)])
ow, of, info = pm.mask_for_question(rec(10), p, wav, frames, times, "evidence", "noise-noise", 1.0)
check(masked_audio(wav, ow) is not None and masked_audio(wav, ow)[0] >= 9 * SR
      and masked_audio(wav, ow)[1] <= 16 * SR, "audio noise only inside [9, 16) s")
check(masked_frames(frames, of) == [38, 39, 40, 41, 42, 43], "noise frames only in the pairs")
check("noise_rms" in info["audio"] and "noise_mean" in info["video"], "noise stats recorded")

print("(h) real reference")
if not (REF / "evaluation" / "results.json").is_file():
    print("  SKIP (reference run not found)")
else:
    ref = json.loads(pm.reference_bytes(REF))
    both = sum(1 for v in ref.values() if v["audio"] and v["visual"])
    none = sum(1 for v in ref.values() if not v["audio"] and not v["visual"])
    check(len(ref) == 1027, f"1027 questions in the reference (got {len(ref)})")
    print(f"    both lists {both}, one list {1027 - both - none}, none {none}")
    check(pm.reference_bytes(REF) == pm.reference_bytes(REF), "reference bytes deterministic")
    res = json.loads((REF / "evaluation" / "results.json").read_text())
    dur = {str(q["qa_id"]): (q.get("intervals") or {}).get("video_seconds") for q in res["questions"]}
    anns = {str(r["qa_id"]): r for r in json.loads(ANN.read_text())}
    cnt = {"masked_ev": 0, "fallback": 0, "infeasible": 0, "unmasked": 0, "len_mismatch": 0}
    for qa, pr in ref.items():
        if not dur.get(qa):
            continue
        n = int(dur[qa])
        w = np.zeros(n * SR, np.float32) + 0.1
        f = torch.ones((n - n % 2, 3, 1, 1))
        t = [float(k) for k in range(n - n % 2)]
        _, _, ie = pm.mask_for_question(anns[qa], pr, w, f, t, "evidence", "silence-black", 1.0)
        _, _, ir = pm.mask_for_question(anns[qa], pr, w, f, t, "random", "silence-black", 1.0, k=1)
        if ie["audio"]["masked_seconds"] or ie["video"]["masked_frames"]:
            cnt["masked_ev"] += 1
            pl = ir.get("placebo", {})
            cnt["fallback"] += bool(pl.get("placebo_fallback")) and not pl.get("control_infeasible")
            cnt["infeasible"] += bool(pl.get("control_infeasible"))
            if not pl.get("control_infeasible") and (
                    abs(ie["audio"]["masked_seconds"] - ir["audio"]["masked_seconds"]) > 1e-3
                    or ie["video"]["masked_frames"] != ir["video"]["masked_frames"]):
                cnt["len_mismatch"] += 1
        else:
            cnt["unmasked"] += 1
    print(f"    {cnt}")
    check(cnt["len_mismatch"] == 0, "placebo has the evidence's lengths on every question")

print("\nALL PASS" if not failures else f"\n{len(failures)} FAILURE(S): {failures}")
sys.exit(1 if failures else 0)
