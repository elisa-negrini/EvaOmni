#!/usr/bin/env python3
"""Masked video files for the PunctumOmni masking runs (their code reads video files, not tensors).

One masked copy of the question's video per question (1027 files per set), audio and video masked
together, as custom/pred_mask.py does in our pipeline: the segments are computed with pred_mask's
own functions on the 1 FPS timeline of data/resized_video (frame pairs, pad, placebo), then burnt
into the file with ffmpeg (frames -> black, audio -> silence). PunctumOmni's reader then samples
its <= 64 frames from the masked file.

Sets (--set):
  gt                    GT audio evidence silenced, GT visual evidence black (each in its own stream)
  gt-placebo            the same segments moved by one random shift common to audio and video,
                        outside GT +/- pad (pred_mask.placebo; fallback: independent placement)
  own-<model>           the model's OWN predicted interval(s), from its unmasked run
                        (<results>/<model run>/ours/results.json, parser diag_no_brackets): the one
                        interval is masked in both streams (PunctumOmni gives one interval for both)
  own-placebo-<model>   placebo of own-<model>: excluded zone = own intervals U GT, +/- pad
  <model> = punctum3 (reference run punctum3_sft) or base (qwen3omni_base)

Every file is re-encoded, masked or not (questions with nothing to mask too), so mask and placebo
differ only in where the black / silence goes. Video: libx264 crf 18, 1 FPS kept. Audio: written
already as the model reads it (qwen_omni_utils: librosa, 16 kHz, mono = mean of the channels):
mean downmix, 16 kHz, AAC 64k. Checked on video 179: silence exact (RMS 0) inside the mask,
outside it the waveform matches the original's (same RMS, correlation 0.9998). Encoding the source's
48 kHz stereo instead took ~3x longer per file, and ffmpeg's default downmix is sqrt(2) louder.

Output, all under /nfs/data_lambda/enegrini/tmp/punctum_masked/<set>/:
  videos/<qa_id:03d>.mp4   the masked copies (their loader builds the path from video_id)
  annotations.json         data/test_file.json with video_id = qa_id (one file per question)
  masks.jsonl              per question: segments in seconds, masked frames, placebo info

Usage (av_env, on the login node):  python custom/punctum_masks.py --set gt [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "custom"))
import audio_mask  # noqa: E402
import pred_mask  # noqa: E402
import video_mask  # noqa: E402

DATA = Path("/nfs/data_lambda/enegrini")
ROOT = DATA / "tmp" / "punctum_masked"
VIDEOS = REPO / "data" / "resized_video"
FFMPEG = DATA / "miniconda3" / "envs" / "punctumomni" / "bin" / "ffmpeg"
RESULTS = DATA / "PunctumOmni" / "results" / "evaomni"
REF_RUN = {"punctum3": "punctum3_sft", "base": "qwen3omni_base"}
PAD = 1.0
SR, PAIR = pred_mask.SR, pred_mask.PAIR
SETS = ["gt", "gt-placebo", *[f"{k}-{m}" for m in REF_RUN for k in ("own", "own-placebo")]]


@lru_cache(maxsize=None)
def audio_info(path: Path) -> tuple[int, int]:
    """(length of the audio track at 16 kHz, as qwen_omni_utils loads it; number of channels)."""
    import av
    with av.open(str(path)) as c:
        s = c.streams.audio[0]
        return round(float(s.duration * s.time_base) * SR), s.codec_context.channels


@lru_cache(maxsize=None)
def frame_times(path: Path) -> list[float]:
    return video_mask.frame_times(path, 1.0)


def segments(rec: dict, pred: dict, placebo: bool, times: list[float], n_samples: int):
    """(audio segments in samples, video frame ranges, info), with pred_mask's rules."""
    a_segs = pred_mask.audio_segments(pred["audio"], n_samples, PAD)
    v_pairs = pred_mask.video_pairs(pred["visual"], times, PAD)
    info = {}
    if placebo and (a_segs or v_pairs):
        zone = [*pred["audio"], *pred["visual"], *pred_mask.gt_intervals(rec)]
        a_excl = pred_mask.audio_segments(zone, n_samples, PAD)
        v_excl = pred_mask.video_pairs(zone, times, PAD)
        pair_s = (times[-1] - times[0]) / (len(times) - 1) * PAIR if len(times) > 1 else float(PAIR)
        a_segs, v_pairs, info = pred_mask.placebo(a_segs, v_pairs, a_excl, v_excl, n_samples,
                                                  len(times) // PAIR, pair_s,
                                                  random.Random(pred_mask._seed(rec["qa_id"], "k1-positions")))
    return a_segs, [(a * PAIR, b * PAIR) for a, b in v_pairs], info


def one(job):
    rec, pred, placebo, out_dir = job
    src = VIDEOS / f"{rec['video_id']}.mp4"
    times = frame_times(src)
    n_samples, channels = audio_info(src)
    a_segs, v_segs, pinfo = segments(rec, pred, placebo, times, n_samples)
    a_s = [[round(a / SR, 3), round(b / SR, 3)] for a, b in a_segs]
    # frames f0..f1-1 black: enable from just before the first to just after the last frame time
    v_s = [[round(times[a] - 0.25, 3), round(times[b - 1] + 0.25, 3)] for a, b in v_segs]
    cmd = [str(FFMPEG), "-nostdin", "-v", "error", "-y", "-i", str(src)]
    if v_segs:
        # by frame number, not time: some sources start at a non-zero timestamp (video 179: one frame off)
        en = "+".join(f"between(n,{a},{b - 1})" for a, b in v_segs)
        cmd += ["-vf", f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='{en}'"]
    mix = "+".join(f"{1 / channels:.6f}*c{i}" for i in range(channels))
    af = f"pan=mono|c0={mix}"
    if a_s:
        en = "+".join(f"between(t,{a},{b})" for a, b in a_s)
        af += f",volume=0:enable='{en}'"
    cmd += ["-af", af]
    dest = out_dir / "videos" / f"{rec['qa_id']:03d}.mp4"
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-r", "1", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "64k", "-ar", str(SR), str(dest)]
    subprocess.run(cmd, check=True)
    return {"qa_id": rec["qa_id"], "video_id": rec["video_id"], "pred_audio_s": pred["audio"],
            "pred_visual_s": pred["visual"], "audio_s": a_s, "video_frames": [list(s) for s in v_segs],
            "video_s": v_s, "masked_frames": sum(b - a for a, b in v_segs),
            "masked_audio_s": round(sum(b - a for a, b in a_segs) / SR, 3), "placebo": pinfo or None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=SETS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, help="only the first N questions (check)")
    args = ap.parse_args()
    records = json.loads((REPO / "data" / "test_file.json").read_text(encoding="utf-8"))
    if args.limit:
        records = records[:args.limit]
    placebo = "placebo" in args.set
    if args.set.startswith("gt"):
        preds = {r["qa_id"]: {"audio": [audio_mask.parse_time(e["time"]) for e in r["evidence"]["audio"]],
                              "visual": [audio_mask.parse_time(e["time"]) for e in r["evidence"]["visual"]]}
                 for r in records}
    else:
        model = args.set.rsplit("-", 1)[1]
        res = json.loads((RESULTS / REF_RUN[model] / "ours" / "results.json").read_text(encoding="utf-8"))
        ref = pred_mask.extract_reference(res)
        # one interval for both streams: the union of what was parsed (the converter copies it to both)
        preds = {r["qa_id"]: {"audio": ref[str(r["qa_id"])]["visual"], "visual": ref[str(r["qa_id"])]["visual"]}
                 for r in records}
    out_dir = ROOT / args.set
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)
    ann = [{**r, "video_id": str(r["qa_id"])} for r in records]
    (out_dir / "annotations.json").write_text(json.dumps(ann, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # grouped by video, so each worker reads a video's frame times and audio length once
    jobs = sorted(((r, preds[r["qa_id"]], placebo, out_dir) for r in records), key=lambda j: j[0]["video_id"])
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, row in enumerate(ex.map(one, jobs, chunksize=8), 1):
            rows.append(row)
            if i % 100 == 0:
                print(f"{args.set}: {i}/{len(jobs)}", flush=True)
    with (out_dir / "masks.jsonl").open("w", encoding="utf-8") as s:
        for row in sorted(rows, key=lambda r: r["qa_id"]):
            s.write(json.dumps(row) + "\n")
    masked = sum(bool(r["audio_s"] or r["video_s"]) for r in rows)
    infeasible = sum(bool(r["placebo"] and r["placebo"].get("control_infeasible")) for r in rows)
    print(f"{args.set}: {len(rows)} videos in {out_dir}, {masked} with a mask, placebo infeasible {infeasible}, "
          f"mean masked frames {sum(r['masked_frames'] for r in rows) / len(rows):.1f}, "
          f"mean masked audio s {sum(r['masked_audio_s'] for r in rows) / len(rows):.1f}")


if __name__ == "__main__":
    main()
