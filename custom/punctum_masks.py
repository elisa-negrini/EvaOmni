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
differ only in where the black / silence goes. Video: libx264 crf 18, 1 FPS kept; frames blacked by
frame number (drawbox). Audio: the mono track at its NATIVE rate as librosa decodes it (audioread,
16-bit, channels averaged; 48 or 44.1 kHz), the masked ranges set to 0 there (pred_mask's 16 kHz
sample ranges scaled to the native rate, widened outwards), written to a temporary 16-bit WAV and
muxed as ALAC (lossless). The model's reader (qwen_omni_utils: librosa.load(sr=16000)) then resamples
it exactly as it resamples the original, so outside the mask the 16 kHz waveform is the original's.
Why not simpler:
  * 16 kHz in the file: librosa decodes mp4 audio as 16-bit, and the original's 16 kHz waveform goes
    above 1 (resampling overshoot, peaks ~1.2): a 16 kHz file clips it;
  * AAC: ffmpeg's encoder hangs (100% CPU, forever, SIGTERM ignored) on audio that starts with
    digital silence, i.e. every mask that starts at 0 s;
  * ffmpeg audio filters: `volume` + `enable` hung too, and the default downmix is sqrt(2) louder.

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
# librosa decodes the mp4 audio through audioread, which needs an ffmpeg on PATH: the one of the
# running env (av_env, as in our pipeline), even when python is called without activating it
import os  # noqa: E402
os.environ["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])
PAD = 1.0
SR, PAIR = pred_mask.SR, pred_mask.PAIR
SETS = ["gt", "gt-placebo", *[f"{k}-{m}" for m in REF_RUN for k in ("own", "own-placebo")]]


@lru_cache(maxsize=2)
def waveform(path: Path):
    """(mono track at its native rate as librosa decodes it, native rate, length at 16 kHz as
    qwen_omni_utils' librosa.load(path, sr=16000) returns it)."""
    import math
    import warnings
    import librosa
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wav, sr = librosa.load(str(path), sr=None)
    return wav, sr, math.ceil(len(wav) * SR / sr)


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
    wav, sr, n_samples = waveform(src)
    a_segs, v_segs, pinfo = segments(rec, pred, placebo, times, n_samples)
    a_s = [[round(a / SR, 3), round(b / SR, 3)] for a, b in a_segs]
    # frames f0..f1-1 black: enable from just before the first to just after the last frame time
    v_s = [[round(times[a] - 0.25, 3), round(times[b - 1] + 0.25, 3)] for a, b in v_segs]
    import numpy as np
    import soundfile
    masked = wav.copy()
    for a, b in a_segs:  # 16 kHz ranges -> native rate, widened outwards
        masked[a * sr // SR:-(-b * sr // SR)] = 0.0
    tmp_wav = out_dir / "tmp" / f"{rec['qa_id']}.wav"
    soundfile.write(str(tmp_wav), masked.astype(np.float32), sr, subtype="PCM_16")
    cmd = [str(FFMPEG), "-nostdin", "-v", "error", "-y", "-i", str(src), "-i", str(tmp_wav),
           "-map", "0:v:0", "-map", "1:a:0"]
    if v_segs:
        # by frame number, not time: some sources start at a non-zero timestamp (video 179: one frame off)
        en = "+".join(f"between(n,{a},{b - 1})" for a, b in v_segs)
        cmd += ["-vf", f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='{en}'"]
    dest = out_dir / "videos" / f"{rec['qa_id']:03d}.mp4"
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-r", "1", "-pix_fmt", "yuv420p",
            "-c:a", "alac", str(dest)]
    # a hung ffmpeg (seen with audio filters) is killed after 10 min instead of blocking the set
    subprocess.run(cmd, check=True, timeout=600)
    tmp_wav.unlink()
    return {"qa_id": rec["qa_id"], "video_id": rec["video_id"], "pred_audio_s": pred["audio"],
            "pred_visual_s": pred["visual"], "audio_s": a_s, "video_frames": [list(s) for s in v_segs],
            "video_s": v_s, "masked_frames": sum(b - a for a, b in v_segs),
            "masked_audio_s": round(sum(b - a for a, b in a_segs) / SR, 3), "placebo": pinfo or None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=SETS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, help="only the first N questions (check)")
    ap.add_argument("--qa", help="only these qa_ids, comma-separated (check)")
    args = ap.parse_args()
    records = json.loads((REPO / "data" / "test_file.json").read_text(encoding="utf-8"))
    if args.limit:
        records = records[:args.limit]
    if args.qa:
        keep = {int(q) for q in args.qa.split(",")}
        records = [r for r in records if r["qa_id"] in keep]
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
    (out_dir / "tmp").mkdir(exist_ok=True)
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
