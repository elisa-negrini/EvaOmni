"""Ten example questions with the video as the model received it: original, A (GT in place), B (all shuffled).

Choice (seeded draw, not a representative sample): answered questions on videos under 5 minutes, with a predicted
visual interval in the three runs, not among the 99 of custom/subsets/position_words.json, ten different videos:
  4 right in the three versions, 3 right only in the original, 3 wrong in the original and right in A or B.
Inside a group the levels take turns, so that levels 2 and 3 appear when there are any.

The shuffled videos are rebuilt with custom/video_shuffle.py from the same frames and audio as the run; order, GT times and
number of frames must equal those recorded in the run's output, otherwise the script stops. A frame stays on screen until
the time of the next one. Only the mp4 compression differs from what the model got.

Writes custom/media/shuffle_examples/qa<id>_{gtfixed,all}.mp4 (git-ignored) and assets/shuffled_examples.json
(shown by the viewer: ::: shuffled_examples).
Run (av_env/bin in PATH: ffmpeg):  python custom/reports/weeks/2027-01-04/scripts/shuffled_examples.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
REPO = CUSTOM.parent
MEDIA = CUSTOM / "media/shuffle_examples"
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402
from runinfo import load_outputs  # noqa: E402

RUNS = {"original": "qwen3omni_av_greedy_full_lp", "gtfixed": "qwen3omni_av-shufgtfixed-10s_greedy_full_lp",
        "all": "qwen3omni_av-shufall-10s_greedy_full_lp"}
PARSER, SEED, MAX_SECONDS = "diag_no_brackets", 20261229, 300
GROUPS = [("Right in all three", 4, lambda o, a, b: o and a and b),
          ("Right only in the original", 3, lambda o, a, b: o and not a and not b),
          ("Wrong in the original, right when shuffled", 3, lambda o, a, b: not o and (a or b))]


def choose(res: dict, risky: set) -> list[tuple[str, int]]:
    pool = [i for i, q in res["original"].items() if i not in risky and q["intervals"]["video_seconds"] < MAX_SECONDS
            and all(r[i]["status"] == "ok" and (r[i]["pred"][PARSER] or {}).get("visual") for r in res.values())]
    rng, used, out = random.Random(SEED), set(), []
    for name, n, rule in GROUPS:
        ids = sorted(i for i in pool if rule(*(bool((res[m][i]["scores"][PARSER] or {}).get("Acc.")) for m in RUNS)))
        rng.shuffle(ids)
        got = []
        while len(got) < n:
            for lev in (1, 2, 3):
                i = next((i for i in ids if res["original"][i]["level"] == lev and res["original"][i]["video_id"] not in used), None)
                if i is not None and len(got) < n:
                    got.append(i)
                    used.add(res["original"][i]["video_id"])
        out += [(name, i) for i in got]
    return out


def write_video(path: Path, rgb: np.ndarray, wave: np.ndarray, rate: int):
    """One frame per second (time, height, width, 3) and mono audio -> mp4, 480x270 as the original files."""
    import av
    tmp = path.with_suffix(".part")
    with av.open(str(tmp), "w", format="mp4", options={"movflags": "+faststart"}) as c:
        v = c.add_stream("libx264", rate=1, options={"crf": "23", "g": "5", "threads": "2", "bf": "0"})
        v.width, v.height, v.pix_fmt = 480, 270, "yuv420p"
        a = c.add_stream("aac", rate=rate, bit_rate=96000, layout="mono")
        res = av.AudioResampler(format="fltp", layout="mono", rate=rate)
        for k, img in enumerate(rgb):
            f = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24").reformat(480, 270, "yuv420p")
            f.pts, f.time_base = k, Fraction(1, 1)
            c.mux(v.encode(f))
            x = np.ascontiguousarray(wave[k * rate:(k + 1) * rate], dtype=np.float32)
            if len(x):
                s = av.AudioFrame.from_ndarray(x[None], format="flt", layout="mono")
                s.sample_rate, s.pts, s.time_base = rate, k * rate, Fraction(1, rate)
                for r in res.resample(s):
                    c.mux(a.encode(r))
        c.mux(v.encode())
        c.mux(a.encode())
    tmp.replace(path)


def build(rec: dict, recorded: dict) -> dict:
    """Write the two videos of one question; return the pieces: [new start, new end, original start], in seconds."""
    t0 = time.time()
    import torch
    torch.set_num_threads(2)
    from qwen_omni_utils import process_mm_info
    import video_mask
    import video_shuffle as vs
    path = str(REPO / f"data/resized_video/{rec['video_id']}.mp4")
    audios, _, videos = process_mm_info([{"role": "user", "content": [{"type": "video", "video": path, "fps": 1.0}]}],
                                        use_audio_in_video=True)
    times, wave, frames = video_mask.frame_times(path, 1.0), audios[0], videos[0]
    n, end = len(times), len(wave) / vs.SR
    edge, pieces = [*times, max(end, times[-1] + 1)], {}
    pieces["original"] = [[edge[a], edge[b], edge[a]] for a, b in vs.pieces_of(n, vs.PIECE)]
    for mode in ("gtfixed", "all"):
        w2, f2, info = vs.shuffle_for_question(rec, wave, frames, times, mode)
        if info != recorded[mode]:
            sys.exit(f"qa {rec['qa_id']} {mode}: not the shuffle recorded in the run")
        nxt = dict(zip(sorted(info["order"]), [*sorted(info["order"])[1:], n]))
        out, pieces[mode] = 0, []
        for a in info["order"]:
            for s, e in ((s, min(s + vs.PIECE, nxt[a])) for s in range(a, nxt[a], vs.PIECE)):
                pieces[mode].append([edge[out], edge[out + e - s], edge[s]])
                out += e - s
        assert out == n
        shown = np.searchsorted(times, np.arange(int(np.ceil(edge[-1]))), side="right") - 1  # frame on screen at each second
        write_video(MEDIA / f"qa{rec['qa_id']}_{mode}.mp4", f2[shown].round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy(), w2, vs.SR)
    print(f"  built qa {rec['qa_id']} in {time.time() - t0:.0f} s", flush=True)
    return {"seconds": edge[-1], "pieces": pieces}


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    ann = {r["qa_id"]: r for r in json.loads((REPO / "data/test_file.json").read_text(encoding="utf-8"))}
    res = {m: {q["qa_id"]: q for q in json.loads((CUSTOM / "output" / r / "evaluation/results.json").read_text(encoding="utf-8"))["questions"]}
           for m, r in RUNS.items()}
    outs = {m: load_outputs(CUSTOM / "output" / RUNS[m]) for m in ("gtfixed", "all")}
    chosen = choose(res, set(json.loads((CUSTOM / "subsets/position_words.json").read_text(encoding="utf-8"))["qa_ids"]))
    with ProcessPoolExecutor(3) as ex:
        built = list(ex.map(build, [ann[i] for _, i in chosen], [{m: o[str(i)]["video_shuffle"] for m, o in outs.items()} for _, i in chosen]))
    examples = []
    for (group, i), b in zip(chosen, built):
        ex = {"group": group, "qa_id": i, "video_id": ann[i]["video_id"], "level": ann[i]["level"], "seconds": b["seconds"], "versions": {}}
        for m in RUNS:
            q = res[m][i]
            p = q["pred"][PARSER] or {}
            ex["versions"][m] = {"answer": p.get("answer"), "right": bool((q["scores"][PARSER] or {}).get("Acc.")), "pieces": b["pieces"][m],
                                 "gt": {k: iv.union(q["gt"][k]) for k in ("visual", "audio")},
                                 "pred": {k: iv.union(p.get(k)) for k in ("visual", "audio")}}
        examples.append(ex)
        print(group, "| qa", i, "L", ex["level"], "video", ex["video_id"], f"{ex['seconds']:.0f} s", {m: v["answer"] for m, v in ex["versions"].items()}, "GT", ann[i]["answer"])
    (WEEK / "assets/shuffled_examples.json").write_text(json.dumps(examples), encoding="utf-8")


if __name__ == "__main__":
    main()
