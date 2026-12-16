"""Punctum3: questions where the interval is right (Hit) but the answer is wrong. Qualitative look.

Run: Punctum3-Omni-SFT, their code, <=64 frames (PunctumOmni/results/evaomni/punctum3_sft), rescored with
our scorer (parser permissive; their single interval is copied to the audio and the visual list).
Subgroup: Hit = IoU >= 0.3 between the interval and the GT audio OR the GT visual evidence (union of the
intervals), and Acc. = 0.

Error types: assigned by hand (2026-12-15) from the question, the eight options, the GT evidence
descriptions and Punctum3's letter; checked on video frames for the examples below. They are a reading,
not a measurement: one type per question, the first that fits in this order:
  flawed item        the chosen option is also correct, or the item contradicts its own evidence
  needs other moments the answer needs evidence the interval does not cover (multi-hop, long-range, order)
  wrong speaker      who-says question: picks another person of the same scene
  wrong count        number of people / words / objects, a score
  wrong detail       same scene, the option differs in one detail (colour, position, object, text)
  different event    picks an event or action that is not the one on screen
  wrong reading      emotion, intention or cause read on the right moment, but wrong

Writes next to this folder:
  assets/punctum_hit_wrong.csv        the questions, one row each, with their type
  assets/punctum_hit_wrong_types.csv  count per type
  assets/punctum_hw_qa<id>.png        frame strips (1 frame per step) of the examples
and prints the side checks (Qwen3-Omni on the same questions, 4 options, closest distractor).
Run:  <av_env python> custom/reports/weeks/2026-12-21/scripts/punctum_hit_wrong.py [--no-frames]
"""
from __future__ import annotations
import collections
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
REPO = CUSTOM.parent
ASSETS = WEEK / "assets"
PR = Path("/nfs/data_lambda/enegrini/PunctumOmni/results/evaomni")
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402

MODE = "permissive"
TYPES = {
    "flawed item": [114, 131, 164, 179, 201, 205, 208, 254, 322, 466, 498, 513, 778, 919],
    "needs other moments": [48, 74, 140, 165, 175, 349, 371, 427, 435, 438, 471, 523, 639, 792, 799, 816, 914,
                            921, 950, 1000],
    "wrong speaker": [12, 76, 157, 234, 366, 378, 406, 505, 518, 527, 626, 679, 700, 782, 789, 794, 854, 975],
    "wrong count": [156, 210, 227, 255, 257, 319, 327, 347, 352, 502, 759, 772, 829, 981, 1025],
    "wrong detail": [5, 38, 62, 79, 145, 146, 153, 183, 263, 266, 290, 304, 316, 370, 439, 483, 499, 548, 550,
                     575, 579, 618, 707, 714, 776, 779, 806, 870, 879, 929],
    "different event": [10, 83, 109, 144, 155, 167, 195, 365, 392, 395, 409, 418, 522, 542, 661, 701, 737, 886,
                        916, 918, 953, 970, 1009],
    "wrong reading": [15, 41, 90, 197, 379, 380, 382, 390, 408, 424, 531, 558, 588, 599, 625, 757, 810, 863, 881,
                      968, 987],
}
# examples shown in the highlights: qa_id -> (video start s, end s, frames per second)
EXAMPLES = {789: (25, 35, 0.6), 62: (58, 64, 1), 395: (318, 324, 1), 254: (96, 102, 1)}


def load(name: str) -> dict:
    d = json.loads((PR / name / "ours" / "results.json").read_text(encoding="utf-8"))
    return {q["qa_id"]: q for q in d["questions"]}


def acc(q: dict) -> int:
    return int((q["scores"][MODE] or {}).get("Acc.", 0))


def ious(q: dict) -> tuple[float, float]:
    p = q["pred"][MODE] or {"audio": [], "visual": []}
    return tuple(iv.iou(iv.union(p[m]), iv.union(q["gt"][m])) or 0.0 for m in ("audio", "visual"))


def mmss(t: float) -> str:
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def options(rec: dict) -> dict:
    return {ln[0]: ln[3:] for ln in rec["options"].split("\n") if len(ln) > 2 and ln[1] == "."}


def closest_distractor(rec: dict, letter: str) -> bool:
    """True if `letter` is the distractor with the highest word overlap (Jaccard) with the correct option."""
    o = options(rec)
    tok = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))  # noqa: E731
    gt = tok(o[rec["answer"]])
    sim = {k: len(tok(v) & gt) / max(1, len(tok(v) | gt)) for k, v in o.items() if k != rec["answer"]}
    return letter in sim and sim[letter] == max(sim.values())


def frames(qa: int, video: str, t0: float, t1: float, fps: float) -> None:
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")
    vf = (f"fps={fps},scale=320:-1,drawtext=text='%{{pts\\:hms\\:{t0}}}':x=5:y=5:fontcolor=yellow:fontsize=18:"
          "box=1:boxcolor=black,tile=6x1")
    subprocess.run([ffmpeg, "-v", "error", "-y", "-ss", str(t0), "-to", str(t1), "-i",
                    str(REPO / "data" / "resized_video" / f"{video}.mp4"), "-vf", vf, "-frames:v", "1",
                    str(ASSETS / f"punctum_hw_qa{qa}.png")], check=True)


def main() -> None:
    ann = {r["qa_id"]: r for r in json.loads((REPO / "data" / "test_file.json").read_text(encoding="utf-8"))}
    P, B, F = load("punctum3_sft"), load("qwen3omni_base"), load("punctum3_sft_four")
    hit = {k for k, q in P.items() if max(ious(q)) >= iv.HIT_IOU}
    hw = sorted(k for k in hit if not acc(P[k]))
    miss_w = sorted(k for k in P if k not in hit and not acc(P[k]))
    typ = {k: t for t, ks in TYPES.items() for k in ks}
    assert sorted(typ) == hw, (set(hw) - set(typ), set(typ) - set(hw))

    rows = []
    for k in hw:
        a, v = ious(P[k])
        p = P[k]["pred"][MODE]
        rows.append([k, ann[k]["video_id"], ann[k]["capability"], ann[k]["answer"], p["answer"],
                     " ".join(f"{mmss(s)}-{mmss(e)}" for s, e in p["visual"]),
                     f"{a:.2f}", f"{v:.2f}", acc(B[k]), acc(F[k]), typ[k]])
    with (ASSETS / "punctum_hit_wrong.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["qa_id", "video", "capability", "GT", "Punctum3", "interval", "IoU a", "IoU v",
                    "Qwen3-Omni Acc.", "Punctum3 4-opt Acc.", "error type"])
        w.writerows(rows)

    cnt = collections.Counter(typ[k] for k in hw)
    with (ASSETS / "punctum_hit_wrong_types.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["error type", "questions", "%"])
        for t in sorted(TYPES, key=lambda t: -cnt[t]):
            w.writerow([t, cnt[t], f"{100 * cnt[t] / len(hw):.0f}"])
    print((ASSETS / "punctum_hit_wrong_types.csv").read_text())

    n = len(hw)
    print(f"Hit: {len(hit)} questions, wrong: {n} ({100 * n / len(hit):.0f}%)")
    print(f"Qwen3-Omni right on them: {sum(acc(B[k]) for k in hw)}; same wrong letter as Punctum3: "
          f"{sum((B[k]['pred'][MODE] or {}).get('answer') == P[k]['pred'][MODE]['answer'] for k in hw)}")
    print(f"Punctum3 with 4 options right on them: {sum(acc(F[k]) for k in hw)} (chance 25%)")
    print(f"answers A-D: {sum(P[k]['pred'][MODE]['answer'] in 'ABCD' for k in hw)}; GT E-H: "
          f"{sum(ann[k]['answer'] in 'EFGH' for k in hw)}")
    cd = lambda K: sum(closest_distractor(ann[k], (P[k]['pred'][MODE] or {}).get('answer')) for k in K) / len(K)  # noqa: E731
    chance = sum(1 / (len(options(ann[k])) - 1) for k in hw) / n
    print(f"closest distractor chosen: hit {100 * cd(hw):.0f}%, interval missed {100 * cd(miss_w):.0f}% "
          f"(chance {100 * chance:.0f}%)")

    if "--no-frames" not in sys.argv:
        for qa, (t0, t1, fps) in EXAMPLES.items():
            frames(qa, ann[qa]["video_id"], t0, t1, fps)


if __name__ == "__main__":
    main()
