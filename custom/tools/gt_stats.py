#!/usr/bin/env python3
"""Statistics of the annotated (GT) audio and visual evidence of EvaOmni.

They depend only on data/test_file.json (and the video lengths), not on any run, so
they are computed once and written OUTSIDE custom/output/:
  custom/dataset_stats/gt_stats.json   one entry per question + aggregates
  custom/dataset_stats/gt_stats.txt    readable summary

Per question (custom/intervals.py; unions of the intervals of each modality):
  n_a, n_v            number of annotated segments
  dur_a, dur_v        duration of the union (s)
  iou                 IoU(GT audio, GT visual)
  overlap             |A n V| / min(|A|, |V|)   (1 = one inside the other)
  gap_norm            distance between the closest points / video length (0 = they touch)
  centre_dist_norm    distance between duration-weighted centres / video length
  log2_len_ratio      log2(dur_a / dur_v)
  identical_strings   the audio and visual "time" strings are the same list
Aggregates (overall, per level, per capability): shares of questions with GT "same"
(IoU >= 0.8), "separate" (IoU <= 0.2) and in between, means / medians of the above,
and the histogram of the number of segments.

Video lengths: read from the video files (PyAV), default data/resized_video.

Usage: python custom/tools/gt_stats.py [--video-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

CUSTOM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402
from runinfo import pretty_json  # noqa: E402
from score import _intervals, _rounded, load_annotations  # noqa: E402

REPO = CUSTOM.parent
OUT_DIR = CUSTOM / "dataset_stats"


def video_seconds(path: Path) -> float | None:
    import av
    try:
        with av.open(str(path)) as c:
            return c.duration / 1e6
    except Exception:  # noqa: BLE001
        return None


def question_stats(rec: dict, t: float | None) -> dict:
    a = iv.union(_intervals(rec["evidence"]["audio"]))
    v = iv.union(_intervals(rec["evidence"]["visual"]))
    return {"qa_id": rec["qa_id"], "video_id": rec["video_id"], "level": rec["level"],
            "capability": rec["capability"], "video_seconds": t,
            "n_a": len(rec["evidence"]["audio"]), "n_v": len(rec["evidence"]["visual"]),
            **iv.pair_stats(a, v, t),
            "identical_strings": [e["time"] for e in rec["evidence"]["audio"]]
            == [e["time"] for e in rec["evidence"]["visual"]]}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return math.fsum(xs) / len(xs) if xs else None


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = len(xs) // 2
    return xs[k] if len(xs) % 2 else (xs[k - 1] + xs[k]) / 2


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    pct = lambda k: 100 * k / n if n else None  # noqa: E731
    same = sum(r["iou"] >= iv.TWIN_IOU for r in rows)
    sep = sum(r["iou"] <= iv.SEPARATE_IOU for r in rows)
    hist = lambda key: {b: c for b in iv.BUCKETS if (c := sum(iv.bucket(r[key]) == b for r in rows))}  # noqa: E731
    return {
        "n": n,
        "same_iou_ge_0.8": pct(same), "separate_iou_le_0.2": pct(sep), "in_between": pct(n - same - sep),
        "sensitivity": {f"same>={t}": pct(sum(r["iou"] >= t for r in rows)) for t in iv.TWIN_GRID}
        | {f"separate<={s}": pct(sum(r["iou"] <= s for r in rows)) for s in iv.SEPARATE_GRID},
        "identical_strings": pct(sum(r["identical_strings"] for r in rows)),
        "one_inside_other": pct(sum(r["overlap"] is not None and r["overlap"] >= 0.999 for r in rows)),
        "mean_iou": _mean(r["iou"] for r in rows), "mean_overlap": _mean(r["overlap"] for r in rows),
        "median_gap_norm": _median(r["gap_norm"] for r in rows),
        "median_centre_dist_norm": _median(r["centre_dist_norm"] for r in rows),
        "mean_log2_len_ratio": _mean(r["log2_len_ratio"] for r in rows),
        "mean_dur_a": _mean(r["dur_a"] for r in rows), "mean_dur_v": _mean(r["dur_v"] for r in rows),
        "mean_n_a": _mean(r["n_a"] for r in rows), "mean_n_v": _mean(r["n_v"] for r in rows),
        "n_segments": {"a": hist("n_a"), "v": hist("n_v")},
    }


def fmt_row(name: str, a: dict) -> str:
    f = lambda v, s="{:.1f}": "-" if v is None else s.format(v)  # noqa: E731
    return (f"  {name[:26]:26s}{a['n']:6d}{f(a['same_iou_ge_0.8']):>7s}{f(a['separate_iou_le_0.2']):>7s}"
            f"{f(a['in_between']):>7s}{f(a['identical_strings']):>8s}{f(a['mean_iou'], '{:.2f}'):>7s}"
            f"{f(a['mean_overlap'], '{:.2f}'):>7s}{f(a['median_gap_norm'], '{:.3f}'):>8s}"
            f"{f(a['mean_log2_len_ratio'], '{:+.2f}'):>7s}{f(a['mean_dur_a']):>7s}{f(a['mean_dur_v']):>7s}"
            f"{f(a['mean_n_a'], '{:.2f}'):>6s}{f(a['mean_n_v'], '{:.2f}'):>6s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-dir", type=Path, default=REPO / "data" / "resized_video")
    ap.add_argument("--annotation", type=Path, default=REPO / "data" / "test_file.json")
    args = ap.parse_args()
    records = load_annotations(args.annotation)
    secs = {vid: video_seconds(args.video_dir / f"{vid}.mp4") for vid in sorted({r["video_id"] for r in records})}
    rows = [question_stats(r, secs[r["video_id"]]) for r in records]
    groups = {"Overall": rows}
    for lv in sorted({r["level"] for r in rows}):
        groups[f"Level {lv}"] = [r for r in rows if r["level"] == lv]
    caps = {}
    for r in rows:
        caps.setdefault(r["capability"], []).append(r)
    res = {"created": datetime.now().astimezone().isoformat(timespec="seconds"),
           "annotation": str(args.annotation.relative_to(REPO)) if args.annotation.is_relative_to(REPO)
           else str(args.annotation),
           "video_dir": str(args.video_dir), "videos_without_length": [v for v, s in secs.items() if s is None],
           "thresholds": {"same_iou": iv.TWIN_IOU, "separate_iou": iv.SEPARATE_IOU},
           "summary": {k: aggregate(v) for k, v in groups.items()},
           "by_capability": {c: aggregate(v) for c, v in sorted(caps.items())},
           "questions": rows}
    res = _rounded(res, 4)
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "gt_stats.json").write_text(pretty_json(res) + "\n", encoding="utf-8")
    head = (f"  {'':26s}{'n':>6s}{'same':>7s}{'sep':>7s}{'betw':>7s}{'ident':>8s}{'IoU':>7s}{'overl':>7s}"
            f"{'gap/T':>8s}{'log2':>7s}{'dur_a':>7s}{'dur_v':>7s}{'n_a':>6s}{'n_v':>6s}")
    L = ["EvaOmni GT evidence: audio vs visual (custom/tools/gt_stats.py)", f"Created: {res['created']}", "",
         f"same = IoU(GT audio, GT visual) >= {iv.TWIN_IOU}; sep = IoU <= {iv.SEPARATE_IOU}; betw = in between "
         "(% of questions)",
         "ident = identical audio/visual time strings (%); overl = mean |A n V| / min(|A|,|V|); gap/T = median "
         "distance between the closest points / video length;",
         "log2 = mean log2(dur_a / dur_v); dur = mean union duration (s); n = questions; n_a / n_v = mean number of "
         "segments.", "", head]
    L += [fmt_row(k, res["summary"][k]) for k in groups]
    L += ["", "By capability", head]
    L += [fmt_row(c, a) for c, a in res["by_capability"].items()]
    L += ["", "Sensitivity (overall, % of questions): " + json.dumps(res["summary"]["Overall"]["sensitivity"]),
          "Segments per question (overall): " + json.dumps(res["summary"]["Overall"]["n_segments"])]
    if res["videos_without_length"]:
        L.append(f"WARNING: no video length for {res['videos_without_length']} (normalised distances = None)")
    text = "\n".join(L) + "\n"
    (OUT_DIR / "gt_stats.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {OUT_DIR}/gt_stats.json and gt_stats.txt")


if __name__ == "__main__":
    main()
