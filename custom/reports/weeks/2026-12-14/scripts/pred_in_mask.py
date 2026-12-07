"""Do the intervals predicted under masking fall inside the masked part?

For each masking run and each masked modality:
  M = masked time (audio: segments_s; video: masked frames -> seconds), P = union of the
  predicted intervals of that modality (permissive parser, clipped to the video).
  in_mask      mean over questions of |P & M| / |P|
  chance       mean of |M| / T (what a uniform pick would give)
  ref_in_mask  the same share for the UNMASKED reference's predictions on the same M
  all_in       % questions with >= 90% of P inside M
  none_in      % questions with P entirely outside M
Run:  python custom/reports/weeks/2026-12-14/scripts/pred_in_mask.py
Writes assets/pred_in_mask.csv (the table of highlights section 3) and prints every run.
Questions: status ok, P non-empty, no loop, 0 < |M| < T.
"""
import csv
import sys
from pathlib import Path

CUSTOM = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(CUSTOM))
import score  # noqa: E402
import intervals as iv  # noqa: E402
from runinfo import load_outputs  # noqa: E402

OUT = CUSTOM / "output"


def masks(r):
    """{'audio': [[a,b],...] seconds, 'visual': [...]} of masked time, or missing keys."""
    m = {}
    dt = 1.0 / float(r.get("sample_fps") or 1.0)
    am, vm = r.get("audio_mask"), r.get("video_mask")
    pm = r.get("pred_mask")
    if pm:
        if pm.get("no_pred_intervals") or (pm.get("placebo") or {}).get("control_infeasible"):
            return {}
        am, vm = pm.get("audio"), pm.get("video")
    if am and am.get("segments_s") is not None:
        m["audio"] = [list(s) for s in am["segments_s"]]
    if vm and vm.get("segments_frames") is not None:
        m["visual"] = [[a * dt, b * dt] for a, b in vm["segments_frames"]]
    return m


def preds(r):
    if not r or r.get("status") != "ok":
        return None
    p, _ = score.parse_permissive(r.get("raw_response", ""), r["qa_id"])
    if p is None:
        return None
    lists = score._raw_lists(r.get("raw_response", ""))
    n = max([len(lists[k] or []) for k in lists] if lists else [0])
    if r.get("stop_cause", "natural_stop") != "natural_stop" or n >= iv.LOOP_MIN_ITEMS:
        return None
    return {"audio": iv.union(p["audio_evidence"]), "visual": iv.union(p["visual_evidence"])}


def share(P, M, T):
    P = iv.union([[max(0, a), min(T, b)] for a, b in P if min(T, b) > max(0, a)])
    lp = iv.length(P)
    return None if lp <= 0 else iv.intersection_length(P, iv.union(M)) / lp


def analyse(run, ref_run):
    o, ref = load_outputs(OUT / run), load_outputs(OUT / ref_run)
    res = {}
    for mod in ("audio", "visual"):
        rows = []
        for q, r in o.items():
            m = masks(r).get(mod)
            T = float(r.get("video_seconds") or 0)
            if not m or T <= 0:
                continue
            lm = iv.length(iv.union(m))
            if lm <= 0 or lm >= T - 1:
                continue
            p = preds(r)
            if not p or not p[mod]:
                continue
            s = share(p[mod], m, T)
            if s is None:
                continue
            pr = preds(ref.get(q))
            sr = share(pr[mod], m, T) if pr and pr[mod] else None
            rows.append((s, lm / T, sr))
        if not rows:
            continue
        n = len(rows)
        refs = [x[2] for x in rows if x[2] is not None]
        res[mod] = dict(n=n, in_mask=100 * sum(x[0] for x in rows) / n,
                        chance=100 * sum(x[1] for x in rows) / n,
                        ref_in_mask=100 * sum(refs) / len(refs) if refs else None,
                        all_in=100 * sum(x[0] >= 0.9 for x in rows) / n,
                        none_in=100 * sum(x[0] == 0 for x in rows) / n)
    return res


LP, OLD = "qwen3omni_av_greedy_full_lp", "qwen3omni_av_greedy_maxtok-2048"
RUNS = [
    ("maskev-silence (audio GT)", "qwen3omni_av-maskev-silence_greedy_full_lp", LP),
    ("maskrand-silence (audio rand)", "qwen3omni_av-maskrand-silence_greedy_full_lp", LP),
    ("maskev-noise r1 (audio GT)", "qwen3omni_av-maskev-noise_greedy_r1", OLD),
    ("maskrand-noise r1 (audio rand)", "qwen3omni_av-maskrand-noise_greedy_r1", OLD),
    ("vmaskev-black r1 (video GT)", "qwen3omni_av-vmaskev-black_greedy_r1", OLD),
    ("vmaskrand-black r1 (video rand)", "qwen3omni_av-vmaskrand-black_greedy_r1", OLD),
    ("vmaskev-noise r1 (video GT)", "qwen3omni_av-vmaskev-noise_greedy_r1", OLD),
    ("pmaskev silence-black (own pred)", "qwen3omni_av-pmaskev-silence-black_greedy_full", LP),
    ("pmaskev noise-noise (own pred)", "qwen3omni_av-pmaskev-noise-noise_greedy_full", LP),
    ("pmaskrand silence-black k1", "qwen3omni_av-pmaskrand-silence-black_greedy_full_k1", LP),
    ("keepev (keep GT a+v)", "qwen3omni_av-keepev_greedy_full_lp", LP),
    ("keeprand (keep rand a+v)", "qwen3omni_av-keeprand_greedy_full_lp", LP),
    ("keepev-audio", "qwen3omni_av-keepev-audio_greedy_full_lp", LP),
    ("keepev-video", "qwen3omni_av-keepev-video_greedy_full_lp", LP),
    ("keeprand-audio", "qwen3omni_av-keeprand-audio_greedy_full_lp", LP),
    ("keeprand-video", "qwen3omni_av-keeprand-video_greedy_full_lp", LP),
]

print(f"{'run':34s} {'mod':6s} {'n':>5s} {'in_mask':>8s} {'chance':>7s} {'ref':>6s} {'>=90%':>6s} {'0%':>6s}")
for name, run, ref in RUNS:
    for mod, d in analyse(run, ref).items():
        rf = f"{d['ref_in_mask']:.1f}" if d["ref_in_mask"] is not None else "-"
        print(f"{name:34s} {mod:6s} {d['n']:5d} {d['in_mask']:8.1f} {d['chance']:7.1f} {rf:>6s} "
              f"{d['all_in']:6.1f} {d['none_in']:6.1f}")


# ---------------------------------------------------------------- highlights table
TABLE = [  # (row label, run, reference)
    ("GT audio evidence silenced", "qwen3omni_av-maskev-silence_greedy_full_lp", LP),
    ("GT visual evidence black (older run)", "qwen3omni_av-vmaskev-black_greedy_r1", OLD),
    ("Own predicted intervals masked", "qwen3omni_av-pmaskev-silence-black_greedy_full", LP),
    ("Placebo: own intervals shifted at random", "qwen3omni_av-pmaskrand-silence-black_greedy_full_k1", LP),
    ("Only GT evidence kept", "qwen3omni_av-keepev_greedy_full_lp", LP),
    ("Only random segments kept", "qwen3omni_av-keeprand_greedy_full_lp", LP),
]
COLS = ["Mask"] + [f"{m}: {c} %" for m in ("Audio", "Video") for c in ("with mask", "without mask", "chance")]
ASSETS = Path(__file__).resolve().parents[1] / "assets"
with open(ASSETS / "pred_in_mask.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(COLS)
    for label, run, ref in TABLE:
        d = analyse(run, ref)
        row = [label]
        for mod in ("audio", "visual"):
            x = d.get(mod)
            row += ([f"{x['in_mask']:.1f}", f"{x['ref_in_mask']:.1f}", f"{x['chance']:.1f}"]
                    if x else ["-", "-", "-"])
        w.writerow(row)
print("wrote", ASSETS / "pred_in_mask.csv")
