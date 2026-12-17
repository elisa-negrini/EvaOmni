"""PunctumOmni follow-up runs (2026-12-10/11), all rescored with our scorer (custom/punctum_to_ours.py,
parser permissive; their single interval is copied to the audio and the visual list).
Writes next to this folder:
  assets/punctum_setup.csv     code / frames / prompt: which one changes Qwen3-Omni's numbers (1027 q.)
  assets/punctum_options.csv   option format: 8 options, 8 reversed, 4 options (GT + 3 random distractors)
  assets/punctum_reliance.csv  masking the model's own interval vs a placebo, and the GT evidence vs a placebo
  assets/punctum_reliance_split.csv  own interval, its placebo and GT evidence masked, split by whether the own
                                     interval overlaps the GT (audio or visual evidence, before padding)
Their code: PunctumOmni evaluation (transformers, greedy), results in ~/data/PunctumOmni/results/evaomni.
Reliance questions (per model, the same for its 5 rows): own interval non-empty and both placebos feasible.
Placebo = same masked lengths shifted by one random common shift (custom/pred_mask.py rules, pad 1 s).
Masks are applied to audio (silence) and frames (black) together: Punctum gives one interval for both.
Differences from the reference in brackets; * = 95% CI (bootstrap over videos, 2000) excludes 0.
Run:  <av_env python> custom/reports/weeks/2026-12-14/scripts/punctum_runs.py
"""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path
import numpy as np

WEEK = Path(__file__).resolve().parents[1]
CUSTOM = WEEK.parents[2]
ASSETS = WEEK / "assets"
PR = Path("/nfs/data_lambda/enegrini/PunctumOmni/results/evaomni")
MASKS = Path("/nfs/data_lambda/enegrini/tmp/punctum_masked")
sys.path.insert(0, str(CUSTOM))
import intervals as iv  # noqa: E402
MODE = "permissive"


def load(name: str) -> dict:
    p = PR / name / "ours" / "results.json" if (PR / name).is_dir() else CUSTOM / "output" / name / "evaluation" / "results.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return {str(q["qa_id"]): q for q in d["questions"]}


def per_q(r: dict, Q: list) -> dict:
    v = {k: [] for k in ("acc", "cg", "bg", "ioua", "iouv", "ans")}
    for q in Q:
        x = r[q]
        sc = x["scores"][MODE] or {}
        v["acc"].append(sc.get("Acc.", 0)); v["cg"].append(sc.get("C.G.", 0)); v["bg"].append(sc.get("B.G.", 0))
        p = x["pred"][MODE] or {"audio": [], "visual": [], "answer": None}
        v["ans"].append(p.get("answer"))
        v["ioua"].append(iv.iou(iv.union(p["audio"]), iv.union(x["gt"]["audio"])) or 0.0)
        v["iouv"].append(iv.iou(iv.union(p["visual"]), iv.union(x["gt"]["visual"])) or 0.0)
    out = {k: np.array(a, float) for k, a in v.items() if k != "ans"}
    out["ans"] = v["ans"]
    out["hita"], out["hitv"] = (out["ioua"] >= iv.HIT_IOU).astype(float), (out["iouv"] >= iv.HIT_IOU).astype(float)
    return out


def write(name: str, head: list, rows: list) -> None:
    with (ASSETS / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(head); w.writerows(rows)
    print(f"== {name}\n" + (ASSETS / f"{name}.csv").read_text())


ALLQ = [str(i) for i in range(1, 1028)]
STD = [("Acc.", "acc", 100, ".1f"), ("C.G.", "cg", 100, ".1f"), ("B.G.", "bg", 100, ".1f"),
       ("IoU a", "ioua", 100, ".1f"), ("IoU v", "iouv", 100, ".1f"), ("Hit a", "hita", 100, ".1f"), ("Hit v", "hitv", 100, ".1f")]

# 1. code / frames / prompt (Qwen3-Omni base, plus Punctum3 at 64 frames and 1 FPS)
SETUP = [("Qwen3-Omni", "theirs", "≤64", "theirs (1 int)", "qwen3omni_base"),
         ("Qwen3-Omni", "theirs", "1 FPS", "theirs (1 int)", "qwen3omni_base_fps1"),
         ("Qwen3-Omni", "ours", "1 FPS", "theirs (1 int)", "qwen3omni_av-punctumprompt_greedy_full"),
         ("Qwen3-Omni", "ours", "1 FPS", "ours (2 int), JSON, evidence first", "qwen3omni_av_greedy-json_full_order-a-v-ans_lp"),
         ("Qwen3-Omni", "ours", "1 FPS", "ours (2 int), JSON", "qwen3omni_av_greedy-json_full_lp"),
         ("Qwen3-Omni", "ours", "1 FPS", "ours (2 int), free", "qwen3omni_av_greedy_full_lp"),
         ("Punctum3", "theirs", "≤64", "theirs (1 int)", "punctum3_sft"),
         ("Punctum3", "theirs", "1 FPS", "theirs (1 int)", "punctum3_sft_fps1")]
rows = []
for m, code, fr, prompt, run in SETUP:
    v = per_q(load(run), ALLQ)
    rows.append([m, code, fr, prompt] + [f"{v[k].mean() * s:{f}}" for _, k, s, f in STD])
write("punctum_setup", ["model", "code", "frames", "prompt"] + [h for h, *_ in STD], rows)

# 2. option format (their code, 64 frames)
OPTS = [("8 options (original)", ""), ("8 options, reversed order", "_reversed"), ("4 options (GT + 3 random)", "_four")]
rows = []
for m, base in (("Punctum3", "punctum3_sft"), ("Qwen3-Omni", "qwen3omni_base")):
    for label, suf in OPTS:
        v = per_q(load(base + suf), ALLQ)
        ad = 100 * np.mean([a in tuple("ABCD") for a in v["ans"]])
        rows.append([m, label, f"{v['acc'].mean() * 100:.1f}", "–" if suf == "_four" else f"{ad:.0f}", f"{v['cg'].mean() * 100:.1f}",
                     f"{v['bg'].mean() * 100:.1f}", f"{v['iouv'].mean() * 100:.1f}"])
write("punctum_options", ["model", "options", "Acc.", "answers A–D (%)", "C.G.", "B.G.", "IoU v"], rows)

# 3. reliance
def masks(s: str) -> dict:
    return {str(x["qa_id"]): x for x in map(json.loads, (MASKS / s / "masks.jsonl").read_text().splitlines())}


def ok_mask(x: dict) -> bool:
    return bool(x["audio_s"] or x["video_frames"]) and not (x["placebo"] or {}).get("control_infeasible")


REL = [("Whole video (reference)", "", None), ("Own interval masked", "_mask-own", "own-{m}"),
       ("Placebo of own interval", "_mask-own-placebo", "own-placebo-{m}"),
       ("GT evidence masked", "_mask-gt", "gt"), ("Placebo of GT evidence", "_mask-gt-placebo", "gt-placebo")]
rng = np.random.default_rng(0)
rows = []
for m, key, base in (("Punctum3", "punctum3", "punctum3_sft"), ("Qwen3-Omni", "base", "qwen3omni_base")):
    ms = {s: masks(s.format(m=key)) for _, _, s in REL if s}
    Q = [q for q in ALLQ if all(ok_mask(ms[s][q]) for s in ms)]
    vid = {}
    for i, q in enumerate(Q):
        vid.setdefault(ms["gt"][q]["video_id"], []).append(i)
    gl = list(vid.values())
    boot = [np.concatenate([gl[j] for j in rng.choice(len(gl), len(gl))]) for _ in range(2000)]
    ref = per_q(load(base), Q)
    print(f"{m}: {len(Q)} questions")
    for label, suf, s in REL:
        v = ref if not suf else per_q(load(base + suf), Q)
        chg = np.array([a != b for a, b in zip(v["ans"], ref["ans"])], float)
        cells = []
        for k, sc in (("acc", 100), ("iouv", 100), ("bg", 100)):
            val = f"{v[k].mean() * sc:.1f}"
            if suf:
                d = v[k] - ref[k]
                lo, hi = np.percentile([d[b].mean() for b in boot], [2.5, 97.5])
                val += f" ({d.mean() * sc:+.1f}{'*' if lo > 0 or hi < 0 else ''})"
            cells.append(val)
        msec = "–" if not s else f"{np.median([ms[s][q]['masked_audio_s'] for q in Q]):.0f}"
        rows.append([m, label, f"{len(Q)}", msec, cells[0], "–" if not suf else f"{chg.mean() * 100:.1f}", cells[1], cells[2]])
write("punctum_reliance", ["model", "condition", "questions", "masked s (median)", "Acc.", "answer changed (%)", "IoU v", "B.G."], rows)

# 4. own interval split by overlap with the GT evidence
rows = []
for m, key, base in (("Punctum3", "punctum3", "punctum3_sft"), ("Qwen3-Omni", "base", "qwen3omni_base")):
    ms = {s: masks(s.format(m=key)) for _, _, s in REL if s}
    Q = [q for q in ALLQ if all(ok_mask(ms[s][q]) for s in ms)]
    refall = load(base)

    def overlaps(q: str) -> bool:
        g = refall[q]["gt"]
        return any(min(b, d) > max(a, c) for a, b in ms["own-{m}"][q]["pred_visual_s"] for c, d in g["audio"] + g["visual"])
    for has, label in ((True, "overlaps the GT"), (False, "misses the GT")):
        S = [q for q in Q if overlaps(q) == has]
        vid = {}
        for i, q in enumerate(S):
            vid.setdefault(refall[q]["video_id"], []).append(i)
        gl = list(vid.values())
        boot = [np.concatenate([gl[j] for j in rng.choice(len(gl), len(gl))]) for _ in range(2000)]
        ref = per_q(refall, S)
        cells = []
        for suf in ("_mask-own", "_mask-own-placebo", "_mask-gt", "_mask-gt-placebo"):
            v = per_q(load(base + suf), S)
            d = v["acc"] - ref["acc"]
            lo, hi = np.percentile([d[b].mean() for b in boot], [2.5, 97.5])
            chg = np.mean([a != b for a, b in zip(v["ans"], ref["ans"])]) * 100
            cells += [f"{d.mean() * 100:+.1f}{'*' if lo > 0 or hi < 0 else ''}", f"{chg:.1f}"]
        print(f"{m}, own interval {label}: placebo of the GT mask, Δ Acc. {cells[6]}, answer changed {cells[7]}%")
        rows.append([m, label, f"{len(S)}", f"{ref['acc'].mean() * 100:.1f}"] + cells[:6])
write("punctum_reliance_split", ["model", "own interval", "questions", "Acc. whole video", "Δ Acc. own masked",
                                 "answer changed (%) own masked", "Δ Acc. placebo", "answer changed (%) placebo",
                                 "Δ Acc. GT masked", "answer changed (%) GT masked"], rows)

# 5. one list vs two lists, at fixed wording (Qwen3-Omni, our code, 1 FPS, evidence before the answer)
LISTS = [("theirs", "1 int", "qwen3omni_av-punctumprompt_greedy_full"),
         ("theirs", "2 int", "qwen3omni_av-punctumprompt2_greedy_full"),
         ("ours", "1 int", "qwen3omni_av_greedy-json_full_order-e-ans"),
         ("ours", "2 int", "qwen3omni_av_greedy-json_full_order-a-v-ans_lp")]
rows = []
for wording, ev, run in LISTS:
    r = load(run)
    v = per_q(r, ALLQ)
    same = np.mean([bool(p["audio"]) and iv.union(p["audio"]) == iv.union(p["visual"])
                    for p in ((r[q]["pred"][MODE] or {"audio": [], "visual": []}) for q in ALLQ)]) * 100
    rows.append([wording, ev] + [f"{v[k].mean() * s:{f}}" for _, k, s, f in STD[:5]] + [f"{same:.0f}"])
write("punctum_lists", ["prompt", "intervals", "Acc.", "C.G.", "B.G.", "IoU a", "IoU v", "same audio and video interval (%)"], rows)
