---
meeting: 2026-12-21
from: 2026-12-15      # day after the previous meeting
title: Punctum3 qualitative errors
---
<!--
Diary, written by Claude as things happen. One entry per event, newest at the bottom:
### YYYY-MM-DD · <type> — <short title>
types: 🚀 Runs · 📊 Result · 🐛 Fix · 💡 Decision · ❓ To discuss
- Goal / What: ...
- Runs: `run_name`, ... (slurm job ids)
- Status / Outcome: ...
- Notes: custom/NOTE.md section, if any
-->

### 2026-12-15 · 📊 Result — Punctum3: right interval, wrong answer (qualitative)
- Goal: look at the questions where Punctum3 (punctum3_sft, their code, ≤64 frames) localises well but answers wrong.
- Subgroup: Hit (IoU ≥ 0.3 with GT audio or visual) and Acc. = 0 → 141 of 211 Hit questions.
- Error types assigned by hand from question, options and GT evidence descriptions (frames checked for 6 questions): wrong detail 30, different event 23, wrong reading 21, needs other moments 20, wrong speaker 18, wrong count 15, flawed item 14.
- Side checks: Qwen3-Omni right on 29 of the 141, same wrong letter on 57; Punctum3 with 4 options right on 39 (chance 25%); answers A–D on 121 (GT E–H on 74); picks the distractor closest in wording to the correct option in 35% (26% when the interval misses; chance 14%).
- Flawed items: e.g. video 054 (qa 205, 254, 466): the GT "bearded man in a black suit" and Punctum3's option (curly hair, red scarf, black suit) are the same man, who is speaking in the frames. Also qa 322 (options B and C identical), 919/498/208 (chosen option says the same as the GT), 164 and 114 (GT evidence description contradicts the GT answer).
- Few Hit cases come from very long intervals (7 of 141 cover ≥ half the video), so Hit here is mostly a real localisation.
- Code: `scripts/punctum_hit_wrong.py` (labels in the script) → assets/punctum_hit_wrong.csv (one row per question), punctum_hit_wrong_types.csv, frame strips punctum_hw_qa*.png. Highlights section 1.

### 2026-12-16 · 📊 Result — Overlap of the GT audio and visual evidence (dataset only)
- Goal: distribution of how much the GT audio and visual evidence of EVA-Omni overlap, for the highlights (user's request). Context: Punctum3 writes one interval for both modalities and our Qwen3-Omni mostly writes identical audio and video intervals (2026-12-14, 7.1).
- Measure: per question IoU of the unions (custom/intervals.py, as in the scorer and in custom/tools/gt_stats.py of 2026-12-01). Categories: identical (IoU = 1), one inside the other, partly overlapping, separate (IoU = 0). No question lacks either GT.
- Outcome (all 1027): identical 36.0%, one inside the other 37.1%, partly 12.3%, separate 14.6%. Level 1: 51.8 / 40.1 / 4.8 / 3.2; level 2: 31.5 / 40.6 / 7.3 / 20.5; level 3: 3.9 / 18.3 / 47.7 / 30.1. Of the 381 nested pairs, 302 have the audio inside the visual. Consistent with gt_stats.txt (IoU ≤ 0.2: 28.5%).
- Code: `scripts/gt_av_overlap.py` → assets/gt_av_overlap.csv (table), gt_av_overlap_iou.{html,csv} (IoU distribution, overall and per level). Highlights section 2.
