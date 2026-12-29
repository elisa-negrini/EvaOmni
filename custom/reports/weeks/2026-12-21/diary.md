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

### 2026-12-16 · 💡 Decision — Highlights section 1 replaced by an interactive browser of Punctum3's grounded wrong answers
- What: section 1 ("right interval, wrong answer", hand-assigned error types and 4 frame-strip examples) removed from the highlights at the user's request. In its place the new widget `::: punctum_grounded_wrong run=punctum3_sft min_iou=0.3` (custom/tools/viewer.py).
- Subgroup: punctum3_sft (their code, ≤64 frames), parser permissive, answered wrong with mean IoU = (IoU a + IoU v) / 2 ≥ 0.3 → 105 of 1027 (L1 55, L2 42, L3 8). Sorted by mean IoU, best first.
- Widget: level filter, slider that can only raise the threshold, prev / next and a question menu ("k of N"); the video with its audio; question and options with the correct one and Punctum3's marked; GT audio / visual evidence with descriptions, Punctum3's interval and raw output; IoU a, IoU v, mean; timeline (GT visual, GT audio, Punctum3). Only the current video is loaded.
- The error types are dropped (user: not needed). scripts/punctum_hit_wrong.py and its assets (punctum_hit_wrong*.csv, punctum_hw_qa*.png) are no longer used by the highlights.
- Checked with streamlit AppTest on the week page: no errors; 105 questions; next, level 3 (8 questions) and threshold 0.7 behave as expected.

### 2026-12-16 · 📊 Result — Accuracy by grounding quality, Punctum3 and Qwen3-Omni
- Goal: is the answer right more often when the interval is good (user's request)?
- Runs: `punctum3_sft`, `qwen3omni_base` (PunctumOmni's code and prompt, ≤64 frames), all 1027 questions, parser permissive. No new runs.
- Measure: Acc. in four IoU bins (0, 0–0.3, 0.3–0.5, ≥ 0.5), for mean IoU, IoU a and IoU v separately; 95% CI by bootstrap over videos. C.G. / B.G. not used: they already contain the accuracy.
- Outcome (mean IoU): Punctum3 19.8 / 22.7 / 34.7 / 34.9; Qwen3-Omni 25.1 / 27.1 / 39.3 / 39.7. Same picture for audio and video. The bins above 0.3 are small (Punctum3 161 questions, Qwen3-Omni 91), with wide CIs.
- Decision (user): only the bins; no correlation coefficients and no check for question difficulty in the highlights. So the section shows an association, not that grounding causes the right answer.
- Code: `scripts/acc_by_iou.py` → assets/acc_by_iou_{mean,audio,video}.html, acc_by_iou.csv. Highlights section 3.

### 2026-12-17 · 📊 Result — Timestamp imprecision: the written time gets imprecise after about 2 minutes
- Goal: while summing up the core issues of Qwen3-Omni, separate two reasons for a wrong interval: looking at the wrong moment (search) or writing the wrong time (timestamp imprecision; "clock" in the script and asset names).
- Runs (no new ones): `qwen3omni_av_greedy_full_lp`, `qwen3omni_av-keepev_greedy_full_lp`, `qwen3vl8b_v_greedy_full_lp`; PunctumOmni's code: `qwen3omni_base_fps1`, `punctum3_sft`.
- Measure: distance in seconds between the predicted and the GT visual interval, by the minute where the GT starts; precise ≤ 2 s, right zone 2–60 s, far > 60 s (thresholds chosen by us). Only questions with one GT and one predicted interval (799 in both Qwen3-Omni runs), so loops and multi-interval GT (mostly level 3) are out.
- Outcome, precise / right zone / far, GT at 0–2, 2–4, over 4 min:
  - whole video: 59 / 35 / 6, 21 / 63 / 16, 5 / 51 / 44;
  - only the GT visible: 89 / 11 / 0, 43 / 57 / 0, 15 / 74 / 10;
  - a random interval would be precise in 3–5% and in the right zone in 22–34%.
- Within 10 s of the GT: 49% with the whole video, 73% with only the GT visible. IoU hides this: a near miss is 0, and in the first 2 minutes IoU stays low because the intervals are short.
- Over 4 min the start times repeat: the 5 most common are 28% of all (4:15, 5:15, 6:15, 7:00, 4:17), 50% with PunctumOmni's code at 1 FPS; Qwen3-VL-8B 13%.
- Qwen3-VL-8B (seconds given as text): precise 36 / 32 / 27%, almost flat. Suggests the time encoding (TMRoPE without text timestamps) as the cause; not proven, the models differ in other ways.
- Limit: an almost all-black video is unnatural and may itself make the time harder to tell.
- Next, to decide: Qwen3-Omni with the seconds written as text in the input.
- Code: `scripts/clock_and_search.py` → assets/clock_omni.{html,csv}, clock_models.{html,csv}. Highlights section 4.

### 2026-12-17 · 📊 Result — Search: accuracy by level and by video length, whole video vs only the GT visible
- Same two Qwen3-Omni runs, 1023 questions answered in both; video length in quartiles of the questions; 95% CI by bootstrap over videos.
- Only GT − whole video: level 1 +21.8 [+15.3, +28.0], level 2 +6.4 [+2.0, +11.2], level 3 +2.0 [−3.4, +7.5].
- Longest − shortest group: −11.9 [−20.2, −2.8] with the whole video, −1.5 [−11.5, +8.7] with only the GT; difference between the two +10.4 [+0.2, +20.3], so just significant. The groups do not have the same mix of levels (the third has more level-1 questions); by level the drop is clear in level 1, weaker in level 2, absent in level 3.
- Code: same script → assets/search_acc.{html,csv}. Highlights section 5.

### 2026-12-17 · 🐛 Fix — Three bullets of earlier highlights corrected
- 2026-12-04, sufficiency: "the model barely points at it" → it points near the evidence, rarely on it.
- 2026-12-14, section 3: "the predictions do not move towards it" → with only the GT kept they do move close to it; the measure counts a near miss as inside the mask. The other rows of that table were not checked again.
- 2026-12-14, 7.3: "when they are wrong the answer comes from somewhere else" → when the own interval misses the GT, masking the GT still costs Punctum3 −6.8* and Qwen3-Omni −9.0* (answers changed 25.4% and 32.5%; placebo of the GT mask 8.0% and 12.4%). Two "GT masked" columns added to `punctum_reliance_split.csv` (`2026-12-14/scripts/punctum_runs.py`); the other numbers are unchanged.
- The Google Slides of those weeks were not changed.

### 2026-12-18 · 💡 Decision — Highlights section 4 simplified; slides of the week
- Section 4 now only says that grounding is better when the GT evidence starts early in the video; the timestamp-imprecision reading (right moment, wrong time written) and the possible cause (time encoding) are dropped from the highlights. Title: "Grounding and where the evidence starts in the video". The 2026-12-17 entry above keeps the full result.
- Google Slides, weekly 21.12.2026, in this order: GT audio-video overlap (one slide, all highlight colours together), grounding by where the evidence starts (2 slides), search in long videos, accuracy by IoU (mean IoU only), Punctum3 grounded wrong answers (title and viewer link only). Charts: PNG screenshots of the HTML assets (assets/*.png, headless Firefox at 2x), dragged in by hand.

### 2026-12-21 · 📊 Result — Grounding by where the evidence starts, Punctum3 (whole video only)
- Same chart as slide 75 (clock_omni), for `punctum3_sft` (PunctumOmni's code, ≤64 frames), whole video only: there is no Punctum3 run with only the GT evidence visible. Its own 931 questions with one GT and one predicted visual interval; the numbers are the Punctum3 row of clock_models.csv.
- Precise / right zone / far, GT at 0–2, 2–4, over 4 min: 66.9 / 26.3 / 6.8, 32.9 / 52.5 / 14.6, 11.3 / 43.2 / 45.5. Same trend as Qwen3-Omni.
- Code: same script → assets/clock_punctum.{html,csv,png}. Not in highlights.md; added to the slides by hand.
