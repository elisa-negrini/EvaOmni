---
meeting: 2027-01-04
from: 2026-12-22      # day after the previous meeting
title: Grounding without the audio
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

### 2026-12-23 · 📊 Result — Grounding by where the evidence starts: Qwen3-Omni without the real audio
- Goal: update of 2026-12-21, section 4: is the grounding of the visual evidence the same when Qwen3-Omni does not hear the audio?
- Runs (no new ones): `qwen3omni_v_greedy_full_lp`, `qwen3omni_av-amaskall-silence_greedy_full_lp`, `qwen3omni_av-amaskall-noise_greedy_full_lp`; the rows of 2026-12-21 are unchanged.
- Measure: as on 2026-12-21, predicted vs GT visual interval only (the GT audio is not used); one GT and one predicted visual interval.
- Outcome, precise / right zone / far, GT at 0–2, 2–4, over 4 min:
  - video + audio: 58.1 / 35.6 / 6.4, 20.9 / 63.0 / 16.1, 4.7 / 51.2 / 44.1;
  - video only: 27.5 / 45.6 / 26.9, 13.3 / 54.3 / 32.4, 5.5 / 25.0 / 69.5;
  - silent audio: 29.6 / 42.9 / 27.5, 23.2 / 43.8 / 33.0, 5.4 / 25.1 / 69.5;
  - noise audio: 28.5 / 45.2 / 26.3, 17.1 / 48.4 / 34.6, 4.4 / 28.5 / 67.0.
- Prompt control: the three runs ask only for the visual evidence, video + audio asks for both. With the real audio and only the visual evidence asked (`qwen3omni_av-askv-ansfirst_greedy_full_lp`): precise 59.7 / 27.1 / 6.5. So the loss comes from the audio, not from the prompt.
- Different questions per row: on the 724 in common to all the Qwen3-Omni runs (our code) the picture is the same (precise at 0–2 min: 58.8 with audio, 27.1 / 29.4 / 28.8 without). The median predicted length is 2 s in all of them, so it is not an effect of longer intervals.
- Over 4 min precise is low in every run, but far goes from 44% to 67–70% without audio.
- No confidence intervals computed. At 2–4 min the three runs differ from each other (13 / 23 / 17), not interpreted.
- Possible reading, not tested: the audio helps to find the moment, and GT audio and visual evidence often overlap (2026-12-21, section 2).
- Code: `scripts/clock_no_audio.py` → assets/clock_models.{html,csv}; clock_omni.{html,csv} copied from 2026-12-21. Highlights section 1.

### 2026-12-23 · 📊 Result — Audio intervals, and audio and visual together
- Audio interval vs GT audio, precise with GT audio at 0–2, 2–4, over 4 min: Qwen3-Omni, our code 66.1 / 21.3 / 2.8; PunctumOmni's code 62.7 / 24.6 / 6.2; Punctum3 67.6 / 29.1 / 10.1. Same drop as for the visual intervals.
- Together: same measure on the questions with one GT and one predicted interval in both modalities (printed by `scripts/clock_no_audio.py`): share with both / only visual / only audio / none precise. Qwen3-Omni, GT visual at 0–2 min: 53.0 / 5.9 / 11.8 / 29.3 (355 questions).
- Limit: only for runs that predict both. PunctumOmni's code gives one interval for both modalities, so there it is one prediction against two GTs.
- Decision (user): both tables in the highlights, section 1; the joint one only for Qwen3-Omni, our code. Not merged into one interval or one average distance, which would hide which of the two is wrong.
- Code: same script → assets/clock_audio.{html,csv}, clock_joint.{html,csv}.

### 2026-12-23 · 📊 Result — Distance between the GT audio and visual evidence (dataset only)
- Goal: how far apart are the GT audio and visual evidence, and does it depend on the level or on the video length (user's request)? Opens up the "separate" row of 2026-12-21, section 2.
- Measure: seconds between the closest points of the two unions (`gap` in custom/intervals.py). Bins chosen by us: overlap (IoU > 0), 0–5 s (touching included), 5–30, 30–60, over 60.
- Outcome: 877 of 1027 overlap; of the 150 separate ones 72 are within 5 s (30 of them touch) and 19 over 60 s; median 6 s, max 355 s. Median of the separate ones: level 1 1 s, level 2 5 s, level 3 18.5 s.
- Video length: no clear trend over the five length groups; among the 150 separate questions, Spearman between distance and video length = 0.11 (no CI computed). So distances stay in seconds, not in % of the video, and no scatter plot (877 points would sit at 0).
- Video length over the questions, median / mean: level 1 477 / 427 s, level 2 422 / 427 s, level 3 433 / 444 s, all 439 / 429 s. Shown as a boxplot (user's choice, instead of bars of the means). Mean over the 392 distinct videos: 408.5 s.
- Limit: 150 of the 153 level-3 questions have several intervals and only the closest pair counts. In 82% of the level-3 questions at least one interval neither overlaps nor touches anything in the other modality (level 1: 2%, level 2: 16%).
- Decision (user): plain tables without bars, no extra column for the most isolated interval.
- Code: `scripts/gt_av_distance.py` → assets/gt_av_distance_{level,length}.csv, video_length_level.{html,csv}. Highlights section 2.

### 2026-12-23 · 📊 Result — Accuracy and grounding by position of the evidence and video length
- Goal (supervisor's request): one bin per position of the evidence, one colour per video length, to see whether the accuracy varies consistently.
- Runs (no new ones): `qwen3omni_av_greedy_full_lp`.
- Measure: position = minute where the GT visual evidence starts (user's choice: minutes, not % of the video); length in 3 groups (under 5, 5–8.5, over 8.5 min; bounds chosen by us). Only one GT visual interval, which leaves out 97 questions, 95 of them level 3. Accuracy on the 927 answered; grounding (precise ≤ 2 s) on the 827 that also have one predicted visual interval.
- Outcome, linear fit on position and length together, points per minute, 95% CI by bootstrap over videos:
  - accuracy: later evidence -0.1 [-1.3, +1.1], longer video -1.7 [-2.9, -0.5];
  - grounding: later evidence -9.3 [-10.6, -8.0], longer video +1.4 [+0.1, +2.7].
- Reading: grounding drops with the position in all the length groups, and at 0–2 min it is the same for short and long videos. Accuracy shows no trend with the position; it is somewhat lower in longer videos.
- Limits: the fit is linear, while the grounding drop is not (it is near 0 from 4 min on). The CIs of the single accuracy bars overlap. Under 5 min there are only two bins: the 4–6 min group has 7 questions (4 for grounding) and is only in the csv.
- Whiskers in the charts: 95% Wilson interval, which ignores that some questions share a video.
- Code: `scripts/position_by_length.py` → assets/position_{acc,grounding}.{html,csv}. Highlights section 3.

### 2026-12-23 · 🚀 Runs — GT evidence moved to the first / last minute
- Goal: is the grounding worse when the GT is late because of where it is (model), or are those questions hard in themselves (dataset)? Each question is asked with its GT in the first and in the last minute; content, length, number of frames and prompt stay the same.
- Runs: `qwen3omni_av-gtfirst_greedy_full_lp`, `qwen3omni_av-gtlast_greedy_full_lp`; before = `qwen3omni_av_greedy_full_lp`. Same settings, but max_num_seqs 8.
- How: one hard cut at the same second for frames and audio, the piece pasted at the other end; never inside or between the GT intervals. First: the first GT piece (audio or visual) starts at 10–59 s. Last: the last piece ends at least 10 s before the end, within the last minute (29 questions with a piece over 50 s: only its end). Cut drawn at random, seeded by question. Scored against the moved GT.
- Decision (user): all 1027 questions, also those with several GT intervals; subsets (single interval, GT over 4 min before the move) are filtered afterwards. Only Qwen3-Omni for now.
- To check in the analysis: with and without the 54 questions that say "at the beginning / end of the video" and the about 45 that say "the first / second / last time" (read and sorted by Claude), because the cut can make them false. In videos under 4 min the last minute is still early.
- Tests: `custom/selftest_gt_shift.py` (all 1027 questions on synthetic data, 3 real videos) passes; on GPU (job 103504) zero shift on check50 gives 50/50 identical answers, first and last on check10-l1 run and are scored on the moved GT.
- Code: `custom/gt_shift.py`, `--gt-position` in `custom/run_qwen_omni.py`, `custom/score.py`, `custom/slurm/gtpos.sbatch`.
- Status: finished and scored on 2026-12-23 (jobs 103512, 103513; about 3.5 h each), 1023 of 1027 answered in both (4 prompts too long, as in the reference).

### 2026-12-28 · 📊 Result — GT evidence moved: grounding follows the position, accuracy much less
- Goal: read the two runs of 2026-12-23, with and without the questions whose text the cut can make false.
- Runs: `qwen3omni_av-gtfirst_greedy_full_lp`, `qwen3omni_av-gtlast_greedy_full_lp`, reference `qwen3omni_av_greedy_full_lp`. All 1027 questions, failed = 0, parser diag_no_brackets.
- Grounding, first minute minus last minute (95% CI, bootstrap over videos): IoU audio +18.2 [+16.1, +20.3], IoU visual +9.9 [+8.5, +11.5], C.G. +12.2 [+10.1, +14.4]. Levels 1 and 2 only; level 3 is at 1–2% wherever the GT is.
- Accuracy, first minus last: +4.2 [+1.8, +6.7]; level 1 +8.9 [+4.7, +13.5], level 2 +1.1 [-1.8, +4.3], level 3 -0.7 [-4.5, +3.3]. First minus original: +1.9 [+0.0, +3.8], borderline.
- Predicted visual start minus GT start, median: 0 s (first), -6 s (original), -62 s (last); questions with one GT and one predicted visual interval.
- Without the 99 position / order questions (928 left): same conclusions; accuracy first minus last +5.4 [+2.9, +8.0]. Videos of at least 4 minutes only (884): same conclusions too.
- The 99 questions: 25 beginning, 27 end, 2 both, 45 first / second / last time. On 2026-12-23 only the counts were written down; sorted again by Claude on 2026-12-28 with the same counts, now saved with their ids in `custom/subsets/position_words.json`. It is a judgement.
- Decision (user): in the highlights (section 4), with a switch between all the questions and without those 99.
- Limits: only Qwen3-Omni; both moved runs contain one hard cut, the reference has none.
- By original GT start (user's request, table of section 1; no new runs), 774 questions with one GT and one predicted visual interval in the three runs: precise (<= 2 s) for GT originally over 4 min 4.6% -> 51.9% when moved to the first minute; GT originally at 0–2 min 58.2% -> 13.5% when moved to the last.
- Small difference left between the columns, precise, GT originally at 0–2 min minus over 4 min: moved first +7.8 points [-0.2, +15.9], +1.3 [-7.3, +10.0] with the same video length, level, GT length and new GT start (linear model); moving the late GT first closes 88% [74, 104] of the original gap. Moved last +11.4 [+7.1, +16.0], but 5.0% vs 2.4% in videos of at least 6 min. Without the position / order questions the first one is +9.3 [+1.0, +17.7], not adjusted: a small effect of the questions is not excluded.
- Answer to the original question (model or dataset?): almost all the model. Interpretation added to the highlights (user's request). Limit: only Qwen3-Omni was tested with the GT moved.
- Code: `scripts/gt_moved.py` → assets/gt_moved.{html,csv}, gt_moved_clock.{html,csv}.

### 2026-12-28 · 💡 Decision — Shuffle the video in 10 s pieces
- Goal (user's idea): does the model use the order of the video, or does it only look for the content? Pieces of 10 s, frames and audio together, in random order.
- Runs to do, all 1027 questions, Qwen3-Omni, reference `qwen3omni_av_greedy_full_lp`: A `gtfixed` = the pieces with the GT stay in place, the others are shuffled (same GT times, so no effect of the position); B `all` = everything is shuffled, the pieces of one GT interval stay attached.
- Read B together with the position result of today: there the GT moves too.
- Limits: a hard cut every 10 s breaks the speech; if the results drop, repeat with 30 s pieces. Questions about order: the 99 of `position_words` plus about 16 "which happened first".
- Code: `custom/video_shuffle.py`, `--shuffle` / `--shuffle-piece` in `custom/run_qwen_omni.py`, `custom/score.py`, `custom/selftest_video_shuffle.py`, `custom/slurm/shuffle.sbatch`.

### 2026-12-28 · 🚀 Runs — Video shuffled in 10 s pieces, A and B
- Goal: see the decision above.
- Runs: A `qwen3omni_av-shufgtfixed-10s_greedy_full_lp` (job 104074), B `qwen3omni_av-shufall-10s_greedy_full_lp` (job 104075); reference `qwen3omni_av_greedy_full_lp`. Same settings, but max_num_seqs 8.
- Tests: `custom/selftest_video_shuffle.py` passes (all 1027 questions on synthetic data, 3 real videos). On GPU (job 104073, check10-l1): zero gives 10/10 identical answers; A and B run, same number of prompt tokens, scored on the right GT times.
- Known limits: in A, 2 questions have nothing to shuffle; in B, frames and GT can be 1 s off in videos with a 2 s step between two frames (about 4% of the GT seconds).
- Status: finished on 2026-12-28 (3 h 22 min and 3 h 38 min), 1023/1027 answered in both (4 prompts too long, as in the reference).

### 2026-12-28 · 📊 Result — Shuffling the video changes little
- Script: `scripts/shuffled.py` → `assets/shuffled.csv`. All 1027 questions, in %, original / A (GT in place) / B (all shuffled): accuracy 29.6 / 27.0 / 26.4; IoU audio 8.3 / 8.0 / 6.8; IoU visual 6.1 / 5.8 / 4.5; C.G. 6.9 / 7.1 / 5.3; B.G. 1.5 / 1.8 / 1.3.
- Accuracy drops a little: A −2.6 points (95% CI −4.6 to −0.8), B −3.2 (−5.4 to −1.0); A and B do not differ (−0.6, −2.6 to +1.6). For scale, text only gives 8.3%.
- By level, accuracy, A − original: level 1 −2.1 (−5.8 to +1.5), level 2 −2.7 (−5.3 to −0.4), level 3 −3.9 (−7.5 to −0.6). The CIs overlap: no evidence that level 3 needs the order more.
- Grounding, A: no change in IoU, C.G. and precise (+0.3 points, −2.6 to +3.3; 760 questions with one interval each).
- Grounding, B: precise −6.8 (−10.7 to −2.9), but the GT moves too, on average later. On the 297 questions whose GT stays in the same group of minutes: +0.3 (−4.7 to +5.5). So the drop fits the position effect, not the disorder.
- One change in A: for GT over 4 min (231 questions) the far errors (> 60 s) go from 42.0% to 59.7% (+17.7, +9.5 to +25.9), taken from "right zone", not from "precise". Possible reason, not tested: in the original video a wrong guess lands on a related scene nearby; after the shuffle that scene is elsewhere.
- Without the 99 position / order questions: same conclusions (accuracy A −2.9, B −3.8). On the 99 alone no drop, but they are few and low already in the original (19.2%).
- Limits: the small accuracy drop can come from the cuts every 10 s (broken speech) or from the order, these runs cannot tell; only Qwen3-Omni; order inside a piece is intact.

### 2026-12-29 · 📊 Result — Shuffled videos in the highlights (section 5)
- Order agreed with the user: ten examples, table of the results with the switch, box plot. Left out: accuracy by level and the precise / right zone / far table.
- Examples: `scripts/shuffled_examples.py` rebuilds the A and B videos of 10 questions with the code of the run (order, GT times and number of frames equal to those recorded) → `custom/media/shuffle_examples/` (20 mp4, 93 MB, not in git) and `assets/shuffled_examples.json`; new widget `::: shuffled_examples` in `custom/tools/viewer.py`. Seeded draw in three groups (4 right in all, 3 right only in the original, 3 wrong in the original and right in A or B), videos under 5 minutes, without the 99 position / order questions: not a representative sample.
- Box plot (`scripts/shuffled.py`, 831 questions with a predicted visual interval in the three runs), median start in s: GT 139 in the original and A, 178 in B; model 134 / 125 / 145 (original / A / B). On all 1027 questions the GT medians are 142 and 172.
- Model start − GT start, mean: original −18 s (95% CI −24 to −12), A −31 (−38 to −24), B −46 (−54 to −38).
- In A the model points 13 s earlier than in the original (−19 to −7), although the GT is in place: only the predictions that are not precise in both runs move (−18 s); where both are precise the start is the same (+1 s).
- Clean-up: the six test runs (gtzero check50; gtfirst, gtlast, shufzero, shufgtfixed, shufall check10-l1), their logs (103504, 104073) and their rows in `custom/output/RUNS.md` were deleted; their outcomes are in the entries above.
