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
