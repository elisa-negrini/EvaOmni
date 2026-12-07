<!--
Highlights of this week, written by hand. Markdown, plus one widget per line:
  ::: html assets/chart.html height=500        custom HTML (Plotly / Chart.js from a CDN, data inline)
  ::: image assets/fig.png caption="..."
  ::: table assets/table.csv
  ::: runs_table runs=[run_a, run_b] parser=permissive
  ::: effects baseline=run_a runs=[run_b, run_c] parser=permissive
  ::: video run=run_name qa_id=123 audio=model zoom=intervals
  ::: run run_name
  ::: masking_effects                          the audio-masking analysis of the masked-runs page
Paths are relative to this folder. Full syntax: custom/reports/README.md
-->

# 1. Audio vs video grounding

## Twin intervals: does the GT matter?

Toggle: constrained JSON (run A, the paper's field order, see below) or free output.  
**Twin** = audio and video intervals almost the same (IoU ≥ 0.8).  
**GT separate** = audio and video evidence at different moments (IoU ≤ 0.2).  
Only questions with an answer and readable lists (Level 3: 85–90 of 153, the others loop).

::: html assets/twins.html height=auto

- **The model writes twins just as often when the evidence is at different moments:** twins are a habit, not a reading of the GT.
- Level 3: the GT has 2–3 intervals per modality, the model almost always gives one.

## Field order of the JSON output

The model writes three fields: the answer letter, the video intervals, the audio intervals.
Each row of the table is a different order of these fields (A = the paper's). Same prompt
otherwise, greedy, all 1027 questions.  
Toggle: constrained JSON (the output format is forced) or free output (no grammar, max_tokens 2048).

::: html assets/field_order_overview.html height=auto

## Q1 · Does the list written first localize its modality better?

::: html assets/field_order_q1.html height=auto

## Q2 · When the lists are copies, which modality is the copy right for?

::: html assets/field_order_q2.html height=auto

# 2. Confidence

## τ (Yan et al.)

τ = mean of |logit p(answer)| on the normal video. Higher = more confident
(p 0.75 → 1.1, p 0.90 → 2.2, p 0.99 → 4.6).

::: table assets/tau_table.csv highlight=Qwen3-Omni

- **τ ≈ 2.1: as confident as Yan's backbone, not like his TGRs, but with half the accuracy.**
- The output format (free, JSON, intervals first) does not change it.
- Caveat: 8 options vs 4 in Yan, so the comparison is indicative.
- |logit| measures the distance from p = 0.5, not from chance (1/8): random guessing (p = 0.125) also gives τ = 1.95. Here the median p is 0.81, so τ ≈ 2 does mean confidence.

## Calibration: reliability diagram

Questions split into 10 groups by confidence. Diagonal = honest model; **below = overconfident**. Dotted line = chance accuracy (12.5%); red dash-dot line = the model's average accuracy.

::: html assets/reliability.html height=auto

- **Overconfident:** it says 75% on average and is right 30% of the time; when it says ≥ 90%, it is right 42%.
- Higher confidence still means more often right (20% → 58%), and every group is above chance.
- Same for every output format.
- So for reliance we look at how much the confidence *changes* under masking, not at its value.

# 3. Reliance

## Masking the model's own intervals (audio + video together)

For each question we take the intervals the model itself predicted (free output run), replace
part of the input and let the model answer again:  
<span style="background:#fce7f3;color:#1f2328;padding:1px 6px;border-radius:4px"><b>Mask</b></span> (pink rows) = audio replaced only on its audio intervals, frames only on its video intervals (± 1 s).  
<span style="background:#dcfce7;color:#1f2328;padding:1px 6px;border-radius:4px"><b>Placebo</b></span> (green rows) = the same segments moved elsewhere by one random shift (the same for audio and video), away from predictions and GT.  
**p(answer)** = probability of the model's original answer letter on the masked input.  
Only the 918 questions with at least one predicted interval. Parser permissive.

::: html assets/pred_mask.html height=auto

- **Removing what the model says it used lowers its confidence in its answer, and changes the answer much more often than the placebo.**
- **Holes of the same length elsewhere barely matter:** the effect comes from where the predicted intervals are, not from the input having holes.
- **Silence + black and noise give the same picture.**
- **B.G. is close to zero in every condition;** it drops a little with the mask.

## Sufficiency and necessity of the GT evidence ⚠️ provisional

**9 of 11 runs done: the two video-necessity rows are still running.**  
**Sufficiency** = we keep **only** the annotated evidence and replace the rest.  
**Necessity** = we replace **only** the evidence.  
Replacement: silence for audio, black frames for video, ± 1 s.  
**Placebo** (green) = the same lengths at random positions outside the GT.  
**p(GT)** = probability of the correct letter.  
**In brackets** = difference from the whole video; **\*** = its 95% CI (bootstrap over videos) excludes 0.  
1014 of 1027 questions (answered everywhere, placebo feasible), parser permissive.

**What is left visible**

::: html assets/sufficiency.html height=auto

**What is removed**

::: html assets/necessity.html height=auto

- **The evidence alone is enough, and better than the whole video:** the rest of the video seems to distract the model.
- **The two modalities complement each other, as EvaOmni intends:** the video evidence alone is as good as the whole video, the audio evidence alone is barely above the floor, together they are clearly better.
- **Even when the evidence is all that is left, the model barely points at it:** its video intervals move a little towards the evidence, its audio intervals do not, and both stay far from the GT.
- **Removing the GT audio costs a little, the placebo nothing;** video necessity pending.
