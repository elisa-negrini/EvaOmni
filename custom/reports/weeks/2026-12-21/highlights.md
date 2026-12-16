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

# 1. Punctum3: right interval, wrong answer

**Punctum3** = Punctum3-Omni-SFT, their code, ≤64 frames (run `punctum3_sft` of the 2026-12-14 week).  
**Hit** = IoU ≥ 0.3 between Punctum3's interval and the GT audio or visual evidence.  
**Subgroup** = questions with Hit and Acc. = 0: 141 of the 211 questions with Hit.  
**Error type** = assigned by hand from the question, the options and the GT evidence descriptions; frames checked for the examples. One type per question.

::: table assets/punctum_hit_wrong_types.csv

- **No single cause:** the errors spread over all types. The largest share is in the right scene, with an option that differs in one detail.
- **Hard distractors:** Punctum3 picks the distractor closest in wording to the correct option much more often than chance. Qwen3-Omni gets few of these questions right, and often gives the same wrong letter.
- **The 4-option format does not help here:** with 4 options Punctum3 is close to chance on these questions.
- **Some items are flawed:** two options describe the same correct answer, or the GT evidence contradicts the GT answer. These are errors of the benchmark, not of the model.

## Examples

**Wrong speaker** (qa 789). "I don't own a private jet…": GT = the bearded man in the grey suit, who speaks at the start and end of the strip. Punctum3 = the curly-haired man with the red scarf, on screen for a moment.
::: image assets/punctum_hw_qa789.png

**Wrong detail** (qa 62). After "He's also at work": GT = boy in red t-shirt and blue shorts, another boy's back on the left. Punctum3 = the same scene with "black shorts". The shorts are dark navy.
::: image assets/punctum_hw_qa62.png

**Different event** (qa 395). When someone says "No" several times: GT = a hockey player smashes his phone screen. Punctum3 points to this clip, then answers "a cow attacks the campsite of two people".
::: image assets/punctum_hw_qa395.png

**Flawed item** (qa 254). "Yes, Australia…": GT = "bearded man wearing a black suit". Punctum3 = "man with messy curly hair and stubble, dark suit, red scarf, glass of wine". Both describe the man speaking here. The same happens in two other questions on this video (qa 205, 466).
::: image assets/punctum_hw_qa254.png

# 2. How much do the GT audio and visual evidence overlap?

Only the EVA-Omni annotations, no model.  
**IoU** = |audio ∩ visual| / |audio ∪ visual| of the GT evidence of one question (union of its intervals).  
**Identical** = IoU = 1, the same time span.  
**One inside the other** = the shorter one lies entirely inside the longer.  
**Partly overlapping** = they overlap, but neither lies inside the other.  
**Separate** = no overlap, IoU = 0.  
Subgroup: all 1027 questions (every question has both an audio and a visual GT).

::: table assets/gt_av_overlap.csv

::: html assets/gt_av_overlap_iou.html height=auto

- **Audio and visual GT coincide in only about a third of the questions;** in another third one lies inside the other, mostly the audio inside a longer visual span.
- **The level decides:** in level 1 the two almost always share the same moment, in level 3 almost never.
- **Separate GT are rare overall,** but common in levels 2 and 3.
- **So one interval for both modalities** (Punctum3, or our model's identical audio and video intervals) fits most level-1 questions, but must miss one of the two GT where they are separate.
