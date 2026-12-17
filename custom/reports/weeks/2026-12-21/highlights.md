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

# 1. Punctum3: good grounding, wrong answer

**Punctum3** = Punctum3-Omni-SFT, their code, ≤64 frames (run `punctum3_sft` of the 2026-12-14 week).  
**IoU a / IoU v** = IoU of Punctum3's interval with the GT audio / visual evidence.  
**Mean IoU** = (IoU a + IoU v) / 2.  
Subgroup: questions answered wrong with mean IoU ≥ 0.3, 105 of 1027 (level 1: 55, level 2: 42, level 3: 8), best mean IoU first.

::: punctum_grounded_wrong run=punctum3_sft min_iou=0.3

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


# 3. Is the answer right more often when the grounding is good?

**Punctum3** = Punctum3-Omni-SFT; **Qwen3-Omni** = the model it was fine-tuned from. Both with PunctumOmni's code and prompt, ≤64 frames, one interval written before the answer.  
**IoU a / IoU v** = IoU of the predicted interval with the GT audio / visual evidence.  
**Mean IoU** = (IoU a + IoU v) / 2.  
**Acc.** = accuracy on the questions of that row only.  
Subgroup: all 1027 questions, parser permissive. Hover a bar for the 95% CI.

::: html assets/acc_by_iou_mean.html height=auto

The same, with the audio and the visual evidence taken separately:

::: html assets/acc_by_iou_audio.html height=auto

::: html assets/acc_by_iou_video.html height=auto

- **Accuracy is higher when the grounding is good, for both models:** it changes little below IoU 0.3 and is higher above it.
- **Good grounding is not enough:** even with IoU ≥ 0.5 both models are wrong on most questions.
- **Audio and video give the same picture.**
- **Few questions have good grounding,** above all for Qwen3-Omni: the two bottom rows are uncertain, and small differences between them should not be read.


# 4. Timestamp imprecision

Does the model write the wrong interval because it looks at the wrong moment, or because it writes the wrong timestamp for the right moment?  
**Timestamp imprecision** = the model points to the right moment, but writes the wrong minutes and seconds.  
**Distance** = seconds between the predicted and the GT visual interval (0 if they touch).  
**GT starts at** = the minute of the video where the GT visual evidence starts.  
**Only the GT evidence visible** = everything else is silent and black, but the video keeps its length: nothing to search, the model only has to write the timestamp.  
Each column sums to 100%.  
Subgroup: Qwen3-Omni, video + audio, free output; the 799 questions with one GT and one predicted visual interval in both runs.

::: html assets/clock_omni.html height=auto

- **The later the evidence, the less precise the timestamp,** even when there is nothing else to look at: this is timestamp imprecision, not an error in finding the evidence.
- **With the whole video there is also a search error:** many intervals are far from the GT, and most of these disappear when only the GT is visible.
- **Audio gives the same picture.**

The same for other models, whole video, precise intervals only:

::: html assets/clock_models.html height=auto

Subgroup: for each model, its questions with one GT and one predicted visual interval (counts per column on the right).

- **It is not our pipeline:** PunctumOmni's code gives the same drop, and Punctum3 has it too.
- **Qwen3-VL-8B hardly has it:** it is less precise at the start, but stays almost as precise later in the video.
- **Possible reason, to be tested:** Qwen3-VL gets the seconds written as text between the frames, Qwen3-Omni only through the position encoding. The two models also differ in other ways.


# 5. Does the model find the evidence in a long video?

**Whole video** = the normal input.  
**Only the GT evidence visible** = everything else silent and black, as in section 4.  
**Video** rows = the questions sorted by the length of their video and split into four groups of about the same size.  
Subgroup: Qwen3-Omni, free output, the 1023 questions answered in both runs, parser permissive.

::: html assets/search_acc.html height=auto

- **Showing only the evidence helps mostly in level 1,** less in level 2; in level 3 the difference is not significant.
- **With the whole video, accuracy drops as the video gets longer; with only the evidence visible it does not:** this suggests that in long videos the model loses the evidence, not just that the questions are harder.
- **Finding the evidence is not enough:** even with nothing else to look at, the model is wrong on more than half of the questions.
