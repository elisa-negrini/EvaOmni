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

# 1. Grounding and where the evidence starts in the video (update)

Update of 2026-12-21, section 4: Qwen3-Omni without the real audio (second table, highlighted rows).

**Distance** = seconds between the predicted and the GT visual interval (0 if they touch).  
**GT starts at** = the minute of the video where the GT visual evidence starts.  
**Only the GT evidence visible** = everything else is silent and black, but the video keeps its length.  
Each column sums to 100%.  
Subgroup: Qwen3-Omni, video + audio, free output; the 799 questions with one GT and one predicted visual interval in both runs.

::: html assets/clock_omni.html height=auto

- **The earlier the GT evidence starts, the better the grounding,** with the whole video and with only the GT visible.
- **Audio gives the same picture.**

The same for other models and inputs, whole video, precise visual intervals only:

::: html assets/clock_models.html height=auto

**Video only** = the frames, no audio track.  
**Silent audio / noise audio** = the frames, with the whole audio track replaced by silence / noise.  
Subgroup: for each row, its questions with one GT and one predicted visual interval (counts per column on the right).

- **New: without the real audio, Qwen3-Omni places the visual evidence much worse when it starts in the first 2 minutes.** No audio, silence and noise give a similar result there.
- **New: the drop later in the video is there without audio too,** so the audio is not what causes it.
- **The same drop with PunctumOmni's code and for Punctum3.**
- **Qwen3-VL-8B hardly has it:** it also sees only the video, but stays almost as precise later on.

New: the same for the **audio** interval, against the GT audio evidence (here GT starts at = where the GT audio evidence starts):

::: html assets/clock_audio.html height=auto

Only the models that also predict audio evidence.  
Subgroup: for each row, its questions with one GT and one predicted audio interval.

- **The same drop for audio,** in all three models.

New: **visual and audio together**, Qwen3-Omni, our code, video + audio:

::: html assets/clock_joint.html height=auto

**Both** = the visual and the audio interval are both precise, each against its own GT.  
**Neither** = none of the two is precise.  
Each column sums to 100%.  
Subgroup: the 799 questions with one GT and one predicted interval in both modalities.

- **The two intervals are mostly right or wrong together:** cases where only one is precise are few.


# 2. How far apart are the GT audio and visual evidence?

Only the EVA-Omni annotations, no model. Follows 2026-12-21, section 2 (how much they overlap).  
**Distance** = seconds between the closest points of the GT audio and visual evidence of one question.  
**They overlap** = they share at least a moment, so there is no distance.  
**0–5 s apart** includes the ones that only touch.  
Each column sums to 100%.  
Subgroup: all 1027 questions (level 1: 436, level 2: 438, level 3: 153).

::: table assets/gt_av_distance_level.csv

- **When the audio and visual GT are separate, they are usually still close:** about half of these questions have them within 5 seconds.
- **Large distances are rare,** and more common in level 3.
- **Level 3 looks easier here than it is:** almost all its questions have several intervals, and only the closest pair counts. In 82% of them at least one interval neither overlaps nor touches anything in the other modality.

**Does it depend on the length of the video?**

Same table, with the questions grouped by the length of their video.  
Subgroup: all 1027 questions (0–4 min: 143, 4–6: 229, 6–8: 189, 8–10: 285, over 10: 181).

::: table assets/gt_av_distance_length.csv

- **No clear trend:** in longer videos the audio and visual GT are not clearly farther apart.

**How long are the videos in each level?**

**Box** = the middle half of the questions (first to third quartile).  
**Line** = median, written next to the box.  
**Dot** = mean.  
**Whiskers** = shortest and longest video.  
Subgroup: all 1027 questions; a video with several questions counts once per question.

::: html assets/video_length_level.html height=auto

- **The levels have videos of similar length,** so the larger distances in level 3 do not come from longer videos.


# 3. Does it matter where the evidence is, in short and long videos alike?

**GT starts at** = the minute of the video where the GT visual evidence starts.  
**Colour** = length of the whole video.  
**n** = number of questions in each bar.  
**Black lines** = 95% confidence interval.  
Qwen3-Omni, our code, video + audio, free output.

**Accuracy**

Subgroup: the 927 answered questions with one GT visual interval (few are level 3).

::: html assets/position_acc.html height=auto

- **We see no effect of the position on the accuracy:** no clear trend, for any video length.
- **Longer videos are a bit harder,** wherever the evidence is. The single bars are uncertain: this shows only with all the questions together.

**Grounding**

**Precise** = the predicted visual interval is at most 2 seconds from the GT.  
Subgroup: the 827 of those questions that also have one predicted visual interval.

::: html assets/position_grounding.html height=auto

- **The later the evidence, the worse the grounding, for every video length.**
- **It is mostly the position that counts, not the length:** when the evidence is in the first 2 minutes, short and long videos do equally well.

Not drawn: evidence at 4–6 min in videos under 5 min (7 questions).


# 4. Same questions, evidence moved to the first or to the last minute

Is late evidence harder to locate because of where it is, or are those questions harder in themselves?  
We cut each video once and paste the piece at the other end, so that the GT evidence falls in the first or in the last minute. Content, length and question stay the same.

**IoU audio / IoU visual** = mean IoU between the predicted and the GT interval, right or wrong answer alike.  
**C.G.** = the benchmark's metric: share of the GT intervals that the prediction overlaps, even slightly (mean of audio and visual), counted only when the answer is right.  
**Position / order questions** = the 99 questions that say "at the beginning / end of the video" (54) or "the first / second / last time" (45): the cut can make them false. Sorted by reading them.  
Subgroup: Qwen3-Omni, our code, video + audio, free output; the switch chooses all 1027 questions or the 928 without those.

::: html assets/gt_moved.html height=auto

- **It is the position:** the same questions are located much better when the evidence is early, and almost never when it is at the end.
- **When the evidence is at the end, the model points too early,** by about one minute (median).
- **This holds for levels 1 and 2.** In level 3 the grounding is close to zero wherever the evidence is.
- **The accuracy changes much less,** and clearly only in level 1. Section 3 did not show it: there, different questions were compared.
- **The position / order questions do not change the picture.**

**By where the evidence was in the original video**

The table of section 1 for the three versions of the video.

**Original GT start** = the minute where the GT visual evidence starts in the original video, also for the moved ones: a column always holds the same questions.  
**Distance** = seconds between the predicted and the GT visual interval (0 if they touch); for the moved videos, the GT is the moved one.  
Each column sums to 100%.  
Subgroup: the questions with one GT and one predicted visual interval in all three runs, so the numbers of the original video differ slightly from section 1.

::: html assets/gt_moved_clock.html height=auto

- **Questions with late evidence are not harder in themselves:** moved to the first minute, they are located almost as well as those that were already early.
- **Early evidence moved to the end gets lost:** the same questions that were located well are now mostly wrong.

**Why does a small difference remain between the columns?**

GT moved to the **first** minute: questions whose evidence was late are still 7.8 points below the early ones, at the limit of the uncertainty (95% CI: −0.2 to 15.9). The most likely reason is that the groups are not identical:

- **Longer videos:** late evidence needs a long video (median 529 s, against 343 s for the 0–2 min group), so the model has more to search through.
- **Slightly different questions:** more of them are level 3 (5% against 1%).
- **With these equal,** and also the length and the new position of the GT, the difference drops to about 1 point (95% CI: −7 to 10).

GT moved to the **last** minute: here it is mostly the length of the video.

- **In a short video the last minute is still early:** the moved evidence starts before minute 4 in 37% of the 0–2 min group, and in 1% of the over 4 min group.
- **With videos of at least 6 minutes only,** the two groups are almost equal: 5.0% and 2.4% precise.


# 5. The same videos in random order

Does the model follow the order of the video, or does it only look for the content?  
We cut each video into pieces of 10 seconds, frames and audio together, and put them in random order.

**A** = the pieces with the GT evidence stay in their place, all the others are shuffled.  
**B** = everything is shuffled, so the GT evidence moves too; the pieces of one GT interval stay together.  
Subgroup: Qwen3-Omni, our code, video + audio, free output, all 1027 questions.

#### 5.1 Ten examples

**Strip under each video** = its pieces: light green comes from the start of the original video, dark green from the end.

::: shuffled_examples assets/shuffled_examples.json

#### 5.2 Results

Metrics and position / order questions as in section 4.

::: html assets/shuffled.html height=auto

- **Shuffling costs little accuracy:** the drop is small but real, about 3 points (95% CI: 0.8 to 4.6 in A, 1.0 to 5.4 in B). With text only the accuracy is 8.3%.
- **With the evidence in place, the grounding does not change on average:** the model finds it as often as before, even if everything around is out of order.
- **In B the grounding drops, most likely because of the position:** the evidence ends up later on average. Where it stays in the same part of the video (0–2, 2–4 or over 4 minutes), the share of precise predictions does not change.
- **No clear difference between the levels,** not even for level 3.
- **What we cannot tell:** whether the small drop comes from the order or from the cuts, which break the speech every 10 seconds. The order inside each piece is intact.

#### 5.3 Where the evidence is, and where the model points

**Box** = the middle half of the questions; the white line and the number are the median.  
**Thin line** = from 5% to 95% of the questions.  
**GT** = start of the first GT visual interval. In A it is the same as in the original.  
**Model** = start of the first visual interval predicted.  
Subgroup: the 831 questions with a predicted visual interval in all three runs.

::: html assets/shuffled_box.html height=auto

- **In B the evidence moves later, but the model does not follow it all the way:** it keeps pointing earlier in the video.
- **The model tends to point too early in the original too;** the gap is widest in B.
- **In A the model points a bit earlier than in the original,** although the evidence has not moved: only the wrong predictions shift, the right ones stay where they were.
