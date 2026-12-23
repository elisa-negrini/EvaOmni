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
