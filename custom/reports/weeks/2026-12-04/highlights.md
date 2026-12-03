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

## Masking the model's own intervals (audio + video together)

For each question we take the intervals the model itself predicted (free output run) and
replace them in the input: audio only on its audio intervals, frames only on its video
intervals (± 1 s). Then the model answers again. **Placebo** = the same segments moved
elsewhere by one random shift (the same for audio and video), away from predictions and GT.
**p(answer)** = probability of the model's original answer letter on the masked input.
Only the 918 questions with at least one predicted interval. Parser permissive.

::: table assets/pred_mask.csv

- **Removing what the model says it used lowers its confidence in its answer, and changes the answer much more often than the placebo.**
- **Holes of the same length elsewhere barely matter:** the effect comes from where the predicted intervals are, not from the input having holes.
- **Silence + black and noise give the same picture.**
- **B.G. is close to zero in every condition;** it drops a little with the mask.
