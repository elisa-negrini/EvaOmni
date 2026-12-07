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

# 1. Shape of the predicted intervals

How long are the intervals the model writes, and how many per question, compared with the GT?  
Run `qwen3omni_av_greedy_full_lp` (free output).  
Subgroup: the 924 questions answered with a natural end (loops excluded), video and audio separately.  
**Raw** = every interval the model (or the annotator) wrote counts once.  
**Merged** = intervals that overlap, touch or are at most 1 s apart count as one: [00:10,00:12][00:12,00:14] and [00:10,00:12][00:13,00:15] both become one interval.  
Each column is a histogram turned on its side: the bar length is the percentage, on one common scale per table.

## Interval length

::: html assets/interval_video_length.html height=auto

::: html assets/interval_audio_length.html height=auto

- **The model writes 1, 2 or 3 seconds almost every time**, for video and audio alike.
- **The GT is much longer and spread out:** no single length dominates, and a good share of the evidence lasts more than ten seconds.
- **Merging does not lengthen the predictions:** joining consecutive windows barely moves the distribution.

## Intervals per question

::: html assets/interval_video_count.html height=auto

::: html assets/interval_audio_count.html height=auto

- **One interval per question, for both model and GT:** the count is not where they differ, the length is.
- **The few predictions with many intervals are consecutive windows** (short loops that stopped by themselves): merged, they collapse to a single interval.
- **Merging leaves the GT practically unchanged:** annotated intervals almost never touch.

# 2. Format errors

Does the model write its answer in the format the prompt asks for, and where does it go wrong?  
Every output is checked top-down on three levels: the output as a whole, the JSON fields, the timestamps.  
**Valid** = the authors' strict parser accepts the output (same count as strict scoring in every run).  
**First error** = the first level-by-level error that makes the strict parser reject the output: one per question, so each bar sums to 100 %.  
**Every error** = all errors present in the output (a question can have several).  
**Not errors for the strict parser** = things the strict parser accepts but the prompt does not ask for.  
Subgroup: all 1027 questions of each run. The toggle switches between groups of runs. Hover a segment or a cell for the counts.

::: html assets/format_errors.html height=auto

- **Two errors explain almost everything:** timestamps written without the square brackets, and loops cut by max_tokens. The model never writes free text, broken JSON or wrong fields.
- **Constrained JSON removes the format problem:** apart from the inputs that are too long, practically every output is valid.
- **The field order decides how often the brackets are missing (free output):** with the video list first and the answer last the brackets are almost never missing; with the answer first followed by the audio list they are missing most often.
- **Less input, fewer format errors:** with everything masked the model rarely loops or drops brackets; when only the video evidence is kept (audio silent) it more often leaves the audio list empty.
- **One input only:** with audio only almost no output is valid, because the brackets are missing; with video only some intervals are a single time. These two runs are older and not deterministic.

# 3. Does the model avoid the masked part when it predicts the intervals?

When part of the audio is silenced or part of the frames are black, does the model point its evidence intervals only at what it can still hear and see? Ideally no predicted time falls inside the mask.  
Measure, in every cell: **% of the predicted time (audio or visual list) that falls inside the masked time** of that modality (mask ±1 s, silence / black frames).  
**With mask** = the intervals the model writes on the masked input.  
**Without mask** = the intervals the same model wrote on the intact input (reference run), measured against the same masked time: how much it pointed at that zone anyway.  
**Chance** = the masked share of the video: what intervals placed at random would give.  
Subgroup: per run, the questions answered without a loop, with a non-empty list for that modality and a mask that is not the whole video (about 600-800 of 1027).  
Reference: `qwen3omni_av_greedy_full_lp`. The video-only GT mask is an older run (`vmaskev-black_greedy_r1`, reference `qwen3omni_av_greedy_maxtok-2048`).  
In "Own predicted intervals masked" the mask is built on the reference's own intervals, so "without mask" is 100 % by construction.

::: table assets/pred_in_mask.csv highlight=Placebo

- **The model does not avoid the mask:** wherever the mask covers the evidence, a good part of the prediction still falls inside it, far above chance.
- **Masking its own intervals does not move it away:** in about a third of the questions the new prediction lies almost entirely inside the zone just silenced and blacked out.
- **Masking the evidence of one modality only changes little** compared with the intact input. The other modality is still intact there, so part of this can be justified.
- **When only a small part is kept, the predictions do not move towards it:** with only the GT kept, the share in the masked part is about the same as without masking. With random segments kept, only the visual list moves somewhat towards the frames that are left.
- **The placebo is almost never hit**, so the effect does not come from the measure itself.
