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
Subgroup: all 1027 questions of each run. The toggle switches between groups of runs (including the E4 runs and Qwen3-VL-8B, sections 4 and 5). Hover a segment or a cell for the counts.

::: html assets/format_errors.html height=auto

- **Two errors explain almost everything:** timestamps written without the square brackets, and loops cut by max_tokens. The model never writes free text, broken JSON or wrong fields.
- **Constrained JSON removes the format problem:** apart from the inputs that are too long, practically every output is valid.
- **The field order decides how often the brackets are missing (free output):** with the video list first and the answer last the brackets are almost never missing; with the answer first followed by the audio list they are missing most often.
- **Less input, fewer format errors:** with everything masked the model rarely loops or drops brackets; when only the video evidence is kept (audio silent) it more often leaves the audio list empty.
- **One input only (free output):** with audio only or video only most outputs are invalid, almost always because of the brackets; with video only some intervals are also a single time. Constrained JSON fixes it.
- **Whole modality masked (free output):** with the frames black the model drops the brackets almost every time, as with audio only.
- **One list asked:** with the answer last the brackets are missing far less often than with the answer first, for both the video and the audio list.
- **Qwen3-VL-8B practically never drops the brackets:** its only frequent error is the loop. With the video + audio prompt it sometimes leaves the audio list empty, as if admitting that it cannot hear.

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


# 4. Modalities (E4)

Deterministic Qwen3-Omni runs, greedy, each with free output and with constrained JSON (toggle in every widget). Every widget has the plot and the table.

## One input available: omitted or blanked?

**Omitted** = the other input is not given at all, and the prompt for the remaining input is used (as in the ablation of 2026-11-23).  
**Blank** = the other input is given, but replaced whole by silence or black frames; the video + audio prompt without the list of that input.  
**Noise** = the same, with noise instead of silence or black frames.  
Text only, blank = audio silent and frames black, with the full video + audio prompt (E3 run, free output only).  
Subgroup: all 1027 questions, parser permissive.

::: html assets/modality_ladder.html height=auto

- **Blank or noise is almost the same as omitted:** the model treats an empty input much like a missing one, with a small extra cost.
- **Audio alone stays above video alone** however the other input is removed.
- **Each input alone is far below the two together;** text alone is below chance.

## Does the model combine audio and video?

Each question was run three times: with the audio alone, with the video alone, and with both.  
We group the questions by the first two runs and look at the third.  
**Right with audio alone** = right in the run that gets only the audio; the same for video.  
**% of all** = share of all questions. The table and the diagram use these same numbers: each group = right with audio + video + wrong with audio + video.  
**In brackets** = the same, within the group (of the group's questions, the share right or wrong with audio + video).  
**Diagram** = three sets: right with audio alone (blue), with video alone (orange), with audio + video (green). Click a row: its group is coloured, dark where audio + video is right too, light where it is wrong; in brackets the shares within the group.  
**Second table** = only the questions wrong with audio alone AND with video alone, by what the model answers with audio + video.  
**Repeats the wrong answer** = gives the same wrong option as the run with audio alone or the one with video alone.  
**New answer** = an option that neither of those two runs chose.  
Subgroup: the questions answered in the three runs, parser permissive.

::: html assets/complementarity.html height=auto

Numbers in brackets: free output, row and column of the tables (constrained JSON is similar).
- **On the questions wrong with either input alone, the model with both inputs mostly repeats one of the two wrong answers.**  
  (second table, row "repeats the wrong answer": 75.9% of the group)
- **When it gives a new answer, it is right about half the time, far more than a random pick.** So it does combine the inputs, but only on a small part of the questions.  
  (second table: new answer right 12.9% vs new answer wrong 11.1% of the group; a random pick among the options left would be right 15.5% of the time; right with audio + video and with neither input alone: 9.0% of all questions)
- **The accuracy with both inputs comes mostly from questions that one input already solves**; combining the inputs adds a smaller part.  
  (first table, column "right with audio + video (% of all)": 6.3 + 7.7 + 6.7 = 20.7 from the three groups that one input solves, 9.0 from the last group, 29.7 in all)
- **When one input alone is enough, adding the other loses that answer quite often.** Some of those single-input answers were lucky guesses, so not every loss is a real mistake.  
  (first table, column "wrong with audio + video (% of all)": 5.9 when only audio was right, 3.5 when only video was right, 0.4 when both were; within the group 43.2% and 34.3% lost)

## Necessity: removing the GT evidence or a whole modality

*Moved here from the 2026-12-04 week and completed with the whole-modality runs (E4).*  
**GT** rows = only the annotated evidence replaced (silence for audio, black frames for video, ± 1 s).  
**Placebo** (green) = the same lengths at random positions outside the GT.  
**Whole** rows (dark pink) = the whole modality replaced; the prompt does not ask for its list, so its IoU, Hit and B.G. are "–".  
**Only** rows (purple) = the modality not given at all (audio only, video only; E4), for comparison with the whole rows above them; the prompt is the repository's one for that input.  
**p(GT)** = probability of the correct letter, read after the reference's own text before its answer.  
**†** = p(GT) read on the run's own answer, as in the reference row: those runs have no forced readout.  
**In brackets** = difference from the whole video; **\*** = its 95% CI (bootstrap over videos) excludes 0.  
Subgroup: the questions answered everywhere with a feasible placebo; parser permissive; free output.

::: html assets/necessity.html height=auto

- **Removing the GT evidence costs a little, the placebo nothing,** for audio and for video alike.
- **The GT video frames weigh more than the GT audio:** blacking them out costs more accuracy, and the video intervals and the balanced grounding (B.G.) drop clearly, while the audio intervals barely move.
- **Removing a whole modality costs far more than removing its GT evidence:** the model uses audio and video well beyond the annotated moments.
- **Losing the audio costs more than losing the video.** Silence or noise, black or noise: practically the same.
- **Without the audio, the video intervals get worse too, and without the frames the audio intervals:** the model places each list with the help of the other modality.
- **Not giving a modality at all costs about as much accuracy as replacing it, but the intervals of the other modality get even worse:** probably because silent audio or black frames still give the model a timeline. The prompt also differs (the one for a single input), so the comparison is not exact.

## Asking for one evidence list only

**Both lists** = the video + audio prompt, in the four field orders of 2026-12-04 (ans = answer, v = video list, a = audio list).  
**Video list only / Audio list only** = the prompt asks for the answer and one list, answer first or last.  
Audio and video are always both given.  
Subgroup: the questions answered in all eight runs. Intervals read with the tolerant parser (timestamps without [ ] accepted), so format errors do not count as wrong localisation.

::: html assets/one_list.html height=auto

- **Asking for one list does not change the accuracy.**
- **Nor does it localise that modality better:** a list asked alone is placed no better than the same list asked together with the other.
- **The order matters a little more:** with the audio list written before the video list both lists come out slightly better. The differences are small.


# 5. A model that cannot hear: Qwen3-VL-8B (E5)

`Qwen/Qwen3-VL-8B-Instruct`: no audio input at all. Same frames and the same number of video tokens as Qwen3-Omni, deterministic, free output and constrained JSON (toggle).

## Same input, two models

**Video + audio prompt** = the prompt asks for both lists. Qwen3-VL gets only the frames; Qwen3-Omni gets the frames and the audio.  
**p(answer)** = mean probability of the chosen letter.  
Subgroup: all 1027 questions, parser permissive.

::: html assets/vl_vs_omni.html height=auto

- **Video only: the smaller Qwen3-VL is a little more accurate than Qwen3-Omni and localises much better.**
- **Text only: the two are at the same level,** below chance.
- **With the audio, Qwen3-Omni pulls far ahead:** on this benchmark the audio is what makes the difference.
- **Qwen3-VL is more confident than Qwen3-Omni,** even where it is not more accurate.

## The audio grounding of a model that cannot hear

**Hears the audio** = Qwen3-Omni's audio list, with video + audio input.  
**Video intervals copied as audio** = Qwen3-Omni's video list used as its audio list.  
**Cannot hear** = Qwen3-VL's audio list, written from the frames only.  
**GT video copied as audio** = the GT video evidence used as the audio prediction (no model): how much of the GT audio evidence it already covers.  
**Twins** = audio and video lists almost the same (IoU ≥ 0.8).  
Subgroup: the questions answered by both models. Intervals read with the tolerant parser.

::: html assets/deaf_audio.html height=auto

- **A model that cannot hear still gets audio grounding,** about as much as Qwen3-Omni copying its own video intervals.
- **Hearing does help the audio list:** Qwen3-Omni's own audio intervals are clearly better than its copy, though still far from the GT.
- **B.G. barely tells hearing from copying:** Qwen3-Omni has the same B.G. with its own audio list or with the copy, and the deaf model is not far below. B.G. takes the worse of the two lists, and Qwen3-VL's better video list makes up for much of its audio.
- **The GT audio and video evidence overlap a lot:** the GT video evidence alone would already hit the GT audio evidence in most questions. On this benchmark a good part of the audio grounding can be earned without listening.
- **Qwen3-VL writes twins almost always.**

## Do the two models get the same questions right? (video only)

Subgroup: the questions answered by both models, video-only prompt, parser permissive.

::: html assets/vl_agreement.html height=auto

- **They get different questions right:** few questions are right for both, and each model has about as many of its own.
- **When both are wrong they often pick the same wrong letter,** far more often than chance: a shared pull of some options or of the frames.


# 6. Related work: TGR models that also use audio

**TGR** = a model that points to the evidence in time and then answers, as in Yan et al.  
**Single-turn** = it writes the interval(s) in its output, then the answer.  
**Multi-turn** = it cuts a segment, watches and listens to it again, then answers.  
**Reliance** = whether the answer really depends on the interval the model points to (Yan et al. measure it; none of the works below does).

| | PunctumOmni | OmniVideo-R1 | OmniReasoning | OmniReasoner | OmniSeek (withdrawn) |
|---|---|---|---|---|---|
| Type | single-turn: one interval, then the answer | single-turn: interval + description pairs, then the answer | single-turn: time-stamped clues in the reasoning, then the answer | multi-turn: zoom on one interval, then the answer | multi-turn: an agent picks whether to look or listen, and where |
| Base model | Qwen2.5-Omni-7B, **Qwen3-Omni-30B-A3B-Instruct**, MiniCPM-o-4.5 | **Qwen3-Omni-30B-A3B** | **Qwen3-Omni-30B-A3B-Thinking** | Qwen2.5-Omni-7B | not stated |
| Separate audio and video intervals | no, one interval | no, joint intervals | only in the training data and benchmark; the model's output cites moments in the text, without separate intervals | no, the segment holds audio and video together | unclear |
| Training | SFT; RL (GRPO) only on Qwen2.5-Omni | RL (GSPO), two stages | SFT + RL + per-modality self-distillation | SFT + GRPO | SFT + RL, two stages |
| RL reward | answer + tIoU + answer × tIoU + format | answer + format + a judge model on the segments + bonus when audio + video beats one modality; no IoU | answer only; the audio and visual clues only spread the advantage over the answer tokens | answer + format, no IoU | not detailed |
| Reliance measured | no | no, only indirect ablations | not in the abstract | only one deletion, without a random control | no |
| Public weights | yes: Qwen2.5-Omni (SFT, RL, SFT + RL), **Qwen3-Omni SFT (since 2026-12-09)**, MiniCPM-o SFT | not found | not found; the paper links a GitHub repository | yes (Rocky131/OmniReasoner-7B, no model card), code on GitHub | no: paper withdrawn by the authors (possible issue in the training data) |
| Paper | [Radman 2026](https://doi.org/10.48550/arXiv.2612.05855) | [Chen 2026](https://doi.org/10.48550/arXiv.2602.05847) | [Lin 2026](https://doi.org/10.48550/arXiv.2609.39490) | [Chen 2026](https://doi.org/10.48550/arXiv.2607.19339) | [Wang 2026](https://doi.org/10.48550/arXiv.2610.02181) (not read in full) |

- **Audio-video TGRs exist, but they are few and all from 2026.** None of the TGRs analysed by Yan et al. takes the audio: they all work on video only.
- **They fall into Yan's same two families:** single-turn and multi-turn.
- **Three of them start from Qwen3-Omni,** the model we test.
- **None gives separate audio and video intervals in its output,** which is what our benchmark asks.
- **None measures reliance as Yan et al. do:** whether audio-video models really use the interval they point to is still an open question.
- **PunctumOmni already evaluates on EVA-Omni,** with our metrics: its one interval is copied to both the audio and the video list. The paper reports a higher EVA-Omni score for its Qwen3-Omni model than for Qwen3-Omni itself.
- **Next step: test Punctum3-Omni-SFT on our setup,** first with its own code (to reproduce the paper), then in our pipeline with the E3 masking runs, to measure its reliance.

# 7. PunctumOmni on EVA-Omni

**Punctum3-Omni-SFT** = Qwen3-Omni-30B-A3B-Instruct fine-tuned by PunctumOmni to write one evidence interval, then the answer (trained on 4-option questions).  
**Their code** = PunctumOmni's own evaluation code (transformers, greedy), with their prompt.  
**Our code** = our pipeline (vLLM, deterministic).  
**One interval** = their prompt: "Evidence: [MM:SS - MM:SS]", then "Answer: X"; the interval is used as both the audio and the video list.  
**Two lists** = our prompt, with separate audio and video interval lists (JSON or free output); by default the answer comes first, "evidence first" = audio list, video list, then the answer.  
**≤64 frames** = their default: at most 64 frames per video, about one every 6 s on our videos.  
**1 FPS** = all frames at 1 FPS, as in our runs.  
**IoU a / IoU v** = mean IoU of the predicted audio / video intervals with the GT, not multiplied by correctness.  
**Hit a / Hit v** = % of questions with that IoU ≥ 0.3.  
All runs scored with our scorer, parser permissive.

**In short:**
- Punctum3 localises better than Qwen3-Omni, but answers fewer questions right, partly because it prefers the first four letters.
- Masking the interval Punctum3 points to changes its answer only when that interval covers the GT evidence: like plain Qwen3-Omni, it relies on the evidence, not on the interval it writes.
- The best Qwen3-Omni accuracy so far is our code with their plain-text prompt, and it comes from the wording, not from asking for one interval; the best grounding is still our JSON prompt with two lists and the evidence first.

## 7.1 Code, frames or prompt?

Subgroup: all 1027 questions, failed answers count 0.

::: table assets/punctum_setup.csv highlight=Punctum3

- **We reproduce the paper:** with their own scorer Punctum3's EVA-Omni "Mean" comes out close to the value in their paper.
- **Frames explain most of the gap between their code and ours:** going from ≤64 frames to 1 FPS, with their code, raises Qwen3-Omni's accuracy and its grounding, both significantly.
- **The engine matters less:** with the same frames and prompt, our code gives significantly higher accuracy, the same video grounding and slightly lower audio grounding.
- **Their one-interval prompt gives the highest accuracy in our own pipeline,** significantly above our JSON and free-output runs.
- **Its grounding is not better than our evidence-first JSON prompt:** it beats our default prompts (answer first), but our two lists with the evidence first localise as well or better.
- **Punctum3 localises better than Qwen3-Omni in every setup,** on video most of all, but answers fewer questions right.
- **More frames do not help Punctum3:** at 1 FPS its accuracy and grounding do not change significantly; it was trained with ≤64 frames.

**One list or two?** Only the wording and the number of interval lists change.  
**Their wording** = their plain-text prompt, asking for one "Evidence:" line, or for an "Audio evidence:" and a "Visual evidence:" line.  
**Our wording** = our JSON prompt, with one "evidence" field, or separate audio and video fields.  
**Same audio and video interval** = % of questions where the audio and video predictions are identical and not empty.  
The two prompts, each in its one-list version, with the lines that change for two lists:

::: html assets/punctum_prompts.html height=auto

Subgroup: Qwen3-Omni (not Punctum3), our code, 1 FPS, evidence always written before the answer; all 1027 questions.

::: table assets/punctum_lists.csv

- **The number of lists does not change accuracy,** with either wording.
- **The wording does:** with one list, their plain-text prompt is significantly more accurate than our JSON; with two lists the gap is smaller and not significant.
- **Two lists localise better, mostly with our JSON wording:** there both IoUs and B.G. rise significantly; with their wording only the audio IoU does.
- **Even when asked for two lists, the model mostly writes the same interval for audio and video.**
- **So their prompt's higher accuracy comes from how it is written, not from the single interval; for grounding, two lists with the evidence first remain the best choice.**

## 7.2 Why is Punctum3's accuracy low compared to its grounding?

Subgroup: their code, ≤64 frames, all 1027 questions.

::: table assets/punctum_letters.csv

**Reversed order** = the same 8 options listed from H to A (the correct letter changes accordingly).  
**4 options** = the correct option plus 3 random distractors, the correct letter drawn uniformly from A–D (Punctum3's training format). Chance is 25%, not 12.5%, so accuracy rises for both models: compare the two models within the same format, not the 4-option rows with the 8-option rows.

::: table assets/punctum_options.csv highlight=Punctum3

- **Punctum3 prefers the first four positions:** it answers A–D far more often than the correct letters would justify, and when the options are reversed the questions it gets right swap sides with them. Plain Qwen3-Omni has no such preference.
- **The letter preference is not the whole story:** if the format mismatch alone explained the gap, Punctum3 would catch up with Qwen3-Omni in its own training format. With 4 options it is still significantly less accurate, while its video intervals stay clearly better.

## 7.3 Does Punctum3 use the interval it points to?

**Own interval masked** = the interval the model wrote on the whole video (pad 1 s) made silent and black, then the question asked again.  
**GT evidence masked** = the same for the GT audio and video evidence.  
**Placebo** = the same masked lengths moved elsewhere in the video by one random shift.  
**Answer changed** = % of questions whose answer letter differs from the whole-video answer.  
**Whole video (reference)** = the same runs as in 7.1 and 7.2, on this subgroup only.  
Audio and frames are masked together, since Punctum gives one interval for both.  
Subgroup: their code, ≤64 frames; per model, the questions where its own interval and both placebos exist. In brackets the difference from the whole video; * = 95% CI (bootstrap over videos) excludes 0.

::: table assets/punctum_reliance.csv highlight=masked

- **Masking the GT evidence hurts both models much more than its placebo:** both really use the evidence.
- **Masking their own interval hurts less than masking the GT,** and for plain Qwen3-Omni the accuracy drop is not significant. Its intervals are shorter, so it loses less video.
- **The placebos change few answers and barely move accuracy,** so the effect comes from where the mask is, not from masking as such.

Split by whether the own interval overlaps the GT evidence (same questions and runs as above):

::: table assets/punctum_reliance_split.csv

- **When the own interval covers the GT, masking it costs a lot, for both models.**
- **When it misses the GT, masking it does not lower accuracy,** and changes only a few more answers than the placebo.
- **So Punctum3 relies on the evidence, not on the interval it writes:** the fine-tuning made its intervals land on the GT more often, but when they are wrong the answer comes from somewhere else, as for plain Qwen3-Omni.
- **Their code repeats itself:** rerunning Punctum3 on the first 200 questions gave identical outputs, so these differences are not rerun noise.
- **Limit:** with ≤64 frames a mask of a few seconds removes only one or two frames, so these runs measure mostly the audio.
