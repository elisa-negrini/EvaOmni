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
Tables built by scripts/replication.py and scripts/gt_mask.py.
-->

# 1. Replication

## Our runs vs the paper

Qwen3-Omni-30B-A3B-Instruct, video + audio, all 1027 questions, model card settings
(greedy for evaluation; the vLLM snippet's sampling as second option), free output, same prompt as the paper.  
**strict** = the authors' parser (the whole answer is discarded if the JSON is not exactly in format);
**permissive** = the authors' fallback that also reads the letter from imperfect output. The paper does not say which one it used.

::: html assets/replication.html height=auto

- **Accuracy depends on the parser: strict is below the paper, permissive above it.** The paper's number falls between the two.
- **Grounding (C.G., B.G.) is higher than the paper's with both parsers.**
- Greedy and sampling give about the same scores.
- Chance is 12.5% (8 options), but always answering A already scores close to our strict accuracy: the correct letters are unbalanced.

## Constrained JSON output (same prompt)

With free output many timestamps lack the brackets and some answers loop until the token limit,
so the strict parser discards them. vLLM structured outputs force the JSON format the prompt asks
for; the prompt is unchanged. Greedy, all 1027 questions. Not part of the replication.

::: html assets/json_output.html height=auto

- **With JSON almost every answer is readable by the strict parser, and nothing is cut at the token limit.**
- **Strict accuracy rises to the permissive level:** with free output the letter was often right, only the format was wrong.
- Grounding (C.G., B.G.) also improves.
- C.G. and B.G. are the same with both parsers in these two runs, so they are shown once.

## Modality ablation: one input only

*Updated 2026-12-09 with the deterministic runs (E4); the first, non-deterministic runs gave the same picture.*  
The missing input is omitted (no black frames, no silent track) and the repository's prompt for
that input is used. Greedy, all 1027 questions, parser permissive, free output and constrained JSON.  
**paper, both runs** = the paper's rule for Table 6(d): a question counts only if it is right in two runs. Our runs are deterministic, so for us it equals the accuracy.  
The paper has no such number for video + audio and text only.

::: html assets/ablation.html height=auto

- **Audio alone gives more than video alone, as in the paper;** both are above the paper's numbers.
- **Both are well below video + audio:** the questions need both inputs.
- **Text only is below chance:** expected, since the authors used Qwen3-Omni itself to remove the questions answerable from one input alone (App. A.4).


# 2. Masking the GT evidence

For each question we replace part of the input with the annotated (GT) evidence removed, and let
the model answer again. Everything else is as in the baseline (free output, greedy, max_tokens 2048).  
<span style="background:#fce7f3;color:#1f2328;padding:1px 6px;border-radius:4px"><b>GT masked</b></span> (pink rows) = the GT intervals of that modality (± 1 s) replaced.  
<span style="background:#dcfce7;color:#1f2328;padding:1px 6px;border-radius:4px"><b>Random segments</b></span> (green rows) = the same number of segments with the same lengths, placed at random outside the GT (control).  
**Acc. vs random** = GT masked minus random with the same fill, paired on the same questions;
McNemar: \*\*\* p < 0.001 in both repeats.  
All 1027 questions, parser permissive, mean of two repeats per condition.

## Audio: GT audio intervals replaced by silence or noise (frames untouched)

::: html assets/gt_mask_audio.html height=auto

- **Removing the GT audio lowers accuracy; removing the same amount of audio elsewhere does not.**
- Noise hurts a little more than silence.

## Video: GT frames replaced by black or noise frames (audio untouched)

::: html assets/gt_mask_video.html height=auto

- **Removing the GT frames lowers accuracy more than removing the GT audio**; random frames again change nothing.
- Black vs noise should not be compared directly (noise frames are far from natural images); each one is compared with its own random control.
- Grounding (C.G., B.G.) also drops with the GT masked, more for video.

## Accuracy by level

Acc. in %, in brackets the difference from the baseline in points. Parser permissive, mean of two repeats.

::: html assets/gt_mask_levels.html height=auto

- **Audio: the drop is spread over all three levels.**
- **Video: almost all of the drop is on Level 1;** Levels 2 and 3 move little.
- The random segments stay close to the baseline on every level.

Caveat: these runs are from before the determinism fix (2026-12-01), so the two repeats differ a little; the differences above are larger than that.
