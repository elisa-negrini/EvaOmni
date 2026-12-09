---
meeting: 2026-12-14
from: 2026-12-05      # day after the previous meeting
title:             # one line, filled in when the week takes shape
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

### 2026-12-04 · 📊 Result — Why are the predicted intervals so short?
- Run: `qwen3omni_av_greedy_full_lp` (free output). Script: `scripts/interval_lengths.py qwen3omni_av_greedy_full_lp` (tolerant parser: timestamps with or without brackets).
- Subgroup: the 924 answered questions that end naturally (99 loops excluded, 4 prompt_too_long).

| | predicted, visual | GT, visual | predicted, audio | GT, audio |
|---|---:|---:|---:|---:|
| median interval length (s) | 2 | 6 | 2 | 4 |
| intervals of 3 s or less (%) | 88 | 27 | 84 | 44 |

- The model almost always gives one interval per modality, even when the GT has several (counting and multi-hop questions).
- The predicted length hardly follows the GT length: for GT evidence of 20 s or more the model still writes about 3 s.
- In two thirds of the questions the audio and visual lists are identical.
- Most predicted intervals lie entirely outside the GT. When one lies inside a long GT it tends to sit in its first half.
- The loops are the only chunk-by-chunk behaviour: consecutive 1-5 s windows ([02:11,02:12], [02:13,02:14], ...) until max_tokens.
- Reading: no chunk scan. The model writes the letter first, then one start time (a pointer to one moment) and an end time a few seconds later. Time reaches it only through TMRoPE positions (no textual clock). The prompt's "precise and minimal" pushes it further towards short intervals.

### 2026-12-04 · 📊 Result — Distributions of interval length and count (predicted vs GT)
- Run: `qwen3omni_av_greedy_full_lp`. Script: `scripts/interval_distributions.py` (writes the tables in `assets/interval_*`).
- Subgroup: the 924 answered questions that end naturally (loops excluded), audio and video separately.
- Raw: each listed interval counts once.
- Merged (touch): intervals that overlap or touch ([00:10,00:12][00:12,00:14]) count as one.
- Merged (gap ≤ 1 s): also [00:10,00:12][00:13,00:15] counts as one (at 1 fps this is consecutive too).

| | pred video | GT video | pred audio | GT audio |
|---|---:|---:|---:|---:|
| median length, raw (s) | 2 | 6 | 2 | 4 |
| intervals of 3 s or less, raw (%) | 88 | 27 | 84 | 44 |
| questions with exactly 1 interval, raw (%) | 93 | 94 | 95 | 92 |
| questions with exactly 1 interval, merged gap ≤ 1 s (%) | 97 | 94 | 98 | 92 |

- Predictions: 1, 2 and 3 s together make up almost all intervals. Longer ones are rare.
- GT: lengths spread from 2 s to over 30 s, with no single dominant value.
- Consecutive predicted intervals among valid answers are rare. Almost always they are 1 s apart rather than touching. They are short loops (a run of 2-3 s windows) that stopped by themselves.
- Merging leaves the GT practically unchanged. For predictions it removes most multi-interval answers but leaves the lengths short.

### 2026-12-04 · 💡 Decision — Interval-shape tables in the 2026-12-14 highlights
- The two analyses above were moved here from the 2026-12-04 diary (done after that meeting's material was ready), with their scripts.
- highlights.md, section "Shape of the predicted intervals": four tables (video/audio × length/count), one HTML asset each, with a horizontal bar in every cell on one common scale per table, so each column reads as a sideways histogram.

### 2026-12-04 · 📊 Result — Format errors on three levels, 22 runs
- What: every output classified top-down: output (no output, cut by max_tokens, free text, broken JSON, JSON + text) → fields (answer not a letter, list missing, item not {"time"}) → timestamps (not mm:ss, single time, end ≤ start, no [ ]). Per question the first blocking error (exclusive) and every error present; plus deviations the strict parser accepts (code fence, extra keys, empty list, letter not among options, interval past video end).
- Script: `scripts/format_errors.py` → `assets/format_errors.{html,csv}`; highlights section "Format errors" (toggle: output format, field order free / JSON, altered input, one input only).
- Check: "valid" equals the strict parser's count in all 22 runs.
- Subgroup: all 1027 questions per run.
- Outcome: only two errors matter, missing brackets and loops; no free text, broken JSON or field errors in any run. Constrained JSON is practically always valid. In free output the field order changes the bracket errors a lot (fewest: v, a, ans; most: ans, a, v). Audio-only (old run) is almost never valid because of the brackets.

### 2026-12-07 · 📊 Result — Under masking, does the model predict intervals inside the masked part?
- Question: when part of the input is masked, are the predicted intervals chosen among the masked segments or among the intact ones? Ideally only the intact ones.
- Script: `scripts/pred_in_mask.py` (permissive parser; for each masked modality: share of the predicted time inside the masked time; compared with chance, i.e. the masked share of the video, and with the unmasked reference's predictions on the same masked time).
- Subgroup: per run, the questions answered without a loop, with a non-empty predicted list for that modality and a mask that is neither empty nor the whole video (about 600-800 of 1027).
- Outcome:
  - Masking the GT evidence (audio or video alone): the model still puts a good part of its prediction in the masked zone, far above chance and only a little below the unmasked model. The other modality is intact there, so this can partly be justified.
  - Masking its own predicted intervals (audio and video together): about 40% of the predicted time falls again inside the masked zone, against about 1.5% by chance; about a third of the questions keep the prediction almost entirely inside the mask.
  - Keeping only the GT evidence: the predictions do not move towards the kept part. The share inside the kept part is the same as without masking.
  - Keeping only random segments: the visual predictions move a little towards the kept frames. The audio predictions stay almost all in the silent part.
  - Random masks (placebo) are almost never hit, so the effect is not an artefact of the measure.
- Takeaway: the predicted intervals do not take the mask into account. The model does not choose only among the intact segments.
- Highlights: section 3 "Does the model avoid the masked part when it predicts the intervals?" (`assets/pred_in_mask.csv`, written by the script).

### 2026-12-07 · 🐛 Fix — E4 runs requeued after the coruscant reboot
- E4 = the runs queued on 2026-12-04 (previous diary, `2026-12-04/diary.md`, E4 entries). Friday 2026-12-04 16:28 coruscant was rebooted (driver fixed: kernel module and libraries both 595.112.07, 4 GPUs free). The reboot killed both gate jobs (signal 15, state FAILED, not requeued), so Slurm cancelled all 22 dependent runs.
- Since then Slurm keeps the node **down** ("Node unexpectedly rebooted"): an admin has to resume it (`scontrol update NodeName=coruscant State=RESUME`). No job can start until then.
- Requeued, same two lanes and runs (still at most 2 GPUs):
  - Lane A: gate 101041, then 101042-101051 (v / a / t free and json, then askv).
  - Lane B: gate 101052, then 101053-101064 (whole masking, then aska).
- The gate's determinism check now really matters: the user-space driver changed from 595.91.07 (all runs until 2026-12-03) to 595.112.07. If the reruns are not bit-identical, the gate fails and the full runs are cancelled.
- The no-root workaround (595.91.07 libraries for our jobs only) was not used: the downloaded installer and `nvidia_compat.sh` are deleted.

### 2026-12-07 · 📊 Result — E4 gates passed, full runs started
- Node resumed; gates started 12:25. Both PASS:
  - Determinism with the new driver 595.112.07: the reruns of `qwen3omni_av_greedy_check50_mns4` and `qwen3omni_av-maskall_greedy_check50_lp` are bit-identical to the originals (595.91.07). So E4 runs are comparable with all earlier deterministic runs.
  - check50 tests answer 50/50 with readable output: json for a / v / t, free a / v, whole audio / video masked with noise and the dropped field (free and json).
  - a / v free with max_num_seqs 1 = 8 (bit-identical).
- Full runs started 12:57 (lane A, `v-json`) and 13:17 (lane B, `amaskall-silence-free`).
- Test runs to delete after the full runs (never committed): `*_check50_mns4_repro`, `*_maskall_greedy_check50_lp_repro`, the E4 `*_check50_lp` and `*_check50_lp_mns1` runs.

### 2026-12-07 · 💡 Decision — Test runs are never committed; removed those already done
- Rule: test runs (check10 / check50, repro, audits, environment tests) never go into a commit; they are deleted once their tests and the full runs are done.
- Removed: 33 test runs (30 already committed, 3 not) and 5 slurm logs (pmask / E3 tests, the two failed E3 video-necessity jobs, the NVML test). RUNS.md rebuilt.
- Kept: measurements cited in reports (sub200_mns1/4/8, full_mns8-audit, instr sub200-r2, instr sample-s4321_sub200, instr av-mute check10) and the check50 references used by `e4_gate.sbatch`, until E4 is done.
- Still to redo: E3 `vmaskev-black` / `vmaskrand-black` full runs (failed 2026-12-04, NVML error).

### 2026-12-07 · 🚀 Runs — E5: a deaf model, Qwen3-VL-8B-Instruct
- Goal (idea from the meeting with the professors): run the benchmark with a model that has no audio input at all.
- Model: `Qwen/Qwen3-VL-8B-Instruct`, revision `0c351dd0`.
  - The weights are already on coruscant's local disk (`~/.cache/huggingface`, downloaded 2026-03-21, 4/4 shards).
  - There is no copy on the shared disk.
- New adapter `custom/run_qwen3vl.py`. It reuses the helpers of `run_qwen_omni.py` and leaves that file unchanged, because the queued E4 jobs read it when they start.
  - Frames: the same frames as the Qwen3-Omni runs (same reader, 1 FPS, at most 768 frames).
  - Visual tokens: the default pixel budget of Qwen3-VL's video processor would shrink long videos, so it is raised. A 10-question smoke test gave exactly the same number of video tokens as `qwen3omni_v_*` on every question.
  - Time: Qwen3-VL's own text timestamps "<t seconds>", taken from the real frame times. They add about 2-3k prompt tokens.
  - Deterministic, as in the Qwen3-Omni runs.
- Three input modes:
  - `v`: frames only, video_only prompt. Compare with `qwen3omni_v_*`.
  - `v-avprompt`: frames only, but the video_audio prompt, which also asks for audio evidence. The audio evidence is scored normally, so this gives the audio grounding of a model that cannot hear.
  - `t`: question and options only.
- Jobs (GPUs 2 and 3; E4 is on GPUs 0 and 1):
  - Gate 101075 (`custom/slurm/vl_gate.sbatch`), on check50:
    - every mode, free and json, answers all 50 with readable output;
    - v with max_num_seqs 1 gives the same output as with 8;
    - the video tokens are the same as `qwen3omni_v_greedy_check50_lp`.
  - Lane A, job 101076: `qwen3vl8b_v_greedy[-json]_full_lp`, `qwen3vl8b_t_greedy[-json]_full_lp`.
  - Lane B, job 101077: `qwen3vl8b_v-avprompt_greedy[-json]_full_lp`.
  - Both lanes start only if the gate passes (afterok).
- Test runs to delete after the full runs (never committed): `qwen3vl8b_*_check50_lp*`.

### 2026-12-07 · 📊 Result — E5 gate passed, full runs started
- Gate 101075 PASS (15:59). On check50:
  - all 6 runs (v / v-avprompt / t, free and json) answer 50/50 with readable output;
  - v with max_num_seqs 1 gives the same output as with 8 (bit-identical);
  - frames and video tokens are the same as `qwen3omni_v_greedy_check50_lp` on all 50 questions.
- First look, check50 only (too small to conclude anything):
  - Video only: Qwen3-VL is about as accurate as Qwen3-Omni.
  - Text only: Qwen3-VL is a little lower than Qwen3-Omni.
  - v-avprompt: the deaf model fills in `audio_evidence` anyway, almost always with a copy of its visual intervals (twins), and gets some audio grounding from that.
- Full runs started 15:59:
  - lane A, job 101076, GPU 2;
  - lane B, job 101077, GPU 3.

### 2026-12-09 · 💡 Decision — E4 and E5 test runs removed
- E4 (22 runs) and E5 (6 runs) full runs all finished and scored (1027 questions each); queue empty.
- Removed (never committed, except one): the E4 check50 runs (a / v / t, amaskall / vmaskall noise, `_mns1`), the two `_repro` gate reruns, `qwen3omni_av-maskall_greedy_check50_lp`, `qwen3omni_av_greedy_check50_mns4` (committed, E4 gate reference), the 7 `qwen3vl8b_*_check50_lp*` runs, and the logs of the test and gate jobs. RUNS.md rebuilt.
- Kept: `qwen3omni_av_greedy_full_mns8-audit`, `qwen3omni-instr_av-mute_greedy_check10` (measurements).

### 2026-12-09 · 📊 Result — E4 and E5 in the highlights
- 2026-11-23 highlights: the modality-ablation table now uses the deterministic E4 runs (free and JSON); same picture as the old runs. `2026-11-23/scripts/replication.py` updated, its other tables unchanged.
- Necessity table moved from 2026-12-04 to here (`scripts/necessity.py`), with four whole-modality rows (audio silence / noise, video black / noise). The 2026-12-04 sufficiency table is unchanged (its question set still includes the necessity runs). The two GT-video rows stay pending until those runs are redone.
- New `scripts/e4_e5.py` (plot + table each, free / JSON toggle): modality ladder (omitted vs blank vs noise), complementarity (audio-only × video-only right), one list asked (8 prompts), Qwen3-VL vs Qwen3-Omni, the audio grounding of a model that cannot hear (with copy baselines), agreement Omni × VL on video only. Interval metrics with the tolerant parser.
- `scripts/format_errors.py`: E4 groups (one input only, deterministic; whole modality masked; one list asked) and Qwen3-VL; requested lists read from `drop_evidence`. "Valid" still equals the strict parser in every run.
- Main findings: an empty input works like a missing one; removing a whole modality costs far more than removing its GT evidence and also worsens the other modality's intervals; asking for one list changes neither accuracy nor localisation; Qwen3-VL (no audio) gets audio grounding by copying its video intervals, and B.G. barely separates hearing from copying, because GT audio and video evidence overlap a lot.

### 2026-12-09 · 🛠️ Fix — Highlights: complementarity section rewritten
- The plot confused more than it explained: removed. The section ("Does the model combine audio and video?") is now one table: per group (audio-alone × video-alone right/wrong) the share of questions, the accuracy with audio + video, what chance would give, and the points each group adds to the audio + video accuracy.
- Message: on the questions wrong with either input alone (most of them) audio + video is at chance; the audio + video accuracy comes from questions one input already solves. A plot may come later.
- Also: tables in the viewer are now as wide as their content (`::: html` and `::: table`; `wide=true` to stretch).
- Same day: next to the table, a three-set diagram (right with audio alone / video alone / audio + video, percentages per region); clicking a row colours its group (dark = also right with audio + video, light = wrong). Last column renamed "right also with audio + video (% of all questions)": it was read as a gain.
- Same day: one unit in table and diagram (% of all questions; each group = right + wrong with audio + video); the within-group share only next to chance, and in brackets in the diagram for the selected row.

### 2026-12-09 · 🚀 Runs — E3 video necessity relaunched
- Relaunched the two E3 runs that failed on 2026-12-04 (NVML error; their run folders were empty and are removed): `qwen3omni_av-vmaskev-black_greedy_full_lp` (slurm 101130) and `qwen3omni_av-vmaskrand-black_greedy_full_lp` (slurm 101131), with `custom/slurm/e3.sbatch` unchanged.
- When scored: rerun `scripts/necessity.py` to fill the two GT-video rows of the necessity table.
