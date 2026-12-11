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
- 2026-12-09: the three bullets under the complementarity table now carry, in brackets, the table numbers to look at (free output), at the user's request.

### 2026-12-09 · 🔍 Result — Complementarity: "audio + video at chance" is the wrong reference
- Question (user): in the group wrong with audio alone AND with video alone, is comparing audio + video with chance (12.9% vs 12.5%) valid?
- The chance value itself is computed within the group (709 of 711 questions have 8 options), but it is not the right reference. A model that only picks the audio or the video answer gets 0% in this group, not 12.5%; the same input in the other format (free ↔ JSON) gets 0.0–0.6% here.
- With audio + video the model repeats a wrong single-input answer in 76% of the group (42% both, 18% audio's, 16% video's). In the other 24% it gives a new answer, and that answer is right 54% of the time (free; JSON 51%), vs 15.5% for a random guess among the options left.
- So the bullet "the model does not combine them" is not supported: on about 9% of all questions it reaches a right answer that neither input gives alone. Highlights to fix.
- Fixed in the highlights: the "right by chance" column is gone; the within-group shares are in brackets next to the % of all (no separate column). New second table (`assets/complementarity_wrong_both.csv`, same widget): the group wrong with either input alone split into "repeats a wrong answer" / "new answer, right" / "new answer, wrong". Bullets rewritten: the model mostly repeats a wrong single-input answer, but when it gives a new answer it is right about half the time, so it does combine the inputs on a small part of the questions (about 9% of all).
- Same day: the second table moved up, under the first; the diagram stays to the right of both.

### 2026-12-09 · 📊 Highlights — Necessity: audio only and video only next to the whole-modality rows
- `scripts/necessity.py`: two "only" rows (purple), from the E4 runs `qwen3omni_v_greedy_full_lp` (no audio input, after the whole-audio rows) and `qwen3omni_a_greedy_full_lp` (no video input, after the whole-video rows). Same 1016 questions. Their p(GT) is read on their own answer (†): no forced readout in those runs.
- Result: accuracy about as low as with the modality replaced, slightly higher in both cases (video only vs whole audio silenced / noise; audio only vs whole video black / noise); the other modality's IoU / Hit drop further than with the modality replaced (e.g. IoU v 0.9 video only vs 1.4–1.6 with the audio silenced / noise). Possible reason: silent audio / black frames still carry the timeline; but the prompt also differs (repository single-input prompt), so this is not a clean comparison.

### 2026-12-09 · 🖼️ Slides — Weekly 14.12 added to the Google Slides deck
- 15 new slides before the last empty one: separator "Weekly 14.12.2026"; interval length and interval count (one slide each, with a placeholder for the PNG); format errors (one slide: main errors, no plots; the "everything masked" row dropped for space); masked part (5 highlight slides, one per bullet); E4 ladder (one slide, no plot); "Il modello combina audio e video?" (2 + 2 highlight slides, one per table).
- New `scripts/slides_figures.py`: renders the vertically compact `assets/slides_interval_length.png` and `assets/slides_interval_count.png` (video and audio side by side), to drag into the two placeholders.
- Same day: the four "combina audio e video" slides now carry the three-set diagram on the right (tables narrowed, label column at 8pt, one "Diagramma" line in the note). `scripts/slides_figures.py` also renders `assets/slides_venn_a1.png` (right with audio + video where one input already solves it, dark), `slides_venn_a2.png` (right with one input alone, lost with audio + video, light) and `slides_venn_b.png` (the group wrong with either input alone: 9.0 dark, 60.5 light; used on both table-2 slides). Same geometry and colours as the viewer diagram, free output.

### 2026-12-10 · 📊 Highlights — E3 video necessity runs done, necessity table complete
- Both relaunched runs finished OK (exit 0, 1023/1027 answered, 4 prompt_too_long as usual): `qwen3omni_av-vmaskev-black_greedy_full_lp` (slurm 101130, 2026-12-09 15:16) and `qwen3omni_av-vmaskrand-black_greedy_full_lp` (slurm 101131, 19:37). Rows added to RUNS.md by the scorer.
- `scripts/necessity.py` rerun: no pending rows left; subgroup now 1014 questions (was 1016 without the video placebo: its infeasible placebos and failures drop out).
- Result: GT video frames black → Acc. 23.1 (−6.6*), IoU v 1.9 (−3.0*), B.G. 0.49 (−0.71*); placebo random frames → 29.5 (−0.2), nothing significant. Removing the GT video costs more than removing the GT audio (−4.3*), and mostly hits the video intervals.
- Highlights: "pending" line removed; first bullet now covers audio and video; new bullet on the GT video weighing more than the GT audio.
- 2026-12-04 `scripts/sufficiency.py` rerun with the two runs in: output unchanged (same 1014 questions).

### 2026-12-10 · 🖼️ Slides — Necessity and "one evidence list" added at the end of the 14.12 weekly
- Necessity: one slide with a native table (Acc., IoU a, IoU v, B.G., difference from the whole input in brackets); the two "replaced by noise" rows and p(GT), Hit a, Hit v left out for space (the note says noise gives practically the same values). Placebo rows green, whole-modality rows pink, "only" rows purple, as in the viewer. Definitions and the five highlight bullets on the right.
- One evidence list: one slide with the plot only (free output), not the table. `scripts/slides_figures.py` also renders `assets/slides_one_list.png`: IoU video / IoU audio bars per prompt, plus each run's accuracy written as a number in a column on the right. Placeholder on the slide, to drag the PNG in.
- Same day: after the definitions and the note were removed by hand from the slide, the two "whole modality replaced by noise" rows were added back (pink, each under its silence / black twin); table moved up to 1.0 in to fit.

### 2026-12-10 · 📊 Highlights — Related work: TGR models that also use audio
- New section 6 in the highlights, from the user's notes: table of five audio-video TGRs (PunctumOmni, OmniVideo-R1, OmniReasoning, OmniReasoner, OmniSeek) with type, base model, separate audio / video intervals, training, RL reward, reliance measured, public weights, paper.
- Takeaways: few and all from 2026; three start from Qwen3-Omni; none outputs separate audio and video intervals; none measures reliance as Yan et al., so whether they use the interval they point to is open.

### 2026-12-10 · 💡 Decision — Test PunctumOmni (Punctum3-Omni-SFT) on EVA-Omni
- Checked availability (web, 2026-12-10): PunctumOmni's HF repo `abdurad/PunctumOmni` has Punctum3-Omni-SFT (Qwen3-Omni-30B-A3B-Instruct + SFT, 18 safetensors shards, 70.5 GB; released 2026-12-09) and the Qwen2.5-Omni / MiniCPM checkpoints. OmniReasoner-7B: weights on HF (no model card), multi-turn zoom, Qwen2.5-Omni base. OmniVideo-R1, OmniReasoning: no weights found. OmniSeek: withdrawn from arXiv by the authors (possible issue in the training data).
- PunctumOmni's code (github.com/abdurad/PunctumOmni, `evaluation/benchmarks/evaomni.py`) already evaluates on EVA-Omni: same 1027 questions and resized videos, ≤ 64 frames, transformers generate, greedy; output "MM:SS - MM:SS" + "Answer: X", valid only with exactly one interval and one letter; the interval is copied to both audio and video lists; Acc., C.G., B.G., Mean. Paper Table 3 (EVA-Omni Mean, read from flattened HTML, to check on the PDF): Qwen3-Omni 1.80, Punctum3-Omni-SFT 3.50.
- Plan: (1) download Punctum3-Omni-SFT; (2) reproduce with their code in a separate env (torch 2.7.1, transformers 5.8.0); (3) add `--model` to run_qwen_omni.py and run it in our pipeline with their prompt and with ours; (4) E3 masking runs on it, to measure reliance.
- Download started: `custom/env/download_punctum.sh` (HF commit 3a6fb85), log in `/nfs/data_lambda/enegrini/tmp/punctum_download.log`.
- Highlights section 6 updated: weights row (Punctum3 released, OmniSeek withdrawn), two new bullets (PunctumOmni evaluates on EVA-Omni; next step).

### 2026-12-10 · 🚀 Runs — PunctumOmni with its own code: 8-question check
- Setup, all under /nfs/data_lambda/enegrini: PunctumOmni repo cloned at `PunctumOmni/` (commit 8b74e28), its `data/evaomni/videos` a symlink to our `data/resized_video` (its `test_file.json` is byte-identical to ours); env `punctumomni` from `custom/env/create_punctum_env.sh` (conda-forge python 3.11 + ffmpeg/ffprobe, torch 2.7.1 cu128 for the Blackwell GPUs, then their requirements-qwen.txt: transformers 5.8.0, qwen-omni-utils 0.0.9).
- Job `custom/slurm/punctum_eval.sbatch` (their `evaluation.run --benchmark evaomni --family qwen3`, Punctum3-Omni-SFT from our HF cache). Check: slurm 101185, `LIMIT=8` → `PunctumOmni/results/evaomni/punctum3_sft_limit8/`.
- Outcome: 8/8 valid, every answer exactly "Evidence: [MM:SS - MM:SS]" + "Answer: X"; ~3.5 s per question after ~10 min of loading. 1 of 8 right; the intervals overlap the GT in 5 of 8, but C.G. / B.G. count only on right answers. Pipeline works; full run next.

### 2026-12-10 · 🚀 Runs — PunctumOmni with its own code: R1 and R2, all 1027 questions
- Decided with the user: two runs with their code and settings (their prompt, ≤ 64 frames, transformers generate, greedy), in parallel on two coruscant GPUs. Our videos last ~400 s (median), so 64 frames ≈ one every 6 s, vs all frames at 1 fps in our runs; the all-frames comparison is left to our vLLM pipeline (step 3).
- R1 Punctum3-Omni-SFT: slurm 101186 → `PunctumOmni/results/evaomni/punctum3_sft/`.
- R2 Qwen3-Omni-30B-A3B-Instruct @ 26291f79 (our revision), same code: slurm 101187 → `.../qwen3omni_base/`. The fair baseline: the paper's Qwen3-Omni value comes from the EVA-Omni paper, another setup.
- `custom/slurm/punctum_eval.sbatch` now takes `WHICH=punctum3|base`.
- Checks planned: R1's first 8 answers vs the 8-question check (repeatability); rescore both with our scorer (custom/score.py) for comparison with RUNS.md.

### 2026-12-10 · 📊 Result — PunctumOmni R1 / R2 (their code, all 1027)
- Both finished 15:33 (slurm 101186, 101187), 1027/1027 answered. R1's first 8 answers identical to the 8-question check.
- Their scorer (metrics.json), Punctum3-Omni-SFT vs Qwen3-Omni base: Acc. 22.9 vs 26.6, C.G. 9.8 vs 5.9, B.G. 3.0 vs 1.9, Mean 3.74 vs 2.56. Valid answers 1027 vs 1018 (base: 9 with two intervals → invalid, letter included). Paper Table 3: Punctum3 Mean 3.50 → roughly reproduced; the paper's Qwen3-Omni 1.80 comes from another setup, here 2.56.
- Our scorer (new `custom/punctum_to_ours.py`: their two lines → our JSON with the interval in both lists, then `score.py --results`; outputs in `<run>/ours/`), permissive: Punctum3 Acc. 22.9 / C.G. 9.8 / B.G. 3.0, IoU a/v 11.5 / 12.3, Hit a/v 15.8 / 17.1; base 26.7 / 5.9 / 1.9, IoU 7.7 / 6.8, Hit 9.7 / 8.9. For reference, our Qwen3-Omni runs (our prompt, all frames, two lists): free output 29.6 / 5.4 / 1.2, IoU 6.5 / 4.8; JSON 29.2 / 8.3 / 1.8, IoU 9.3 / 6.8.
- Reading: the SFT trades accuracy for localisation (about 4 points of Acc. lost, IoU and Hit almost doubled on video). One interval for both modalities scores well on our B.G. because the GT audio and video evidence overlap a lot (see E5).

### 2026-12-10 · 🔍 Result — Why Punctum3's accuracy is low: it prefers A–D
- Punctum3 answers A–D in 82% of the questions (GT: 55%); base Qwen3-Omni spreads over all eight letters. PunctumOmni's training questions have 4 options, EVA-Omni's 8.
- Accuracy when the GT letter is A–D: Punctum3 33.0, base 25.4; when it is E–H: Punctum3 10.6, base 28.1. So the SFT helps on A–D and the drop comes from E–H.
- Punctum3 and base give the same letter in 480 of 1027 questions. Punctum3's intervals are longer (median 7 s vs 2 s) and start at 0:00 more often (143 vs 61).
- Correlation only: when the interval hits the GT (IoU ≥ 0.3 with any GT interval) accuracy is higher (Punctum3 31.5 vs 20.6; base 38.9 vs 25.0). Whether the answer depends on the interval needs the masking runs.

### 2026-12-10 · 🚀 Runs — PunctumOmni phase 0: option format (their code)
- Plan agreed with the user (2 GPUs, ~15 h): phase 0 = option-format runs with their code; phase 1 = Punctum3 ported to our vLLM pipeline (their prompt, 64 frames): references with p(answer), masking of the model's own interval + placebo (reliance), masking of the GT evidence + placebo; masks on audio and video together (one interval for both). At 64 frames (~1 every 6 s) the video mask hides only 1–2 frames, so the audio mask carries most of the effect.
- New `custom/option_variants.py` → `custom/subsets/options_four.json` (correct option + 3 distractors, correct letter drawn uniformly A–D, seed from qa_id) and `options_reversed.json` (same 8 options in reverse order). Correct-option text checked identical in all 1027.
- `punctum_eval.sbatch`: `OPTIONS=four|reversed`. `punctum_to_ours.py`: finds the run's annotation file by sha256.
- Jobs, two at a time: four → Punctum3 101215, base 101216; reversed (after them) → Punctum3 101217, base 101218.

### 2026-12-10 · 💡 Decision — PunctumOmni masks: masked video files with their code, not our vLLM pipeline
- Why: at 64 frames the real rate is ~0.16 FPS. In vLLM 0.17.1 (qwen3_omni_moe_thinker.py) an `fps` processor kwarg reaches the HF processor (correct M-RoPE times), but the audio-video interleaving of the prompt is built with `second_per_grid_ts` from the request kwargs, default 2.0 s (= 1 FPS): it would be wrong without a patch that needs GPU tests, and both GPUs are busy. Their code (transformers) passes the real fps and reproduces the paper.
- New `custom/punctum_masks.py`: one masked copy of the video per question (1027 per set), segments from `pred_mask.py`'s own functions on the 1 FPS timeline (pad 1 s, frame pairs, placebo = one shift common to audio and video, outside the excluded zone), burnt in with ffmpeg: black frames by frame number (by time, video 179 was one frame off: its stream starts at a non-zero timestamp), silence on the audio. Audio written as the model reads it (mean downmix, 16 kHz, AAC 64k): ffmpeg's default downmix was √2 louder; 6-channel sources (2 videos) handled. Checks on 16 videos: masked frames black, neighbours intact; silence boundaries within 19 ms; outside the mask audio correlation 0.9998 with the original, frames mean abs diff ~0.5.
- Sets in `/nfs/data_lambda/enegrini/tmp/punctum_masked/`: own-punctum3, own-placebo-punctum3 (reference R1), own-base, own-placebo-base (reference R2), gt, gt-placebo. Every file is re-encoded, masked or not.
- `punctum_eval.sbatch`: `MASK=own|own-placebo|gt|gt-placebo`. `punctum_to_ours.py`: mask runs scored on data/test_file.json.
- Queue (2 chains, after phase 0): Punctum3 own 101224 → own-placebo 101225 → gt 101226 → gt-placebo 101227; base own 101228 → own-placebo 101229 → gt 101230 → gt-placebo 101231. Expected end around midnight.
- Same day, 16:38: mask generation moved off the login node (shared, 8 cores, load ~14: 58 videos in 20 min) to a CPU-only job on todi, `custom/slurm/punctum_masks.sbatch` (48 CPUs, no GPU), slurm 101239: ~80 videos/min. ffmpeg now runs with `-nostdin` (orphaned ones ignored SIGTERM).
- Highlights: new section 7 "PunctumOmni on EVA-Omni" (`scripts/punctum.py` → `assets/punctum_main.csv`, `assets/punctum_letters.csv`).
- Same day, ~17:45: mask generation redone (job 101271, todi, 48 CPUs) after the first job hung. ffmpeg's AAC encoder (and `volume` with `enable`) froze at 100 % CPU on audio starting with digital silence (e.g. qa 967, mask from 0 s). Now the audio is masked in Python at the native sample rate (librosa, zeros in the masked ranges) and stored losslessly (ALAC, 16-bit storage at 16 kHz clipped resampling overshoot); frames blacked by frame number. Checked on 8 questions incl. 967: zeros inside the mask, ≤2e-5 difference outside, black frames only in the mask, same lengths. Speed ~85 videos/min, 6 sets in ~70 min.

### 2026-12-10 · 🧪 Design — code or frames? (runs B, C, E)
- With their code Qwen3-Omni has lower accuracy and better grounding than in our pipeline. Four things change at once: frames (≤64 vs all at 1 FPS), prompt (one interval vs JSON with two lists), engine (transformers vs vLLM), scoring (one interval copied to both streams).
- **B** = base, their code, all frames at 1 FPS → A (R2) vs B isolates the frames.
- **C** = base, our pipeline (vLLM, deterministic, 1 FPS) with their prompt → B vs C isolates the engine; C vs our JSON / free runs isolates the prompt.
- **E** = Punctum3, their code, 1 FPS → does Punctum localise better with more frames (outside its training)?
- Code: local patch of their `evaluation/models/qwen.py` (env PUNCTUM_VIDEO_FPS, unset = upstream); `punctum_eval.sbatch` FPS=1 (name suffix _fps1). Their prompt copied in `custom/punctum_prompt.py` (sha256-checked, identical to theirs on all 1027 questions); `run_qwen_omni.py --prompt-style punctum`; `score.py` converts its answers to our JSON (one interval in both lists), selftest passed, R1 rescoring unchanged. `custom/slurm/pprompt.sbatch` for C.
- Queued after the mask chains: B 101272 (after 101231), E 101273 (after 101227), C 101274 (after B). Risk for B/E: memory with ~400 frames on transformers (their code retries with fewer pixels; to count).

### 2026-12-11 · 📊 Results — PunctumOmni follow-up runs (all 16 jobs done overnight, 1027/1027 each)
- All rescored with our scorer (`custom/punctum_to_ours.py`); tables by `scripts/punctum_runs.py` → `assets/punctum_setup.csv`, `punctum_options.csv`, `punctum_reliance.csv`, `punctum_reliance_split.csv`. Highlights section 7 rewritten (7.1 code/frames/prompt, 7.2 accuracy, 7.3 reliance); `punctum_main.csv` dropped (its rows are in `punctum_setup.csv`).
- **Code, frames or prompt (Qwen3-Omni, paired, CI over videos):** ≤64 frames → 1 FPS with their code: Acc +4.0, B.G. +1.3, IoU a/v +2.1/+2.2 (all sig.). Their code → ours at 1 FPS, same prompt (run C): Acc +2.8 (sig.), IoU v −0.7 (n.s.), IoU a −1.5 (sig.). Our JSON → their one-interval prompt in our pipeline: Acc +4.3, B.G. +0.8 (sig.); our free output → one interval: Acc +3.9, B.G. +1.5 (sig.). Run C (33.5 Acc.) is our best Qwen3-Omni so far.
- Punctum3 at 1 FPS (run E): no significant change vs ≤64 frames. Their code at 1 FPS: no OOM; inputs ≥ 65536 tokens fall back silently to 16 frames (their code, no log), likely the same few long videos that give prompt_too_long in our pipeline (4) — not counted.
- **Option format:** reversed order swaps Punctum3's accuracy between original A–D and E–H questions (33.0/10.6 → 12.6/30.0): positional preference confirmed; Qwen3-Omni has none. With 4 options Punctum3 is still 7.4 points below Qwen3-Omni (sig.), IoU v +5.8 (sig.).
- **Reliance (their code, ≤64 frames; subgroup = own interval and both placebos exist: Punctum3 978, Qwen3-Omni 1009):** GT masked −7.9* / −9.1*; own interval masked −3.5* (Punctum3) / −1.9 n.s. (Qwen3-Omni, shorter intervals: median mask 4 s vs 8 s); placebos ≤ −0.8. Split by whether the own interval overlaps the GT: overlap → −11.5* / −9.2*; miss → +1.3 / +0.5, answers changed only a few points more than the placebo. Conclusion: like the base model, Punctum3 relies on the evidence, not on the interval it writes. Limit: at ≤64 frames a few-second mask removes 1–2 frames, so mostly audio is tested.

### 2026-12-11 · 🔎 Analysis — one interval: wording or copy? (no GPU)
- Our existing runs rescored with one list copied to both streams (union of the two lists): JSON default 1.8 → 2.7 B.G., free 1.2 → 1.9, JSON evidence first (a-v-ans) 3.4 → 4.0; run C (their prompt) 2.6. GT audio = GT visual in 36% of questions (mean IoU between them 0.55).
- So C's grounding gain over our default prompt is mostly the copy plus the evidence-first order; our evidence-first JSON already localises as well or better than C. C's accuracy gain (+4, not affected by interval scoring) must come from the prompt itself (wording / plain-text format).
- Highlights 7.1: added the evidence-first JSON row, bullets corrected (the "one interval beats two lists" claim was only true against our answer-first prompts). 7.2 title, 4-option explanation, 7.3 reference-row definition and "does not lower accuracy" wording fixed after the user's questions.

### 2026-12-11 · 🚀 Runs — P1, P2 (one list vs two, wording fixed) and their-code determinism
- **P1** (101398) = Qwen3-Omni, our pipeline, PunctumOmni's prompt with the evidence line split in two ("Audio evidence: [..]", "Visual evidence: [..]", "Answer: X"; `--prompt-style punctum2`, `punctum_prompt.AV_PROMPT_TWO`, built by asserted replacements, example with two different intervals). vs C → one vs two lists, same wording.
- **P2** (101399) = our video_audio JSON prompt with ONE `"evidence"` list before the answer (`--field-order e-ans`, `--constrained json`, max_tokens 8192 as the a-v-ans run; score.py copies the list to both streams). vs a-v-ans → one vs two lists, our wording; vs C → wording, one list.
- First answers checked: both in the asked format. P1 often writes the same interval on both lines.
- **Determinism of their code** (101400, after P1): Punctum3, first 200 questions, their code, to compare with the first 200 of punctum3_sft (bit-for-bit answers). Check run: delete its folder after the comparison.
- Code: `punctum_prompt.py` (AV_PROMPT_TWO, convert_two, convert_joint), `run_qwen_omni.py` (punctum2, field order e-ans, schema field "evidence"), `score.py` (conversion for P1/P2), `pprompt.sbatch` (WHICH=c|p1|p2). Selftest passed.

### 2026-12-11 · 🖼️ Slides — related work and PunctumOmni added to the 14.12 weekly
- 23 slides after "Una lista di evidenza", in highlight sequences (one slide per bullet, its cells in the bullet's colour):
  - Section 6, related work on audio-video TGR models: the comparison table, 6 slides (PunctumOmni, OmniVideo-R1, OmniReasoning, OmniReasoner, OmniSeek; DOI links on author and year). The Training and RL reward rows are left out for space.
  - Section 7, PunctumOmni on EVA-Omni: an intro slide; "Codice, frame o prompt?" (7.1, 7 slides); letters and options (7.2, 2 slides); reliance (7.3, 3 slides); the overlap/miss split (4 slides).
- Native tables, Italian text as in the highlights, Punctum3 rows in grey. Built from a script in the scratchpad that reshapes the table of slide `w14_pm2`.
- If the highlights for sections 6–7 change, these slides must be updated too.

### 2026-12-11 · 📊 Results — P1, P2 (one list vs two) and their-code determinism
- P1 (101398, their wording, two lines) and P2 (101399, our JSON, one `evidence` field, e-ans): 1023/1027 each (4 prompt_too_long). D (101400, Punctum3, their code, first 200 questions): done.
- 2×2 (Qwen3-Omni, our code, 1 FPS, evidence first), paired deltas with bootstrap over videos:
  - lists, their wording (C → P1): Acc −0.7 n.s., IoU a +1.6*, B.G. +0.3 n.s.
  - lists, our wording (P2 → a-v-ans): Acc −0.1 n.s., C.G. +1.1*, B.G. +0.7*, IoU a +2.8*, IoU v +2.0*.
  - wording, one list (P2 → C): Acc +2.0*, grounding unchanged.
  - wording, two lists (a-v-ans → P1): Acc +1.5 n.s., IoU a −1.3*, IoU v −2.0*.
- Same audio and video interval even when asked for two: P1 82%, a-v-ans 78%.
- Answer to the open question: C's higher accuracy comes from the wording, not from the single interval; two lists still localise better.
- Determinism of their code: 200/200 raw outputs identical to the first 200 of punctum3_sft (same letter and interval). The mask runs are not rerun noise.
- Table punctum_lists in highlights 7.1; determinism bullet in 7.3. punctum3_sft_limit200 is a check run, to delete.
- Same day: highlights 7.1 "One list or two?" now shows the two prompts side by side (assets/punctum_prompts.html, from scripts/punctum_prompts.py: exact run templates, lines that differ between the one- and two-list versions marked). Subgroup line says Qwen3-Omni (not Punctum3). Note: "wording" also includes the decoding: their prompt is free generation, ours constrained JSON.

### 2026-12-11 · 🖼️ Slides — sections 6–7 trimmed after the user's review
- Related work (6): TGR and reliance definitions removed (already known); "the two families Yan et al. had identified"; the PunctumOmni bullet now names the grounding score the paper reports (EVA-Omni "Mean" = mean audio-video IoU × correct answer, 3.5 vs 1.8 for Qwen3-Omni, the latter taken from the EVA-Omni paper); "next step" bullet removed.
- Intro slide (7): the user removed the summary and most definitions; added specifics of Punctum3-Omni-SFT from their repository (training data, SFT 1 epoch, lr 5e-6, batch 32, frozen vision encoder, 1 FPS ≤64 frames with audio, output format, weights public since 2026-12-09).
- "Codice, frame o prompt?": note removed; the "engine matters less" bullet and its slide removed (6 slides now); Prompt column renamed theirs (1 int) / ours (2 int), …; bullets shortened (no paper-reproduction detail, no significance wording, "ma ha accuracy più bassa").
- Not yet on the slides: highlights 7.1 "One list or two?" (P1/P2 table) and the determinism bullet in 7.3, added to the highlights after the slides were built.

### 2026-12-11 · 🖼️ Slides and highlights — second round of the user's review (sections 6–7)
- Slides 7.2: new slide before "Perché l'accuracy…" with only the letters table and two bullets on Punctum3's A–D preference (both colours on one slide); the option slides lose the letters table and its note, bullets moved to the right, the first bullet now about the reversed order.
- Slides 7.3: definitions cut to "Maschere" (black and silent) and "Answer changed"; placebo bullet shortened; subgroup sentence removed from the note; split slides get the determinism bullet and its own slide in the sequence (lavender).
- New slides "Una lista o due?" after 7.1 (5, one per bullet): Qwen3-Omni, our code, 1 FPS, prompt theirs / ours × 1 int / 2 int.
- Highlights 6–7 aligned with both rounds of slide changes: TGR / reliance definitions and "next step" removed, "Mean" score named, Punctum3-Omni-SFT specifics added, "In short" removed, prompts renamed theirs (1 int) / ours (2 int) (punctum_runs.py labels, punctum_setup.csv and punctum_lists.csv regenerated, numbers unchanged), 7.1 and one-vs-two-lists bullets shortened, 7.2 letters bullets, 7.3 definitions and placebo bullet. Subgroup lines kept in the highlights.
