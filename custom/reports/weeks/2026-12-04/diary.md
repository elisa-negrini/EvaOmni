---
meeting: 2026-12-04
from: 2026-11-30      # day after the previous meeting
title: Deterministic runs, E0 answer probabilities, JSON field order, multi-request vLLM fix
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

### 2026-11-30 · 🚀 Runs — New shared environment on NFS
- Goal: check that the new av_env on NFS works on coruscant before moving all runs there.
- Runs: `qwen3omni_av_greedy_check10_newenv`, `..._newenv_v2` (check10).
- Status: finished, 10/10 answered.

### 2026-12-01 · 🚀 Runs — Runs submitted through slurm (sbatch)
- Goal: run the pipeline as a slurm job instead of interactively.
- Runs: `qwen3omni_av_greedy_check10_sbatch`, `..._sbatch_v2` (check10).
- Status: finished. From here on the long runs go through `custom/slurm/*.sbatch`.

### 2026-12-01 · 🐛 Fix — Greedy runs are now deterministic
- Problem: two greedy runs with identical settings gave only 31-42% identical answers, so every run before 2026-12-01 carries run-to-run noise.
- Fix (ported from Cut-To-The-Chase), always on in `run_qwen_omni.py`: `VLLM_BATCH_INVARIANT=1` + FLASH_ATTN, `enforce_eager=True`, every seed fixed, deterministic cuDNN/cuBLAS.
- Check: 2 copies on 48 questions 48/48 identical; 4 parallel copies of sub200 200/200 identical in all 6 pairs. No visible slowdown.
- ⚠️ Runs from before and after this change must not be compared (different kernels).
- Notes: NOTE.md "Deterministic runs (2026-12-01)".

### 2026-12-01 · 🚀 Runs — Test of the answer-probability readout (E0)
- Goal: read p(answer letter) at the answer position (`--answer-logprobs`) and the teacher-forced p of another run's answer (`--forced-answer-from`, the readout of Yan et al.), without changing what is generated.
- Runs: `qwen3omni_av_greedy_check50_lptest-{nolp,lp,forced}` and `qwen3omni_av_greedy-json_check50_lptest-{nolp,lp,forced}` (slurm 100647, 100648).
- Status: finished and scored.

### 2026-12-01 · 📊 Result — The logprob readout changes nothing in what is generated
- raw_response identical nolp = lp = forced: 50/50 (free and JSON); the answer position is found 50/50.
- Forced p = generation p exactly (free) and up to 4e-8 (JSON).
- p(answer) on check50 (free): median 0.76, mean 0.73, min 0.20.
- Notes: NOTE.md "E0 — answer probabilities", "GPU test".

### 2026-12-01 · 🚀 Runs — JSON field order, check50 test
- Goal: does the order of the JSON fields matter? `ans-a-v` (who copies whom between the evidence lists) and evidence-first `v-a-ans`, `a-v-ans` (answer conditioned on the written intervals). The default is the paper's `ans-v-a`.
- Runs: `qwen3omni_av_greedy-json_check50_order-{ans-a-v,v-a-ans,a-v-ans}_lp` (max_tokens 2048).
- Status: finished and scored.

### 2026-12-01 · 💡 Decision — `--constrained json` runs use max_tokens 8192
- Why: with 2048, looping lists (100 + 100 intervals) are cut; evidence-first then loses the ANSWER (a-v-ans: 4/50). In json_full a 100-item list needed up to 4228 tokens.
- Free runs keep 2048.

### 2026-12-01 · 🚀 Runs — E0 full runs (answer probabilities + field order)
- Goal: answer-letter probabilities on all 1027 questions, free vs JSON, and the 3 alternative field orders.
- Runs (`custom/slurm/e0.sbatch`, one GPU each): `qwen3omni_av_greedy_full_lp` (free, 2048), `qwen3omni_av_greedy-json_full_lp` (JSON, 8192, the paper's order), `qwen3omni_av_greedy-json_full_order-{ans-a-v,v-a-ans,a-v-ans}_lp` (JSON, 8192). Logs: `custom/slurm/logs/*_e0.out`.
- Status (2026-12-02 morning): full_lp, json_full_lp, order-ans-a-v and order-v-a-ans finished (1023/1027; 4 prompt_too_long) and scored. order-a-v-ans still running (job 100666, 364/1027).
- Time: about 2.5-4.5 h per full run with the deterministic settings.

### 2026-12-02 · 🐛 Fix — vLLM puts audio/video embeddings in the wrong place with >1 request per step
- Problem: in vLLM 0.17.1, with Qwen3-Omni + use_audio_in_video and more than one request in the same engine step, the multimodal merge either swaps video and audio embeddings between requests with NO error, or crashes. That is why the runs used max_num_seqs=1.
- Fix: `custom/vllm_patch/` (a vLLM plugin): every embedding is assigned by its modality, which is read from its width. With a single request it is bit-identical to the original. Active when `--max-num-seqs > 1`.

### 2026-12-02 · 🚀 Runs — Test of the multi-request fix
- Goal: same outputs as max_num_seqs=1, and faster.
- Runs (`custom/slurm/mns.sbatch`): `qwen3omni_av_greedy_check50_mns4-audit`, `qwen3omni_av_greedy_check50_mns4`, `qwen3omni_av_greedy_check50_mns8-audit`, `qwen3omni_av_greedy_sub200_mns1` (running, job 100672). Jobs 100667 and 100668 failed at once because of a quoting error in the sbatch file (fixed).
- Status: the 3 check50 runs finished and were scored.

### 2026-12-02 · 📊 Result — With the fix, 4 and 8 requests per step give exactly the max_num_seqs=1 outputs
- Against `qwen3omni_av_greedy_check50_lptest-lp`: raw_response identical 50/50 and same audio/video token counts, for mns4, mns4-audit and mns8-audit. Acc. is unchanged.
- The audit counts the steps where vLLM's original merge would have been silently wrong: 2 of 129 audio-visual steps with mns4 and 6 of 130 with mns8. It never crashed.
- Time on check50: 7.5 min against about 10 min with max_num_seqs=1.

### 2026-12-02 · 📊 Result — Confidence: τ and reliability diagram
- Goal: place Qwen3-Omni's confidence next to Yan et al. (τ = mean |logit p(answer)|, p clipped at 1e-4) and check whether p(answer) is calibrated.
- Runs: `qwen3omni_av_greedy_full_lp` (reference: same settings as the masking runs' reference), plus `qwen3omni_av_greedy-json_full_lp`, `..._order-ans-a-v_lp`, `..._order-v-a-ans_lp`. n = 1023 (4 prompt_too_long). `order-a-v-ans` not included (unfinished).
- Status: done. Script `scripts/confidence.py` → `assets/tau_table.csv`, `assets/reliability.{html,csv}`; shown in highlights.md.
- Outcome: τ = 2.08 (free), 2.04–2.11 for the JSON orders: as confident as Yan's backbone (1.92), far from the TGRs (4.6–8.8), with half the accuracy. Median p 0.81, 17% of answers with p < 0.5, 36% with p ≥ 0.9. Strongly overconfident: mean p 0.75 vs Acc. 30%, Acc. 42% when p ≥ 0.9, ECE 0.46 (0.44–0.46 in all formats). Confidence still ranks the answers (Acc. 20% in the lowest group, 58% in the highest).
- Notes: with 8 options a uniform guess also gives τ = 1.95, so τ is shown with the median p and the share with p < 0.5. The 4-option simulation was discussed and not done.

### 2026-12-02 · 📊 Result — Field order: who localizes better, who copies whom (3 of 4 orders)
- Goal: (1) does the list written first localize its own modality better? (2) when the lists become copies, which one is copied?
- Runs: `qwen3omni_av_greedy-json_full_lp` (A = ans-v-a), `..._order-ans-a-v_lp` (A'), `..._order-v-a-ans_lp` (B). `a-v-ans` (C) not included (unfinished). Paired per question, Δ against A, 95% CI by paired bootstrap.
- Status: preliminary, computed inline; superseded by the entry below (script + C).
- Outcome (1): audio is localized better than video in every order (IoU_a − IoU_v: +2.4 in A, +1.0 in A', +2.0 in B). Writing audio first (A') raises IoU_v by +2.6 [+1.6, +3.8] and IoU_a by +1.2 [+0.1, +2.3]: video gains when written SECOND. B (evidence first, video before audio) changes neither (CI includes 0).
- Outcome (2): identical lists 69% (A) → 79% (A') → 74% (B). Questions with separate lists in A that become twins (IoU ≥ 0.8): in A' the shared interval is A's audio 35 times and A's video 10 times (binomial p ≈ 3e-4); in B it is A's video 17 times and A's audio 5 times. Both times the twin takes the value of the list written first, so the copying follows the format. But most new twins (168 in A', 98 in B) match neither of A's lists: changing the prompt also moves the intervals.
- Notes: the anchoring of twins with separate GT is weak here: about 75% of those twins touch neither GT (A: only GT_a 15, only GT_v 27, both 5, none 142).

### 2026-12-02 · 📊 Result — Twin intervals do not depend on the GT
- Goal: are twin predictions (IoU(pred_a, pred_v) ≥ 0.8) a default of the model or do they follow the GT? P(pred twin | GT twin) vs P(pred twin | GT separate, IoU ≤ 0.2), per level.
- Runs: `qwen3omni_av_greedy_full_lp`, evaluable questions only (answer, both lists non-empty, no loop).
- Status: done. Script `scripts/twins.py` → `assets/twins.html` (table + grouped bar chart side by side, in highlights; 2026-12-03: toggle constrained JSON A / free output, JSON A shown by default so it matches the Field order tables), `assets/twins_table.csv` and `assets/twins_order.csv` (Hit audio / Hit video on twins only, per JSON order; not in highlights, overlaps with Field order Q1/Q2).
- Outcome: P(twin | GT twin) 67.7% vs P(twin | GT separate) 75.4% (L1 58/58, L2 84/77, L3 70 (n=10)/86): twins regardless of the GT. Level 3: 85/153 evaluable (67 loops); GT 2.6 audio / 2.1 video intervals, model 1+1 in 68%. Twins with separate GT: 75% touch neither GT. Among twins, Hit audio ≈ Hit video in every order (A 7.7/7.9, B 7.9/7.7, A' 13.9/13.1, C 15.2/14.3).
- Decision: highlights section reduced to one table (first version had 4 tables, too many numbers). Masking left out of this analysis.

### 2026-12-02 · 📊 Result — Field order: C (a-v-ans) confirms the copying direction
- Runs: `qwen3omni_av_greedy-json_full_order-a-v-ans_lp` finished (1023/1027, 4 prompt_too_long) and scored. Tables: `scripts/field_order.py` → `assets/field_order_{overview,q1,q2}.html`, `assets/field_order.csv`; shown in highlights.md (3 sections, one per slide).
- Outcome: C vs A: Acc. 31.4 (+2.1 [+0.1, +4.4], McNemar p = 0.045; 66 right / 44 wrong), IoU_a +2.0*, IoU_v +3.6*, Hit_a +2.6*, Hit_v +6.4*, identical lists 84% (+15.8*). B → C repeats A → A': the new twins take the old audio 45 times vs the old video 8 (p = 2e-7). Audio is still localized better than video in all 4 orders; video gains only when written after audio.

### 2026-12-02 · 📊 Result — Multi-request fix: full run with 8 requests per step is identical and 42% faster
- Goal: final check of `custom/vllm_patch` on all 1027 questions before using `--max-num-seqs 8` for new runs.
- Runs: `qwen3omni_av_greedy_sub200_mns{1,4,8}` and `qwen3omni_av_greedy_full_mns8-audit` (`custom/slurm/mns.sbatch`), compared with `qwen3omni_av_greedy_full_lp` (max_num_seqs=1, same settings).
- Status: done, all scored. Details and table in custom/NOTE.md ("Several requests per engine step").
- Outcome: every run is identical to `full_lp` on all its questions (raw text, letter logprobs, number of output tokens; full: 1027/1027, same 4 prompt_too_long, identical evaluation tables). Time: sub200 71.0 → 45.5 (N=4) → 40.0 min (N=8); full 283.7 → 163.6 min (−42%). No preemption, no OOM. Audit on the full run: 18 of 994 audio-visual steps held >1 request; vLLM's original merge would have been silently wrong in 16 and crashed in 2.
- Decision: new runs can use `--max-num-seqs 8 --batch-size 8`; they stay comparable with max_num_seqs=1 runs made after 2026-12-01. Not yet tested with `--constrained json` or sampling.

### 2026-12-02 · 💡 Decision — Masking the predicted intervals: design and runs
- What: set-up of E2 (masking on the model's own intervals), audio and video together. Audio masked only on the predicted audio intervals, frames only on the predicted visual intervals (± 1 s), in the same request; each stream intact outside its own intervals. Placebo: the same segments per stream, moved by one random shift common to audio and video (twins stay twins), outside predictions and GT. Fills: silence + black frames, and Gaussian noise + noise frames. Readout: p(reference answer | masked input) with `--forced-answer-from`, plus the regenerated answer and intervals.
- Reference: `qwen3omni_av_greedy_full_lp` (intervals with the tolerant parser). 919 questions get a mask; 108 have no predicted interval (mostly loops) and stay unmasked.
- Runs planned: check50 test, then per fill 1 masked + 2 placebo draws (K = 2, to see if the draw matters before adding more) on all 1027: 6 full runs, silence-black first. `custom/slurm/pmask.sbatch`, `--max-num-seqs 8`.
- Status: code ready (`custom/pred_mask.py`, `--pred-mask` in `run_qwen_omni.py`), CPU self-test all pass; no GPU run yet.
- Notes: custom/NOTE.md "Masking the predicted intervals, audio + video together".

### 2026-12-02 · 📊 Result — Field order: which GT the copied interval fits
- Goal: answer Q2 directly: with video written first, does the audio copy the video, with the shared interval right for the video more often than for the audio (and vice versa)?
- Measure: twin lists (IoU ≥ 0.8, evaluable) on questions whose audio and video GT differ (IoU < 0.8); the shared interval is "closer to video GT" if IoU(video list, GT_v) > IoU(audio list, GT_a), "closer to audio GT" if the opposite, "on neither" if both are 0. `scripts/field_order.py` → `assets/field_order_q2.html`, `assets/field_order_twins.csv`; replaces the migration table on the slide (kept as `assets/field_order_migration.csv`).
- Outcome: video / audio / neither: A 50 / 40 / 286, B 56 / 47 / 306, A' 60 / 63 / 300, C 55 / 77 / 295. Weak tendency toward the modality written first (C: p = 0.07), never significant; about 75% of the shared intervals touch neither GT.

### 2026-12-02 · 🚀 Runs — Predicted-interval masking: check50 test OK, 6 full runs submitted
- Test: `qwen3omni_av-pmaskev-silence-black_greedy_check50` + `qwen3omni_av-pmaskrand-silence-black_greedy_check50_k1` (job 100692, max_num_seqs 8): 50/50 answered each. Masks match the reference intervals in 50/50 (2 questions without prediction left unmasked, and their outputs are identical to `full_lp`); forced readout found with prefix_tokens_match 50/50; placebo: same lengths, same shift for audio and video, never on predictions or GT, no fallback. First look (n = 48, not a result): mean Δp(answer) −0.09 with the mask vs −0.02 with the placebo.
- Full runs (all 1027, `custom/slurm/pmask.sbatch`): silence-black ev / k1 / k2 = jobs 100693 / 100694 / 100695; noise-noise ev / k1 / k2 = 100696 / 100697 / 100698 (the last two queued: 4 GPUs per user).
- Status: running.

### 2026-12-03 · 📊 Result — Predicted-interval masking: the masked intervals matter, the placebo barely does
- Runs: `qwen3omni_av-pmaskev-{silence-black,noise-noise}_greedy_full`, `qwen3omni_av-pmaskrand-{silence-black,noise-noise}_greedy_full_k{1,2}` (jobs 100693-100698). All 1023/1027 answered (4 prompt_too_long, as always), 4h45-5h each (4 jobs at once on coruscant + the forced readout; the plain max_num_seqs-8 run took 2h45).
- Checks: masks match the reference intervals in 1023/1023; forced readout prefix match 1023/1023; the 104 questions without predicted intervals give outputs identical to `full_lp` in all 6 runs; placebo fallback 2, infeasible 1 (qa 827).
- Status: done. Script `scripts/pred_mask.py` → `assets/pred_mask.csv`, shown in highlights.md (with B.G.). On the 918 questions that are masked and have a feasible placebo; Δ against `full_lp`; CI by bootstrap over videos.
- Outcome (silence-black / noise-noise): permissive Acc. 30.4 (ref) → 27.6 / 27.6 with the mask, 29.2-30.5 with the placebos. Mean Δp(reference answer) −0.083 / −0.081 with the mask, −0.006 to −0.011 with the placebos; Δlogit mask − placebo −0.61 [−0.73, −0.50] / −0.59 [−0.71, −0.48]. The reference answer stops being the most likely letter in 16% of questions with the mask vs ~6% with the placebos. The two fills give the same picture.
- Seeds: k1 and k2 place the placebo differently in 912/918 questions (the 6 others: only 1-2 valid shifts, or the same shift by chance) and are not copies of each other (identical outputs 226-246/918, identical p in 6-7/918, correlation of Δp 0.33). Their means agree closely: k1 − k2 in Δlogit +0.02 [−0.01, +0.05] (silence-black) and +0.04 [+0.01, +0.08] (noise-noise), small next to the mask effect.

### 2026-12-03 · 🚀 Runs — Field order with FREE output (A', B, C)
- Goal: free-output version of the three non-paper field orders, to put a toggle constrained JSON / free output on the Field order tables (the free A already exists: `qwen3omni_av_greedy_full_lp`).
- Runs (`custom/slurm/e0.sbatch`, WHICH=free-order-ORDER, one GPU each): `qwen3omni_av_greedy_full_order-{ans-a-v,v-a-ans,a-v-ans}_lp` (slurm 100743, 100744, 100745). Greedy, all 1027, max_tokens 2048 as the free A, --answer-logprobs, --max-num-seqs 8 --batch-size 8 (identical outputs, verified on the full run).
- Decision: max_tokens 2048, not 8192, so free A / A' / B / C differ only in the field order. In B and C (intervals before the answer) a loop cut at 2048 loses the answer: to be counted apart.
- Status: done (100743 12:08, 100744 14:00, 100745 14:50), all 1023/1027 answered (4 prompt_too_long, as always), scored.
- Outcome (permissive Acc. / C.G. / B.G.; free A `qwen3omni_av_greedy_full_lp` 29.6 / 5.4 / 1.2): A' 28.8 / 5.3 / 2.0, B 28.5 / 8.3 / 2.0, C 28.5 / 9.1 / 3.2. Twins 68.6% (A) → 77.3 (A'), 72.9 (B), 81.9 (C). Mean p(answer) unchanged (0.747-0.753).
- Cut at max_tokens 2048: A 99, A' 129, B 87, C 147. In B and C these lose the answer (no letter: 87 and 147 questions); in A and A' the letter is already written.
- Strict parser: A' reads only 435/1027 answers (456 with timestamps without brackets, strict Acc. 12.1); B 912 (strict Acc. 27.8), C 720 (23.2), A 651.

### 2026-12-03 · 🚀 Runs — Predicted-interval masking: 4 requests at once instead of 8 (speed test)
- Goal: the masked runs took ~5 h. Idea: with 8 requests at once (8 × ~35k tokens) the prompts do not fit together in the KV cache (~160k tokens), so the forced readout, a second `llm.generate` on the same input, would redo the prefill instead of reusing it. With 4 they should fit.
- Run: `qwen3omni_av-pmaskev-silence-black_greedy_check50_mns4` (slurm 100748, `pmask.sbatch` with MNS=4 BS=4 TAG=mns4), against `qwen3omni_av-pmaskev-silence-black_greedy_check50` (8 at once).
- Checks: outputs identical 50/50, masks identical 50/50 (same sha256), forced log-probabilities exactly equal, prefix match 50/50.
- Outcome: no gain. Generation time summed over batches: 9.4 min with 4, 9.3 min with 8 (without the forced readout: 6.5 and 5.9 min). The forced readout still costs about 3 min on 50 questions in both cases, so the KV-cache explanation is not confirmed. Next step if needed: record `num_cached_tokens` of the forced request to see whether it hits the cache.
- Decision: keep 8 at once (default of `pmask.sbatch`).

### 2026-12-03 · 🛠️ Fix — Predicted-interval masking table in highlights: colors
- highlights.md now shows `assets/pred_mask.html` (written by `scripts/pred_mask.py`) instead of the csv: reference row grey, masked rows pink, placebo rows green; same numbers.

### 2026-12-03 · 🚀 Runs — Predicted-interval masking with max_num_seqs 4 (check50)
- Run: `qwen3omni_av-pmaskev-silence-black_greedy_check50_mns4` (slurm 100748, `custom/slurm/pmask.sbatch`, MNS=4 BS=4), 14:00-14:11.
- Outcome: identical to `qwen3omni_av-pmaskev-silence-black_greedy_check50` (max_num_seqs 8): raw outputs, answer log-probabilities and forced readout the same in 50/50.

### 2026-12-03 · 📊 Result — Field order with free output: same picture, except C's accuracy gain
- Tables `assets/field_order_{overview,q1,q2}.html` now have a toggle constrained JSON / free output (`scripts/field_order.py`; free: Acc. permissive, B.G. and the interval columns with diag_no_brackets; CSVs `field_order_free.csv`, `field_order_twins_free.csv`). JSON numbers unchanged.
- Free, Δ vs free A: Acc. A' −0.8, B −1.1, C −1.1, none significant (with JSON C was +2.1*). B and C change about a third of the letters (716 and 678 of 1027 the same as A), lost / gained 65 / 54 and 69 / 58.
- As with JSON: localization improves only with audio before video (A', C: B.G., IoU a/v, Hit video significant; B nothing); identical lists up in every order (+10.7*, +4.6*, +14.9*); audio better localized than video in every order.
- Copy direction (twins with different GT, video / audio / neither): A 52 / 35 / 281, A' 51 / 62 / 267, B 51 / 55 / 297, C 50 / 63 / 276: the modality written first wins in A, A', C but not B, never significant.

### 2026-12-03 · 🚀 Runs — E3 sufficiency (keep only the GT evidence): check50 test
- Goal: does the annotated evidence alone suffice? Keep only the GT evidence (mask the rest with silence / black frames), against a placebo that keeps random segments of the same lengths, and a floor with everything masked. Together with GT masking (necessity) this gives the per-question "certification" of Yan et al.: evidence that both suffices and is needed. The certified subset is where reliance (E2) is interpretable.
- Code: new targets `keep-evidence`, `keep-random`, `all` in `custom/audio_mask.py` and `custom/video_mask.py` (mask the complement of the evidence / of the random control; `all` masks everything); `--audio-mask` and `--video-mask` can now be combined (the video_mask record keeps the audio_mask entry). Settings strings of `evidence` / `random` unchanged (old runs still resume). Self-tests (audio, video, pred_mask) all pass.
- Runs: `custom/slurm/e3.sbatch`; test `qwen3omni_av-{keepev,keeprand,maskall}_greedy_check50_lp` (slurm 100756). Then 11 full runs: 7 sufficiency (keepev, keeprand, keepev-audio, keeprand-audio, keepev-video, keeprand-video, maskall) + 4 necessity with the forced readout (maskev-silence, maskrand-silence, vmaskev-black, vmaskrand-black). All: greedy, free output, max_tokens 2048, max_num_seqs 8, `--forced-answer-from qwen3omni_av_greedy_full_lp`.
- Status: check50 test done (16:00-16:20): 50/50 answered in each run; forced readout prefix match 50/50; no infeasible placebo. Full runs submitted (slurm 100757-100767), 3-4 at a time on coruscant.

### 2026-12-03 · 📊 Result — E3 check50: the GT evidence alone gives better answers than the whole video
- Subgroup: check50 (50 questions, stratified by level). Not a result yet: to be confirmed on the full runs.

| Input | Acc. (permissive) | mean p(GT letter) |
|---|---:|---:|
| whole video (`full_lp`, same 50) | 30.0 | 0.27 |
| only the GT evidence (keepev) | 44.0 | 0.43 |
| only random segments, same lengths (keeprand) | 8.0 | 0.09 |
| everything masked (maskall) | 6.0 | 0.10 |

- The floor is at the text-only level and the placebo is at the floor: the setup behaves as expected.
- With only the annotated evidence the model answers better than with the whole video: the evidence suffices and the rest of the video seems to distract it ("needle in a haystack").

### 2026-12-04 · 📊 Result — E3 full runs: 9 of 11 done (sufficiency complete, audio necessity done)
- Runs: `qwen3omni_av-{keepev,keeprand,keepev-audio,keeprand-audio,keepev-video,keeprand-video,maskall,maskev-silence,maskrand-silence}_greedy_full_lp` (slurm 100757-100765), all 1023/1027 answered (4 prompt_too_long). `vmaskev-black` and `vmaskrand-black` (100766-100767) still queued: coruscant's 4 GPUs taken by another user.
- Subgroup: all 1027 questions. p(GT letter) from the forced readout (generation for the reference).

| Input | Acc. (permissive) | mean p(GT letter) |
|---|---:|---:|
| whole video (`full_lp`) | 29.6 | 0.290 |
| only GT audio + GT video (keepev) | 41.9 | 0.411 |
| only random segments, same lengths (keeprand) | 10.3 | 0.117 |
| only GT audio, frames black (keepev-audio) | 13.8 | 0.148 |
| its placebo (keeprand-audio) | 9.8 | 0.108 |
| only GT video, audio silent (keepev-video) | 31.5 | 0.301 |
| its placebo (keeprand-video) | 11.4 | 0.115 |
| everything masked (maskall) | 8.3 | 0.097 |
| GT audio silenced (maskev-silence) | 25.2 | 0.251 |
| random audio silenced (maskrand-silence) | 28.7 | 0.288 |

- The check50 picture holds: the two GT evidences together are enough, and the model does better with them alone than with the whole video.
- The two modalities are complementary, as EvaOmni intends: the GT video alone is about as good as the whole video, the GT audio alone is barely above the floor, together they are clearly better than either.
- Silencing the GT audio costs more than silencing random audio, but less than what the sufficiency gap would suggest: much of what the audio evidence gives can also be found elsewhere.
- Next: `custom/tools/certify.py` (per question: sufficient AND necessary, per modality) once the two video-necessity runs are done.

### 2026-12-04 · 🛠️ Fix — Highlights: provisional E3 tables
- highlights.md section "Sufficiency and necessity of the GT evidence" (provisional, 9 of 11 runs): `assets/sufficiency.html` and `assets/necessity.html`, written by `scripts/sufficiency.py` (Acc., p(GT) with Δ vs whole video and 95% CI over videos, IoU / Hit per modality, B.G.; 1014 questions with a feasible placebo). Pending runs appear as "pending" rows: rerun the script when `vmaskev-black` / `vmaskrand-black` are scored.
- New observation from the grounding columns: with only the GT evidence visible, IoU and Hit barely rise above the whole-video level.

### 2026-12-04 · 🚀 Runs — E4: modality tables redone with determinism (free output and json)
- Why: last week's modality table and masking runs are from before the determinism fix. Each condition now gets one deterministic run, with free output and with `--constrained json`, so the highlights can have a free / json switch.
- 1. One input only (`--input-mode a / v / t`): missing input omitted, repository prompt for that input. Each prompt asks only for its own evidence:
  - audio only: answer + audio_evidence
  - video only: answer + visual_evidence
  - text only: answer
- 2. One modality masked whole, the other intact: audio all silence / all noise (frames intact), video all black / all noise (audio intact). Same length and timing. No random control. The masked modality's evidence field is removed from the video_audio prompt (`--drop-evidence`); every other character of the prompt is unchanged. Forced readout of the av reference's answer (free: `qwen3omni_av_greedy_full_lp`, json: `qwen3omni_av_greedy-json_full_lp`).
- Code: `run_qwen_omni.py` gets one json schema per prompt (unimodal json was refused before) and `--drop-evidence audio|visual`. `score.py` scores the dropped list as empty, like the unimodal runs, and reports the grounding of the kept modality. `selftest_score.py` passes.
- Script: `custom/slurm/e4.sbatch` (RUNS = list of KIND-FMT). At most 2 GPUs at a time, by request: the other 2 stay free for others.
- First check50 tests (jobs 100889-100891) failed at once, before loading the model: coruscant has an NVIDIA driver/library mismatch (kernel module 595.91.07, user library 595.112: driver updated without reboot). `nvidia-smi` fails and vLLM cannot find the GPU ("Device string must not be empty"). Needs the admins (reload of the driver or reboot); nothing to fix on our side.
- So the runs are queued to start by themselves when the driver works again. There are two lanes, one GPU each (at most 2 GPUs):
  - Gate job (`custom/slurm/e4_gate.sbatch`): checks the driver every 20 min and requeues itself before the 24 h limit.
  - Then it reruns an older deterministic check50 run and requires bit-identical answers, because the driver changed (`custom/tools/e4_check.py same`). Lane A reruns `qwen3omni_av_greedy_check50_mns4`; lane B reruns `qwen3omni_av-maskall_greedy_check50_lp`.
  - Then the check50 tests of the new options (`e4_check.py ok`). Lane A: json for a / v / t; free a / v with max_num_seqs 1 must equal 8. Lane B: the noise fills with the dropped field, free and json.
  - Full runs: one job each, starting only if the gate passes (afterok).
- Lane A: gate 100897, then v-json 100898, v-free 100899, a-json 100900, a-free 100901, t-json 100902, t-free 100903.
- Lane B: gate 100904, then the whole-masking runs, free then json for each fill: audio silence 100905-06, audio noise 100907-08, video black 100909-10, video noise 100911-12.
- Run names:
  - one input: `qwen3omni_<a|v|t>_greedy[-json]_full_lp`
  - whole masking: `qwen3omni_av-<amaskall|vmaskall>-<fill>_greedy[-json]_full_lp`
- Dry-run checked on the login node (stubbed python and nvidia-smi): commands, argument checks, settings and the scoring of a dropped list (C.G. and B.G. count only the kept modality).
- If a gate fails, its full runs are cancelled: see `custom/slurm/logs/<gate>_e4gate.out`.

### 2026-12-04 · 🚀 Runs — E4: one evidence list asked, answer before or after (queued)
- Audio and video both intact. The video_audio prompt's JSON block asks for ONE evidence list only: the other is removed with `--drop-evidence`, and the order is set with `--field-order`. The rest of the prompt is unchanged.
- E0 style: greedy, all 1027, `--answer-logprobs`, no forced readout (with the answer last, the reference's text before its letter does not fit this prompt). Free output (max_tokens 2048) and json (8192).
- Scoring as the whole-masking runs: the list not asked is scored as empty, and the grounding is reported for the asked modality.

| run (`qwen3omni_av-<kind>_greedy[-json]_full_lp`) | fields asked, in order | jobs free / json |
|---|---|---|
| askv-ansfirst | answer, visual_evidence | 100918 / 100919 |
| askv-anslast | visual_evidence, answer | 100920 / 100921 |
| aska-ansfirst | answer, audio_evidence | 100922 / 100923 |
| aska-anslast | audio_evidence, answer | 100924 / 100925 |

- Queued at the end of lane A (askv) and lane B (aska): same gates, still at most 2 GPUs.
- Risk: with free output and the answer last, a loop cut at 2048 tokens loses the answer (seen in the field-order runs).

### 2026-12-07 · 🛠️ Fix — E4 runs requeued after the coruscant reboot
- Friday 2026-12-04 16:28 coruscant was rebooted (driver fixed: kernel module and libraries both 595.112.07, 4 GPUs free). The reboot killed both gate jobs (signal 15, state FAILED, not requeued), so Slurm cancelled all 22 dependent runs.
- Since then Slurm keeps the node **down** ("Node unexpectedly rebooted"): an admin has to resume it (`scontrol update NodeName=coruscant State=RESUME`). No job can start until then.
- Requeued, same two lanes and runs (still at most 2 GPUs):
  - Lane A: gate 101041, then 101042-101051 (v / a / t free and json, then askv).
  - Lane B: gate 101052, then 101053-101064 (whole masking, then aska).
- The gate's determinism check now really matters: the user-space driver changed from 595.91.07 (all runs until 2026-12-03) to 595.112.07. If the reruns are not bit-identical, the gate fails and the full runs are cancelled.
- The no-root workaround (595.91.07 libraries for our jobs only) was not used: the downloaded installer and `nvidia_compat.sh` are deleted.
