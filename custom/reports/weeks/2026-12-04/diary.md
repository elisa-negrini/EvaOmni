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

### 2026-12-02 · 💡 Decision — Masking the predicted intervals: design and runs
- What: set-up of E2 (masking on the model's own intervals), audio and video together. Audio masked only on the predicted audio intervals, frames only on the predicted visual intervals (± 1 s), in the same request; each stream intact outside its own intervals. Placebo: the same segments per stream, moved by one random shift common to audio and video (twins stay twins), outside predictions and GT. Fills: silence + black frames, and Gaussian noise + noise frames. Readout: p(reference answer | masked input) with `--forced-answer-from`, plus the regenerated answer and intervals.
- Reference: `qwen3omni_av_greedy_full_lp` (intervals with the tolerant parser). 919 questions get a mask; 108 have no predicted interval (mostly loops) and stay unmasked.
- Runs planned: check50 test, then per fill 1 masked + 2 placebo draws (K = 2, to see if the draw matters before adding more) on all 1027: 6 full runs, silence-black first. `custom/slurm/pmask.sbatch`, `--max-num-seqs 8`.
- Status: code ready (`custom/pred_mask.py`, `--pred-mask` in `run_qwen_omni.py`), CPU self-test all pass; no GPU run yet.
- Notes: custom/NOTE.md "Masking the predicted intervals, audio + video together".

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
