---
meeting: 2026-11-23
from: 2026-11-13      # first full runs (the first meeting with a weekly page)
title: Replication runs, constrained JSON, modality ablation, audio and video GT masking
---
<!--
Diary, written by Claude as things happen. One entry per event, newest at the bottom:
### YYYY-MM-DD · <type> — <short title>
types: 🚀 Runs · 📊 Result · 🐛 Fix · 💡 Decision · ❓ To discuss
- Goal / What: ...
- Runs: `run_name`, ... (slurm job ids)
- Status / Outcome: ...
- Notes: custom/NOTE.md section, if any
This week was written afterwards (2026-12-03) from custom/output/RUNS.md and custom/NOTE.md.
-->

### 2026-11-13 · 🚀 Runs — Replication: greedy and sampling on all 1027 questions
- Goal: reproduce Qwen3-Omni-Instruct on the benchmark with the model card settings (greedy for evaluation; the vLLM snippet's sampling as second option).
- Runs: `qwen3omni-instr_av_greedy_full`, `qwen3omni-instr_av_sample-s1234_full`; repeats on sub200 `qwen3omni-instr_av_greedy_sub200-r2`, `qwen3omni-instr_av_sample-s4321_sub200`; checks `..._check10`, `..._check50`, `..._onepervideo_stats`.
- Status: scored. Greedy permissive Acc. 29.2, sampling 30.4.
- Notes: custom/NOTE.md "Run-to-run variability (plan)", "Step 2".

### 2026-11-16 · 🚀 Runs — Constrained JSON output (not part of the replication)
- Goal: about a third of the timestamps lack brackets and ~10% of the answers loop, so the strict parser discards them. vLLM structured outputs force the JSON format with the same prompt.
- Runs: `qwen3omni_av_greedy-json_sub100`, `qwen3omni_av_greedy-json_full`.
- Status: scored. Strict Acc. goes from 20.0 (free) to 28.5; permissive Acc. about the same.
- Notes: custom/NOTE.md "Constrained decoding experiment".

### 2026-11-17 · 💡 Decision — max_tokens 2048 for free greedy runs
- ~80% of the run time went into the 102 answers that loop until 16384 tokens; none of them is grounded. Greedy output does not depend on max_tokens, so 2048 keeps the normal answers.
- Runs: `qwen3omni_av_greedy_maxtok-2048` (the baseline of the masking runs).

### 2026-11-17 · 🚀 Runs — Modality ablation: video only, audio only, text only
- Goal: how much each input alone gives (paper Table 6(d)). Missing input omitted, repository prompt for that input; two runs per input.
- Runs: `qwen3omni_{v,a,t}_greedy_r1`, `..._r2`.
- Status: scored. Permissive Acc.: audio only 20.6 / 20.5, video only 16.5 / 16.6, text only 8.1 / 8.1 (paper, both-runs rule: audio 18.2, video 12.5).
- Notes: custom/NOTE.md "Modality ablation".

### 2026-11-18 · 🚀 Runs — Audio GT masking
- Goal: does the model use the annotated audio evidence? The GT audio intervals (± 1 s) are replaced by silence or noise; control: random segments of the same lengths. 4 conditions x 2 repeats, all 1027 questions.
- Runs: `qwen3omni_av-maskev-{silence,noise}_greedy_r{1,2}`, `qwen3omni_av-maskrand-{silence,noise}_greedy_r{1,2}`.
- Status: scored. Viewer page "🔇 Audio masked runs".
- Notes: custom/NOTE.md "Audio-evidence masking".

### 2026-11-20 · 🐛 Fix — Exact recreation of av_env
- `custom/env/create_av_env_exact.sh` rebuilds av_env exactly (conda explicit list + pip freeze).

### 2026-11-23 · 🚀 Runs — Video GT masking
- Goal: same question for the visual evidence. The frames of the GT visual intervals (± 1 s, whole frame pairs) are replaced by black or noise frames; control: random segments. 4 conditions x 2 repeats, all 1027 questions.
- Runs: `qwen3omni_av-vmaskev-{black,noise}_greedy_r{1,2}`, `qwen3omni_av-vmaskrand-{black,noise}_greedy_r{1,2}`.
- Status: scored.
- Notes: custom/NOTE.md "Visual-evidence masking".

### 2026-11-23 · 📊 Result — Masking the GT evidence lowers accuracy, random masking does not
- Audio: GT masked vs random about −3 to −5 points of Acc.; video: about −6 to −7. Significant in both repeats (McNemar).
- Tables in the highlights (`scripts/gt_mask.py`).
- ⚠️ These runs are from before the determinism fix (2026-12-01): r1 and r2 differ a little.
