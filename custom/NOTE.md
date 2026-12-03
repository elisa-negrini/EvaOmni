# Replicating Qwen3-Omni-30B-A3B-Instruct on EvaOmni — implementation notes

Goal: reproduce Table 2 (Acc. / C.G. / B.G.) of the paper for
Qwen3-Omni-30B-A3B-Instruct, locally, without modifying any original repo file
or `data/`. New code is in `custom/`; outputs go to `custom/output/`.

Paper reference values:

| | Acc. | C.G. | B.G. |
|---|---:|---:|---:|
| Level 1 | 28.6 | 5.1 | 0.6 |
| Level 2 | 22.4 | 3.4 | 0.4 |
| Level 3 | 22.2 | 2.4 | 0.1 |
| Overall | 25.2 | 4.0 | 0.4 |

## Step 0 — scoring (`custom/score.py`)

- The metrics come from the authors' code. `compute_grounded_scores` and
  `parse_evidence_interval` from `scripts/eval_example.py`, and
  `parse_model_output` from `scripts/eval_gemini.py`, are **imported** by file
  path with `importlib`, not copied. Importing `eval_gemini.py` needs `requests`.
- Input format (written by our adapters): a JSONL file, one line per attempt,
  with `qa_id`, `status` (`"ok"` means inference returned text) and
  `raw_response`. The last line for each qa_id wins.
- **Strict** mode uses `eval_example.parse_response`. It is all-or-nothing: valid
  JSON, `answer` exactly one of A–H, both evidence lists present, every
  timestamp `[mm:ss,mm:ss]` with end > start. If anything is malformed, the
  question scores zero on all metrics, including Acc.
- **Permissive** mode uses `eval_gemini.parse_model_output`, which accepts
  fenced JSON, JSON embedded in prose, or a bare letter as a last resort. Each
  interval is then read with `parse_evidence_interval` (accepts `m:ss`,
  `hh:mm:ss`, decimals). Unreadable intervals are dropped one by one, and the
  remaining intervals and the letter still count.
- Missing questions and failed inference score zero and stay in the
  denominator (n = 1027), as in paper App. D.3.
- Accuracy CI (REMOVED on 2026-12-01, with the authors' Mean / Thr@0.3/0.5/0.7:
  see "E0" at the end): Wilson 95% interval, binomial over the questions of each
  group. No CI is computed for C.G. and B.G. **Caveat:** this interval measures
  variability due to *sampling the questions*. We evaluate on the *same*
  questions as the paper, so it is NOT the right yardstick for judging the
  replication. The right one is our own **run-to-run variability** (see
  "Run-to-run variability" below). The Wilson interval is useful only for
  comparing against baselines, or for generalising beyond these 1027 questions.
- Permissive answer sources (diagnostic). `eval_gemini.parse_model_output`
  takes the first isolated A–H, ignoring case. In free text, the English
  article "a" therefore becomes answer "A". The report splits permissive
  answers into `json_letter` (the JSON "answer" field is exactly one letter),
  `json_nonstandard` (JSON whose "answer" field is longer text; the letter is
  taken from that field), `free_text` (no JSON at all; the letter comes from
  the raw text) and `none`. For each group it gives n, the letter
  distribution and the accuracy within the group.
  `permissive_no_free_text` is the permissive score with `free_text`
  recoveries set to zero (denominator still 1027). The original function is
  not modified.
- Letter distribution: always saved and printed, overall and per level, for
  ground truth, strict predictions and permissive predictions
  (`none` = no usable letter).
- Baselines: always "A", and chance = mean over questions of 1/n_options.
  Options are counted with the regex `^[A-Z]\. `.
- Self-test (`custom/selftest_score.py`): annotations as predictions give 100
  everywhere; a wrong letter with perfect evidence gives 0 everywhere; missing
  rows keep the denominator at 1027; parser edge cases behave as expected.

### Dataset facts that matter for interpretation

- 1025 of 1027 questions have **8 options (A–H)**. qa 209 has 9 (A–I) and qa 483
  has 6. The overall chance level is therefore **12.5%**, not 25% as said in
  §3.1 of the paper. qa 649 looks like 16 lines but has 8 options with line
  breaks inside them.
- Both authors' parsers accept only A–H, so for qa 209 option "I" can never be
  scored, but its correct answer is "A" and is unaffected.
- Answer letters are unbalanced: "A" is correct in 19.2% of the questions. By
  level: L1 11.7%, **L2 27.4%**, L3 17.0%. "Always A" scores higher than the
  paper's Qwen3-Omni-Instruct on Level 2 (22.4%) and higher than Qwen2.5-Omni-7B
  overall (16.4%).
- All reference timestamps are in strict `[mm:ss,mm:ss]` format, and every
  question has at least one audio and one visual evidence interval.
- `data/resized_video/` is already 1 FPS, with the longer side at 480 px (e.g.
  480x270) and AAC 48 kHz audio.

### Possible differences from the paper (scoring)

- The paper does not say whether its numbers are strict or permissive; we
  report both. App. D.3 says that "comma-based decimal timestamps are
  normalized numerically". It is not clear what this means, and neither of our
  modes does it explicitly.
- Permissive mode inherits the authors' letter fallback (`\b[A-H]\b` on the
  raw text). On prose output it can pick up a spurious "A" (e.g. "A man…").
  See `answer_sources` and `permissive_no_free_text` in the report.

## Run-to-run variability (plan)

The model card has two decoding settings:
- Section "Setting for Evaluation": **Instruct models use greedy decoding**,
  no system prompt, text after the multimodal input, video at fps=2 (the paper
  uses 1 FPS).
- The vLLM code snippets: sampling with temperature=0.6, top_p=0.95, top_k=20,
  max_tokens=16384, `LLM(seed=1234)`.

The paper only says "settings recommended in their model cards", so we do not
know which one the authors used. Approved plan, in this order:
1. Full run (1027) with greedy decoding, the most likely setting since the
   model card prescribes greedy for evaluating Instruct models. It is compared
   with the paper first.
2. Full run (1027) with the snippet's sampling: temperature=0.6, top_p=0.95,
   top_k=20, seed=1234.
3. Repeats on `custom/subsets/sub200.json`: 200 questions, stratified 85/85/30,
   drawn once with `random.Random(20261113)` and frozen for future
   experiments.
   - Greedy repeated identically: measures vLLM non-determinism.
   - Sampling repeated with a DIFFERENT seed (4321): measures sampling
     variability. The same seed would only measure non-determinism.
   - Report the per-metric differences between repeats and the question-level
     agreement (fraction of identical letters).

Seeds: `LLM(seed=seed)` as in the model card. In addition, each sampled request
gets `SamplingParams(seed=sha256(f"{seed}-{qa_id}"))`, so that a question's
sample does not depend on batching or on which GPU it lands on.

A difference from the paper is meaningful only if it is clearly larger than
this run-to-run spread.

## Step 1 — engine and adapter (`custom/run_qwen_omni.py`)

- Engine: vLLM 0.17.1 (in `av_env`, see below), offline `LLM` class, V1 engine. The model
  card's `VLLM_USE_V1=0` and its vLLM fork (0.9.2-based) are obsolete;
  upstream support is in `vllm/model_executor/models/qwen3_omni_moe_thinker.py`.
- Text-only output: vLLM maps `Qwen3OmniMoeForConditionalGeneration` to
  `Qwen3OmniMoeThinkerForConditionalGeneration` and skips the `talker.` and
  `code2wav.` weights. No speech component is loaded.
- Audio of the video: as in the model card, `qwen_omni_utils.process_mm_info(
  messages, use_audio_in_video=True)` extracts the audio track (PyAV,
  resampled to 16 kHz with librosa). The audio is passed as a separate `audio`
  item, with `mm_processor_kwargs={"use_audio_in_video": True}`. vLLM checks
  that the audio and video items are paired, and interleaves them in time.
- FPS and time encoding: in vLLM 0.17.1 the M-RoPE time step for video is
  `second_per_grid_ts * position_id_per_seconds(13)`. vLLM falls back to
  `second_per_grid_ts = 2.0` when the key is absent, and the HF processor
  outputs a key with a different name (`video_second_per_grid`), so the
  fallback is what is used. With `temporal_patch_size = 2`, 2.0 s/grid
  corresponds exactly to **1 FPS**, which matches `resized_video`. To be
  verified empirically in step 2 (grid_t × 2 = number of frames).
- `qwen_omni_utils` defaults to FPS=2.0. On our 1 FPS files it clamps to all
  frames. We pass `fps: 1.0` explicitly in the message. The number of frames is
  floored to an even number (FRAME_FACTOR=2): with an odd frame count the last
  frame (last second) is dropped and `sample_fps` becomes e.g. 0.9966 (video
  179: 293 frames -> 292). vLLM still assumes exactly 2.0 s per temporal grid,
  an error of at most 1 s at the very end of the video.
- The HF video processor in transformers 4.57.6 has `do_sample_frames=False`,
  so the frames from qwen_omni_utils are not resampled again.
- Frame size: qwen_omni_utils is called as in the model card, i.e. with the
  default `image_patch_size=14` (factor 28): 480x270 -> 476x280, bicubic. The
  HF processor inside vLLM then resizes again to multiples of 32 (patch 16,
  merge 2). This double resize is what the model card's pipeline does. Measured
  token counts are in the `input` part of each record of `output.jsonl`.
- No system prompt (the chat template adds none by default). The message order
  is video first, then the text. The prompt is `PROMPTS["video_audio"]` from
  `prompts.py`, filled with `.format(question=..., options=...)` and no strip
  (no record has leading or trailing whitespace).
- `limit_mm_per_prompt={"image": 0, "video": 1, "audio": 1}` (the model card has
  3/3/3). This only affects memory pre-allocation, not outputs.
- Failures: a batch that raises is retried one request at a time. A failing
  request is recorded with `status=error`; prompts longer than
  `max_model_len` get `error_type=prompt_too_long`. They score zero and stay in
  the denominator. `--resume` retries errors, except `prompt_too_long`.
- Context: `max_model_len = 65536` (= `max_position_embeddings`; the model
  card uses it for 4-GPU serving, and 32768 for 1 GPU). Rough estimate: about
  65 video tokens/s at 480x270 plus the audio tokens, so a 12-minute video
  needs about 55k+ tokens and would not fit in 32768. To be measured in step 2.
- Parallelism: 4 independent replicas (one per GPU, TP=1, data parallel over
  qa_id shards). The bf16 thinker is about 62 GB, which leaves about 30 GB of
  KV cache per GPU.
- Model revision pinned: `26291f793822fb6be9555850f06dfe95f2d7e695`.

## Environment `av_env` (`custom/env/`)

- New conda env, independent of `vllm_env`, built from `vllm_env`'s pip freeze
  (`custom/env/av_env_base_requirements.txt`, the same as the freeze except the
  non-portable `packaging @ file://` line, replaced by `packaging==25.0`). The
  recipe is in `custom/env/create_av_env.sh`.
- Same versions as vllm_env: Python 3.12.13, vllm 0.17.1, torch 2.10.0+cu128,
  transformers 4.57.6, numpy 2.2.6 (and every other pinned package). Python
  comes from conda-forge rather than defaults: same version, different build.
- Added: qwen-omni-utils 0.0.9, librosa **0.11.0**, audioread, soundfile, and
  ffmpeg 9.0.2 (conda-forge).
  - librosa must be < 1.0: qwen_omni_utils passes `audioread.FFmpegAudioFile`
    objects to `librosa.load`, and librosa 1.0 removed audioread support.
  - audioread is an undeclared dependency of qwen_omni_utils.
  - audioread decodes the audio with the `ffmpeg` binary. `vllm_env` has no
    ffmpeg, so the model-card pipeline could not read the video audio there.
    `run_qwen_omni.py` puts the interpreter's `bin/` first in PATH.
- `pip check` reports only "decord 0.6.0 is not supported on this platform".
  The same message appears in vllm_env: the decord wheel is tagged cp36, but it
  imports and reads our videos correctly. decord is the video reader that
  qwen_omni_utils selects.

## Organisation

- `custom/output/<run_name>/` holds one folder per run (since 2026-11-16):
  - `info.txt`: run information and settings (see below);
  - `output.jsonl`: one record per answered question, written during the run
    (append + fsync, the last record per qa_id wins, as in the repo's
    `eval_example.py`). Each record is pretty-printed JSON over several lines:
    qa_id, video_id, level, capability, time, status (+ error_type/error),
    `input` (video_seconds, frames, frame size, sample_fps, audio_seconds,
    audio_peak, preprocess_s, prompt/video/audio/text tokens,
    video_tokens_per_temporal_grid, context_fraction) and `output`
    (stop_cause, n_output_tokens, raw_response). Values shared by all
    questions (sampling params, max_model_len) are only in info.txt. Several
    workers write the same file under a lock;
  - `evaluation/` (written by score.py): `results.json` (summary per mode and
    level (Acc./C.G./B.G. and grounding detail; 95% CI until 2026-12-01), by_capability,
    baselines, diagnostics, intervals_summary, probs_summary,
    input statistics, one entry per question with ground truth, prediction and
    scores in every mode) and `evaluation.txt` (see below).
  There is no logs/ folder: worker output goes to the terminal; the shard of
  each worker is passed on its command line.
  `custom/output/RUNS.md` is the index. If the name already exists, the run
  goes to `_v2`, `_v3`, ...
- Runs made before 2026-11-16 have responses_w*.jsonl, input_stats_w*.jsonl,
  scores.json, paper_comparison.md, logs/, config.json, env.txt. The code still
  reads them (`runinfo.load_outputs`, `runinfo.read_run_meta`,
  `score.run_scores`), so they can be re-scored, resumed and compared.
- info.txt starts with a `[run]` and a `[settings]` section (one
  `key : <JSON>` line each, `custom/runinfo.py`); `--resume <exact folder>`
  requires identical `[settings]` (idea from the repo's
  `eval_example.py` run_config.json). Resume / finish / scoring lines are
  appended below. Runs made before 2026-11-16 have config.json + env.txt
  instead; they are still read (fallback in `runinfo.read_run_meta`).
- Since 2026-11-16 no tool writes `_`-folders in `custom/output/`: the scorer
  self-test uses a temporary folder, `test_maxlen.py` and `compare_runs.py`
  only print. Folders like `_failed/`, `_superseded/`, `_comparisons/`,
  `_logs/`, `_selftest/`, `_tests/` are left over from earlier work.
- `custom/media/muted/` contains copies of the videos with the audio track
  kept but silent (`custom/tools/make_muted_videos.py`). The video stream is
  copied bit-for-bit, and the silent audio has the same sample rate, channel
  layout and duration as the original audio track. Some originals have audio
  up to 0.3 s longer than the video, so `-shortest` would have shortened the
  audio. Every file is verified (identical decoded frames, all samples zero,
  audio duration within 0.05 s) and listed in `manifest.json`.
- `custom/subsets/` holds frozen qa_id lists (`custom/tools/make_subsets.py`,
  which never overwrites): `sub200`, `check10-l1`, `check50`, `onepervideo`.

## Problems found while bringing the adapter up (step 2)

1. **fork vs spawn**: CUDA is initialised in the worker before vLLM starts its
   engine-core subprocess. The worker sets `VLLM_WORKER_MULTIPROC_METHOD=spawn`.
   The crashed run is archived in `custom/output/_failed/..._crash-fork`.
2. **vLLM 0.17.1 bug with `use_audio_in_video` and the multimodal processor
   cache** (`vllm/multimodal/cache.py::get_and_update_item` +
   `qwen3_omni_moe_thinker.py::_maybe_apply_prompt_updates`). When the same
   video is seen again, the cache returns the video item as `None`. The check
   `if item and item["use_audio_in_video"].data` then sets
   `use_audio_in_video=False`, the audio placeholder cannot be applied, and an
   `AssertionError: Failed to apply prompt replacement for mm_items['audio'][0]`
   is raised. **This affects every question after the first one on the same
   video** (2.6 questions per video on average). It fails loudly rather than
   silently. Workaround: `mm_processor_cache_gb=0`, so every request
   re-processes its video. KV prefix caching stays enabled. In addition, every
   response is checked: a prompt with 0 audio or 0 video tokens is recorded as
   `error_type=mm_tokens_missing`. The model card's own vLLM example would hit
   this bug on any dataset with several questions per video, unless their
   version did not cache.
3. **CUDA OOM in the vision encoder** with `gpu_memory_utilization=0.95` (the
   model card's value) on a 577 s video. Model weights take 59.4 GiB; at 0.95
   the KV cache gets 28.9 GiB and there is not enough room left for the ViT
   activations of about 290 frame-pairs. We use **0.80** plus
   `PYTORCH_ALLOC_CONF=expandable_segments:True`. This is a memory setting only,
   so outputs are unaffected. If the engine dies, the worker exits WITHOUT
   recording the remaining questions, so `--resume` retries them instead of
   scoring them as failures. Archived in `_failed/..._crash-oom-cachebug`.
4. **vLLM 0.17.1 bug in `merge_interleaved_embeddings`**
   (`qwen2_5_omni_thinker.py`, called by Qwen3-Omni when
   use_audio_in_video=True). The function decides which embedding is video and
   which is audio only from token counts, as if the step held a single
   request. With `max_num_seqs=8`, chunked prefill put parts of two requests
   in one step: the audio of request A, which is smaller than A's video, was
   classified as video, and the engine crashed with
   `shape mismatch: value tensor of shape [10064, 2048] cannot be broadcast to
   indexing result of shape [13520, 2048]` (stats run, after 56/392 videos).
   In rare size coincidences the mix-up could even be silent (2026-12-02: in fact it is
   silent in most multi-request steps, and now patched: see "Several requests per engine
   step" under "Deterministic runs"). Fix:
   **`max_num_seqs=1`**, one request per engine step. Within a single request
   the order is always [video slice, audio slice], which is handled
   correctly. This is also a run setting (`[settings]`), so `--resume` cannot mix
   values. With one request per step, batch composition is no longer a source of variation; any residual non-determinism is measured by the greedy repeat on sub200.
   Note: comparing the superseded check10 (8 requests together) with the new one (one at a time) does NOT measure non-determinism, because the batched run could have been altered by this very bug. The real measure is the sub200 greedy repeat.
   Cost: little, since the time is dominated by prefill (prompts of 10k–62k
   tokens, outputs of about 70 tokens). All runs made before this fix
   (check10 x2, a partial check50, partial stats) are in
   `custom/output/_superseded/` and must not be used.

## Long videos: the 768-frame cap (found in step 2b)

`qwen_omni_utils` caps videos at `FPS_MAX_FRAMES = 768`. A video longer than
768 s (e.g. video 036, 779 s) is uniformly subsampled to 768 frames
(`sample_fps` 0.986). vLLM, however, assumes exactly 2.0 s per temporal grid
(1 FPS) for the time encoding, so the model's internal clock for such videos
drifts by up to about 11 s at the end. The audio is not subsampled and keeps
its correct timing, so audio and video positions disagree slightly near the
end. This is what the model-card pipeline does with these files, so we keep
it, but it is a possible source of grounding error on the longest videos. The
number of affected videos and questions is in the step-2b stats run.

## Step 2 — results of the three checks (runs with max_num_seqs=1)

### (a) Audio reaches the model — PASSED
`qwen3omni-instr_av_greedy_check10` vs `qwen3omni-instr_av-mute_greedy_check10`
(10 Level-1 questions; comparison in
`custom/output/_comparisons/..._check10__vs__..._check10.json`):
- Raw responses identical: 0/10; same letter: 8/10.
- Identical prompt structure: same number of video tokens 10/10 and of audio
  tokens 9/10 (the remaining one differs by 1 token because of AAC padding).
  The only thing that changes is the audio content (peak about 0.5–1.0 in the
  normal run, 0 in the muted run).
- With silent audio the model often cites `[00:00,00:01]` as evidence.
  Acc. is 2/10 in both runs (meaningless on 10 questions); C.G. 10 -> 0,
  B.G. 2.5 -> 0.
- Audio rate: exactly 13.0 audio tokens per second on every video.

### (b) Input sizes and truncation (`qwen3omni-instr_av_greedy_onepervideo_stats`, all 392 videos)
- Frames = video seconds at 1 FPS (floored to an even count). The 768-frame
  cap applies to 1 video only (036, 779 s, 1 question).
- Frame sizes after qwen_omni_utils: 476x280 for 341 videos (135 video tokens
  per 2 frames); other aspect ratios for the rest (up to 165 tokens per 2
  frames for 4:3 videos at 476x364).
- Prompt tokens: min 4945, median 33399, max 62265 (of 65536). Video tokens up
  to 52800, audio tokens up to 10125. Three videos use more than 90% of the
  context.
- **1 video does not fit**: video 293 (692 s, 4:3, 480x360 -> 476x364) needs
  66475 tokens, 939 more than 65536. It has **4 questions** (qa 412, 457, 669
  L2; 790 L1). With the current policy they are recorded as
  `prompt_too_long` and score zero (0.4% of the benchmark).
- No other truncation or error. No video has a silent audio track. Audio and
  video durations differ by at most 0.49 s.
- Preprocessing (decord + audioread/librosa): median 2.5 s per video.

### (c) Response format (`qwen3omni-instr_av_greedy_check50`, 50 questions)
- 47/50 are a JSON object in a ```json fence (fences are accepted by both
  parsers).
- 3/50 hit `max_tokens=16384` (`finish_reason=length`), all Level 3: the
  model writes `"answer": "X"` correctly and then loops on evidence intervals
  past the end of the video (up to "61:52"). Classified `truncated_json`; the
  permissive letter is the real answer field.
- **Timestamp format**: 109 timestamps in total, 67 (61%) in the strict
  `[mm:ss,mm:ss]` format. The rest have **no square brackets**
  (`"03:51,03:52"`), are single points (`"00:14"`), or are zero-length
  (`"08:00,08:00"`).
  - Strict parsing fails on 17/50 questions (14 invalid timestamp, 3
    truncated JSON).
  - The authors' `parse_evidence_interval` also requires brackets, so
    bracket-less intervals give **no grounding credit in either mode**.
    That is why C.G./B.G. are the same in strict and permissive (11.0/4.2),
    while Acc. is 22 vs 30.
- Predicted intervals are short: median 2 s (GT median 5 s, up to 31 s), and
  usually one interval per modality, often the same for audio and visual.

## Decisions after step 2

- **Video 293** (692 s, 4:3, 66475 prompt tokens > 65536) is left as is. Its
  4 questions (qa 412, 457, 669 L2; 790 L1) are recorded as
  `status=error, error_type=prompt_too_long` and score zero in every scoring
  mode (0.4% of the benchmark; at most -0.4 points of overall Acc.). We do
  not lower its resolution or drop frames.
- **Video 036 lasts 779 s**, longer than the 1–12 minutes stated by the paper
  (§3.3, App. A.1). It is the only video above 768 s (the qwen_omni_utils
  frame cap; see "Long videos" above) and has 1 question.
- `max_tokens = 16384` (model card) is kept.

## Output length vs max_model_len

- vLLM 0.17.1 source (`v1/core/sched/utils.py::check_stop`): a request is
  finished when `num_tokens >= max_model_len` **or**
  `num_output_tokens >= max_tokens`. Both give `FINISHED_LENGTH_CAPPED`,
  i.e. `finish_reason="length"`. There is **no error**: the output is
  truncated. Only a prompt that is already longer than max_model_len is
  rejected at input validation (video 293).
- For the longest fitting video (036, 62265 prompt tokens) at most
  65536 − 62265 = 3271 output tokens are possible. A normal answer is about
  70 tokens, so this only matters for degenerate looping outputs.
- Every answer stores `stop_cause` (`natural_stop` / `max_tokens_reached` /
  `max_model_len_reached`, derived from vLLM's finish_reason, prompt length
  and output tokens), `n_output_tokens` and `prompt_tokens`. Runs made before
  this was added (check10, check50) have only `finish_reason` and
  `n_output_tokens`.
- Empirical check: `custom/tools/test_maxlen.py` (video 036, ignore_eos=True,
  so the model cannot stop before the context is full) -> result in
  `custom/output/_tests/maxlen_036.json`. **Not run yet**: on 2026-11-13 at
  16:00 the 4 GPUs were taken by another user's job (about 47 GB each, 100%
  utilisation), and our model needs about 76 GB per GPU.

## Scoring additions (after step 2)

- `diag_no_brackets` (**diagnostic only**, never a main number): permissive
  parsing, plus an interval written `mm:ss,mm:ss` without square brackets is
  accepted. Single points (`"00:14"`), zero-length intervals and
  end < start stay invalid. It shows how much C.G./B.G. are lost purely to the
  bracket format. RUNS.md has a separate column for it.
- `format_errors` in evaluation/results.json counts format problems:
  - per question: fully_well_formed, json_truncated, no_json_free_text,
    answer_not_single_letter, missing/empty evidence lists,
    generation_cut_*, has_<timestamp problem>;
  - per timestamp: strict_ok, missing_brackets, single_point, zero_length,
    end_before_start, readable_non_strict, other_unparseable,
    beyond_video_end (end > video duration + 1 s; syntactically valid, so it
    still counts in the authors' scorer).
  Example qa_ids are kept for each category.
- `stop_causes` counts in evaluation/results.json.
- `RUNS.md` is rebuilt from all run folders at every scoring, so it cannot
  drift from them.
- `score.py --run-dir` writes `evaluation/evaluation.txt`: Table 2 of the paper, every
  mode per level and overall with the difference ours − paper (95% CI until 2026-12-01),
  baselines, and the main diagnostics. (It replaces the former
  `tools/compare_paper.py` / `paper_comparison.md`; `evaluation/results.json`
  replaces scores.json and input_stats_summary.json.)
- `custom/tools/compare_runs.py A B` recomputes Acc./C.G./B.G. on the
  questions the two runs have in common (e.g. sub200-r2 vs the same 200
  questions of the full run), per mode, and reports: letters changed (also by
  level), correctness flips, and the number and mean size of per-question
  changes in C.G./B.G. It only prints (no file).

## Running the long runs by hand: `custom/run_weekend.sh`

- The runs are launched by hand from tmux, on ONE GPU (`--gpu N` or `GPU=N`),
  never automatically. Order: max_model_len test -> greedy full -> greedy
  sub200-r2 -> (optional) sampling s1234 full -> (optional) sampling s4321
  sub200. Each run is followed by scoring and the comparisons.
- The script refuses to start a step if the GPU has less than 80000 MiB
  free (it does not wait and does not share), and refuses to start a run whose
  folder already exists (that would otherwise silently become `_v2`). For an
  interrupted run, use `--resume <folder>` as explained at the top of the file.
- `--dry-run` prints every command. No log file is written; redirect with
  `2>&1 | tee <file>` if needed.
- The runner now exits non-zero if a worker died or any question failed for a
  reason other than `prompt_too_long` (video 293), so `set -e` stops the
  script.
- Estimated time on 1 GPU (from check50: about 5 s per normal question; an
  output that loops until max_tokens takes about 6 min, at about 47 tokens/s
  with max_num_seqs=1; 3 of 8 Level-3 questions looped in check50):
  test about 5 min, greedy full about 4–8 h, sub200 about 1–2 h each,
  sampling full about 4–8 h. The uncertainty comes from how many answers loop
  to 16384 tokens.

## Constrained decoding experiment (`--constrained json`, 2026-11-16) — NOT part of the replication

Why: in the greedy full run about a third of the timestamps have no brackets
(`"03:50,03:52"`) and about 10% of the answers loop until max_tokens. The
authors' strict parser then discards the whole answer. The prompt already asks
for `"[mm:ss,mm:ss]"` twice, so changing the prompt would not help and would
depart from the paper. Instead, `--constrained json` keeps the prompt identical
and lets vLLM allow only the tokens that keep the output valid against a JSON
schema (`evidence_schema()` in `run_qwen_omni.py`).

- Enforced: a JSON object with `answer`, `visual_evidence` and `audio_evidence`
  in this order; `answer` is one of the question's option letters (A–H; qa 209:
  A–I; qa 483: A–F); `time` matches `^\[\d{2}:[0-5]\d,\d{2}:[0-5]\d\]$`;
  at most 100 intervals per list (user's choice: 100, not 10).
- Not enforced (left to the model): how many intervals (0 is allowed), end >
  start, times within the video. Whitespace and line breaks are free.
- Side effect: no Markdown fence is possible, so the output must start with `{`
  (the free model usually starts with ```` ```json ````).
- Backend: vLLM `auto` resolves to xgrammar 0.1.29 for this schema (checked with
  `has_xgrammar_unsupported_json_features`). Checked offline (CPU, Qwen
  tokenizer): the grammar accepts the prompt's format, compact JSON, empty
  lists and 100 intervals; it rejects no brackets, single points, seconds > 59,
  fences, other field orders, a letter outside the options, text after the
  letter, and 101 intervals.
- The `structured_output` block is added to `[settings]` only when the option
  is used, so the settings of unconstrained runs are unchanged (checked: they
  are still identical to those of the running `qwen3omni_av_greedy_sub100`,
  so `--resume` keeps working).
- Run: `bash custom/run_test_sub100_json.sh <gpu>` →
  `qwen3omni_av_greedy-json_sub100`, then compare with
  `qwen3omni_av_greedy_sub100` using `custom/tools/compare_runs.py`.

## max_tokens 2048 for free greedy runs (2026-11-17)

In `qwen3omni-instr_av_greedy_full` about 80% of the run time (≈4.5 of 5.5 h)
went into the 102 answers that loop until max_tokens (1.6M of 1.66M generated
tokens). All 102 are loops inside the evidence list; the longest answer that
stopped by itself has 338 tokens; none of the 102 has C.G. > 0 in any mode.
Greedy generation does not depend on max_tokens (it only stops earlier), so with
max_tokens 2048 the normal answers are unchanged and the loops score as before
(strict: 0; diagnostic: same letter, no evidence). The adapter default stays
16384 (model card); 2048 is passed explicitly by
`custom/run_full_greedy_maxtok2048.sh` → `qwen3omni_av_greedy_full_maxtok-2048`.
Not for sampling (one sampled answer stopped by itself after 12,746 tokens) and
not for constrained runs (answers with 100 intervals reach ≈4,200 tokens).

## Modality ablation: video only, audio only, text only (2026-11-17)

- `--input-mode v` (video frames, no audio), `a` (the video's audio track, no
  frames), `t` (question and options only). The missing input is **omitted**,
  no placeholder (no black frames, no silent audio: that variant is `av-mute`).
  The repository's prompts.py has a prompt for each input (`video_only`,
  `audio_only`, `text_only`) that tells the model what it has; we use it.
- Checked on CPU: `v` frames and `a` waveform are bit-identical to those of `av`
  (`a` uses the same `process_audio_info` call, without reading frames); the
  chat template puts `<|audio_pad|>` / `<|video_pad|>` / nothing before the text.
  The `[settings]` of `av` runs are unchanged (checked), so `--resume` still works.
- Scoring (`score.py`): the evidence lists the prompt does not ask for are scored
  as empty in every mode (strict: JSON re-validated with them set to []). So
  C.G. <= Acc/2 and B.G. = 0 by construction, as in the paper's Table 4
  (MiMo audio-only 30.0 / 10.0 / 0.0). evaluation.txt adds the grounding of the
  given modality alone. `av` scores unchanged (checked on 3 runs).
- Paper: Table 6(d) gives Qwen3-Omni-Instruct audio-only 18.2 and video-only
  12.5, accuracy only, counting a question as correct only if it is correct in
  BOTH of two independent runs (text-only there uses other models). Table 4 has
  no Qwen3-Omni. App. A.4: Qwen3-Omni itself was used to screen out questions
  answerable with one modality, so low unimodal scores are expected by design.
- Two runs per input (all lines in `custom/run_unimodal.sh`, after three 10-question tests),
  `custom/tools/both_runs_acc.py RUN_1 RUN_2` for the paper's "both" rule.
  On the two greedy av runs the rule gives 27.4 (diag) vs 29.2 / 28.5 per run.
- The paper does not say how the missing modality was handled (omitted or
  placeholder); omitting it is our choice, consistent with the prompts.

## Audio-evidence masking (2026-11-18)

- Question: does the model use the annotated audio evidence? For each question the
  audio evidence is replaced (not cut) on a copy of the 16 kHz waveform, just
  before the request (`custom/audio_mask.py`, `--audio-mask` in
  `run_qwen_omni.py`, av only). Length, timing, audio tokens, frames and prompt
  are as in av. The waveform from `preprocess` is shared by all questions of a
  video, hence the copy.
- Segments: each `evidence.audio` interval +/- 1 s (`--mask-pad`, annotations
  have 1 s resolution), clipped to the track, overlapping ones merged.
- Fill: `silence` (zeros) or `noise` (white Gaussian, RMS of the whole original
  track, seed from qa_id, clipped to [-1, 1]). 10 ms linear fade inside each
  segment; samples outside are untouched (self-test).
- Control (`--audio-mask random`): the same number of segments with the same
  lengths, uniformly placed (longest first) outside the padded evidence and not
  overlapping each other; seed from qa_id only, so positions are identical for
  silence and noise and across repeats. **7 questions** cannot fit them on their
  real track (qa 74, 376, 754, 770, 792, 816, 827; evidence 30–85% of the track):
  nothing is masked and the record says `control_infeasible: true`. Exclude
  them from evidence-vs-control comparisons.
- Each record has `input.audio_mask`: segments, masked seconds, noise RMS and the
  sha256 of the masked waveform. `custom/tools/viewer.py` (streamlit) rebuilds
  the masked audio with the same function and checks the hash, so what it plays
  is what the model received (after AAC encoding for the browser). Checked on
  video 179: viewer hash == run hash, for evidence/silence and random/noise.
- Runs: `custom/run_audiomask.sh`, 4 conditions x 2 repeats; reference: the two
  greedy av runs.

## Deterministic runs (2026-12-01)

Until 2026-12-01, greedy runs with identical settings were NOT reproducible: two
processes gave only 31-42% identical answers (base, no prefix caching,
VLLM_ENABLE_V1_MULTIPROCESSING=0 and vLLM batch-invariant mode alone all failed).
Runs made before this date therefore carry run-to-run noise.

Fix, ported from Cut-To-The-Chase (coruscant:~/Cut-To-The-Chase, main_mcqa.py and
models/qwen_proc.py), now ALWAYS applied by custom/run_qwen_omni.py (no flag):
- VLLM_BATCH_INVARIANT=1 (set before importing vLLM) + attention_backend=FLASH_ATTN;
- LLM(enforce_eager=True): no CUDA graphs, no torch.compile (the piece that was missing);
- random / numpy / torch seeded with --seed, cudnn.deterministic=True,
  cudnn.benchmark=False, CUBLAS_WORKSPACE_CONFIG=:16:8, PYTHONHASHSEED=--seed.

Verified on coruscant (RTX PRO 6000 Blackwell, vLLM 0.17.1, torch 2.10): 2 copies on
48 questions 48/48 identical; 4 copies of sub200 in parallel on GPUs 0-3, 200/200
identical in all 6 pairs, scores identical. No visible slowdown. Not verified on
other nodes / GPU models. The test runs and scripts were then deleted (they are in
commit 8de2cb7). Scores differ slightly from the earlier runs (different kernels):
do not compare runs made before and after this change; --resume of an older run
refuses to continue because [settings] differ.

### Several requests per engine step: fix of the merge bug (2026-12-02)

`--max-num-seqs N` with N > 1 now works (point 4 of "Problems found" fixed). The patch is
`custom/vllm_patch/evaomni_vllm_patch.py`, a vLLM general plugin (entry point in the
`.dist-info` folder next to it, found through PYTHONPATH, so it is also applied in the
engine-core subprocess; the env is not modified). run_qwen_omni.py enables it only when
`--max-num-seqs > 1` and then records `mm_merge_patch` in [settings]; runs with 1 are unchanged.

- Two bugs in vLLM 0.17.1 `Qwen3OmniMoeThinkerForConditionalGeneration.embed_input_ids`
  when a step holds the video/audio tokens of >1 request: (a) the global density check sees
  the text between requests, says "not interleaved", and the standard merge copies
  [vA, aA, vB, aB] in list order into the interleaved positions: SILENTLY WRONG (counts match);
  (b) if the check passes, the count-based split takes audio_A for video -> crash (the
  "shape mismatch" of the stats run). Fix: vision embeddings are recognised by their width
  (hidden x (1 + 3 deepstack)), vision -> non-audio multimodal positions, audio -> audio
  positions, each in list order. With one request it does the same tensor operations as vLLM.
- CPU unit test with synthetic interleaved requests: patch = ground truth; vLLM silently
  wrong (case a) and crashes (case b).
- Audit mode (`EVAOMNI_MM_MERGE_AUDIT=1`, runs vLLM's original code too on every step and
  compares): check50, N=4: 2 multi-request steps, original code silently wrong in both
  (8211 and 15833 positions); N=8: 6 steps, wrong in all 6. No crash in either. Full, N=8: 18 steps,
  16 silently wrong + 2 crashes.
- Results (coruscant, `custom/slurm/mns.sbatch`, greedy, max_tokens 2048, --answer-logprobs):
  every run is identical to `qwen3omni_av_greedy_full_lp` (raw text, letter logprobs, number
  of output tokens) on all its questions: determinism holds with batching.

  | run | N | questions | total time | identical to full_lp |
  |---|---|---|---|---|
  | qwen3omni_av_greedy_check50_lptest-lp | 1 | 50 | 9.5 min | 50/50 |
  | qwen3omni_av_greedy_check50_mns4(-audit) | 4 | 50 | 7.5 min | 50/50 |
  | qwen3omni_av_greedy_check50_mns8-audit | 8 | 50 | 7.5 min | 50/50 |
  | qwen3omni_av_greedy_sub200_mns1 | 1 | 200 | 71.0 min | 200/200 |
  | qwen3omni_av_greedy_sub200_mns4 | 4 | 200 | 45.5 min | 200/200 |
  | qwen3omni_av_greedy_sub200_mns8 | 8 | 200 | 40.0 min | 200/200 |
  | qwen3omni_av_greedy_full_lp | 1 | 1027 | 283.7 min | (reference) |
  | qwen3omni_av_greedy_full_mns8-audit | 8 | 1027 | 163.6 min | 1027/1027 |

  sub200: -36% (N=4), -44% (N=8); no preemption, no OOM (KV cache 160k tokens, prompts up
  to 57.6k tokens in sub200, 62.3k in full). The gain comes from sharing decode steps and
  overlapping one request's prefill with another's decode (prefill alone already fills the
  16384-token step budget). Full run: 283.7 -> 163.6 min with N=8 (-42%), with the
  audit on (its overhead is negligible: check50 7.52 vs 7.50 min). Full N=8: same 4
  prompt_too_long questions, identical evaluation tables. Audit on the full run: 18 of
  994 audio-visual steps held >1 request; the original vLLM merge would have been
  silently wrong in 16 and crashed in 2.
- Use `--max-num-seqs 8 --batch-size 8` (batch_size >= N, otherwise fewer requests are
  in flight). Results are comparable with N=1 runs made after 2026-12-01, but `--resume` of
  a run cannot switch N (it is in [settings]). Verified only on coruscant with free-output
  greedy runs; `--constrained json` and sampling not yet tested with N > 1.

### Exact recreation of av_env (2026-11-20)

`custom/env/create_av_env_exact.sh` rebuilds av_env exactly as it was on coruscant on 2026-11-20:

- `custom/env/av_env_conda.txt` = `conda list --explicit --md5` (Python and ffmpeg, all builds conda-forge);
- `custom/env/av_env_pip.txt` = `pip freeze`, 230 packages.

Compared with the 13-11 recipe, the main versions are the same. The difference is that the dependencies resolved by the extra packages (audioread 3.1.0, soundfile 0.14.0, soxr, pooch, scikit-learn, ...) and ffmpeg 9.0.2 are now pinned too.

## Visual-evidence masking (2026-11-23)

- Question: does the model use the annotated visual evidence? Same design as the audio
  masking, on the frames: for each question the frames of the visual evidence are
  replaced (not cut) on a copy of the frame tensor from qwen_omni_utils (T x 3 x H x W,
  after its resize, float with integer values), just before the request
  (`custom/video_mask.py`, `--video-mask` in `run_qwen_omni.py`, av only, not
  combinable with `--audio-mask` for now). Number of frames, video tokens, timing,
  audio and prompt are as in av. `[settings]` of av and audio-mask runs unchanged
  (checked on qwen3omni_av_greedy_maxtok-2048 and qwen3omni_av-maskev-noise_greedy_r1).
- Why replace and not delete (as the CVPR'27 TGR/ReGAP draft does, keeping the
  original timestamps of the remaining frames): in vLLM 0.17.1 the video time
  position is `arange(grid_t) * second_per_grid_ts * 13`, one step per video, so
  deleted frames would shift every later frame back in time, misalign it from the
  (intact, interleaved) audio, and break the timestamps the model writes. Keeping
  the gaps would need a patch to vLLM's M-RoPE positions.
- Frame time: the real timestamp of each kept frame, from qwen_omni_utils' own
  `calculate_video_frame_range` / `smart_nframes` + `linspace(...).round()`
  (decord header only). Frame k != second k in general: 201 of 392 videos have an
  odd source frame count, so indices drift by up to 1 frame (video 179: frame 228
  is at 229 s); video 036 is capped at 768 frames. Note that vLLM itself assumes
  exactly 2 s per frame pair (see "Long videos"): the mask follows the content.
- Segments: frame k is hit if `start - pad <= t_k < end + pad` (pad 1 s,
  `--video-mask-pad`), for each `evidence.visual` interval; then **widened outwards
  to whole frame pairs** (temporal_patch_size 2), so every temporal token is either
  fully masked or fully intact; merged. Example qa 1 (GT [03:50,03:59]): frames
  228..239 = 229..240 s. On all 1027 questions: median 10 masked frames (mean 16.6,
  max 252), median 2.6% of the video (max 56%); every question has evidence frames.
- Fill: `black` (zeros) or `noise` (white Gaussian per pixel and per frame, with the
  per-channel mean/std of the whole original video, rounded to 3 decimals; seed from
  qa_id; rounded to integers, clip [0, 255]). No fade. The noise is far out of
  distribution for the vision encoder ("TV snow"); it is still a valid condition
  because the random control uses the same fill: evidence vs control isolates the
  removal of that information. Comparing black vs noise directly is NOT meaningful.
- Control (`--video-mask random`): same number of segments and same lengths (in
  frame pairs), uniformly placed outside the padded evidence and not overlapping
  (the placement code of audio_mask.py); seed from qa_id only, so positions are
  identical for black and noise and across repeats. **4 questions** cannot fit them
  (qa 140, 247, 754, 792; evidence 41-56% of the video): nothing is masked and the
  record says `control_infeasible: true`. Exclude them from evidence-vs-control
  comparisons.
- Each record has `input.video_mask`: segments (frame indices and timestamps of the
  first and last masked frame), masked frames and fraction, noise mean/std, and
  the sha256 of the whole masked tensor. Cost on CPU: up to ~3.5 s per question
  (stats + hash of 1.2 GB for 768 frames); the per-question copy is at most 1.2 GB.
- Checks: `custom/selftest_video_mask.py` (synthetic, frame indices identical to
  qwen_omni_utils on 60/293/779-frame videos, pair alignment, fills, control);
  on real videos (179, 293, 036) through `process_mm_info`: timestamps match the
  frame count, frames outside the segments identical.
- Runs: `custom/run_videomask.sh`, 2 tests on check10-l1, then 4 conditions
  (evidence/random x black/noise) x 2 repeats; reference: the two greedy av runs.
  No viewer support yet.

## E0 — answer probabilities and descriptive measures (2026-12-01)

First step of the reliance experiments (plan: masking on GT vs on the model's own
intervals, ReGAP of Yan et al.). Nothing here changes what is generated or the
Acc. / C.G. / B.G. of any run.

### Answer probabilities (`custom/answer_probs.py`, `run_qwen_omni.py`)

- `--answer-logprobs`: `SamplingParams(logprobs=20)` (20 = vLLM 0.17.1 maximum). The
  answer letter is one token ('A'..'I' = ids 32..40) right after the token ' "'; the
  position is the first generated token whose preceding text ends with
  `"answer": "`. `output.answer_logprobs` keeps the log-probabilities of the
  question's letters there (null = not in the top 20), their total mass, the top-5
  tokens, the text and token ids before the letter (`answer_prefix`).
  Checked on CPU (`custom/selftest_answer_probs.py`) on the 1023 outputs of the free
  and the JSON full runs: the position is found in 1023/1023, the token there is a
  letter in 1023/1023, and chat template + `answer_prefix` re-tokenises to exactly
  the generated tokens in 1023/1023 (no merge at the boundary).
- `--forced-answer-from RUN` (implies `--answer-logprobs`): a second, 1-token request
  per question: this run's prompt and inputs (e.g. masked) + RUN's `answer_prefix`
  (or its raw text up to `"answer": "` if RUN was made without logprobs).
  `output.forced_answer` keeps the letters' log-probabilities, RUN's answer and RUN's
  own letter log-probabilities, and `prefix_tokens_match` (the forced prompt ends
  with exactly RUN's generated tokens). This is the teacher-forced readout of Yan et
  al. (App. A): p(RUN's answer | this input). Details (after a code review):
  - the forced requests go in a SECOND `llm.generate` call after each batch's
    generations: within one call vLLM may reorder requests (it skips a request whose
    JSON grammar is still compiling), so one call would not guarantee that every
    generation runs exactly as in a run without the option;
  - logprobs of the WHOLE vocabulary (`logprobs=-1`, `LLM(max_logprobs=-1)`: only a
    validation cap; generation keeps top-20), so no letter is ever missing there;
  - the parent reads RUN's output.jsonl once, refuses to start if RUN has no record
    for some question of the subset (unfinished reference), and freezes it as
    `forced_reference_output.jsonl` in the run folder; workers and `--resume` read
    the frozen copy (its sha256 is in [settings]). RUN's prompt / schema / input mode
    are recorded in [settings] (`reference_settings`), not enforced;
  - a failure while reading logprobs is stored as `{"found": false, "reason": ...}`
    and never costs the generation record.
- vLLM detail: logprobs are "raw" (before temperature), but with `--constrained json`
  the grammar mask is applied to the logits BEFORE they are computed
  (gpu_model_runner applies the bitmask before the sampler): there only the allowed
  letters have finite log-probability, so the letter mass is 1 by construction. The
  probabilities renormalised over the letters are the same with or without the mask.
- Renormalisation over the options, clipping at 1e-4 before the logit (Yan et al.),
  and every aggregate are computed at scoring time.

### GPU test (2026-12-01, `custom/slurm/lptest.sbatch`, jobs 100647 / 100648, coruscant)

check50, greedy, max_tokens 2048, deterministic settings; per format three runs one
after the other: `-nolp` (no logprobs), `-lp` (`--answer-logprobs`), `-forced`
(`--forced-answer-from <the -lp run>`, same input). Runs
`qwen3omni_av_greedy_check50_lptest-*` (free) and `qwen3omni_av_greedy-json_check50_lptest-*`.

| | free | --constrained json |
|---|---|---|
| raw_response identical nolp = lp = forced | 50/50 | 50/50 |
| generation logprobs identical, lp vs forced run | 50/50 | 50/50 |
| answer position found / letter outside top-20 | 50/50 / 0 | 50/50 / 0 |
| letter mass at the answer position | min 0.99933, mean 0.99981 | 1 (grammar mask) |
| forced readout: prefix tokens match / argmax = reference | 50/50 / 50/50 | 50/50 / 50/50 |
| \|p_forced - p_generation\| of the answer | exactly 0 in 50/50 | max 3.7e-8 (float rounding of the masked softmax) |

So: the logprobs change nothing in what is generated, nor does the extra forced
request; the forced readout reproduces the generation's probability exactly (free) or
to 1e-7 (JSON). p(answer) on these 50 questions: median 0.76, min 0.20, max 0.9999;
mean 0.73 (free). Time per run (incl. model load): ~10 min nolp / lp, ~12 min forced.

### Removed from the reports

Wilson 95% CI on Acc. and the authors' Mean / Thr@0.3/0.5/0.7 are no longer computed
(results.json, evaluation.txt). Acc. / C.G. / B.G. are unchanged.

### New measures in `evaluation/` (computed by score.py at the end of the run, or
### again with `python custom/score.py --run-dir ...`, also on older runs)

Per scoring mode and level (`summary`, `by_capability`; evaluation.txt "GROUNDING DETAIL"):
- `IoU_a`, `IoU_v`: mean IoU of the prediction with the GT per modality, NOT
  multiplied by correctness (paper Table 5, A/V). Failed answers count 0.
- `R@0.3_a`, `R@0.3_v`: % of questions with IoU >= 0.3 (Hit / Miss of Yan et al.,
  per modality).
- `C,G` / `C,notG` / `notC,G` / `notC,notG`: correct answer x both IoUs >= 0.5,
  % of all questions (paper Table 5).

Descriptive interval measures (`questions[i].intervals`, `intervals_summary`;
evaluation.txt "INTERVALS"; `custom/intervals.py`; video+audio runs only). The
predictions are read with the most tolerant parser (diag_no_brackets: where the
model points does not depend on the brackets). Every measure works on the union of
each modality's intervals, as the authors' B.G.:
- per question, for the GT and for the prediction: number of intervals, durations,
  IoU(audio, visual), overlap coefficient |A n V| / min(|A|,|V|), gap between the
  closest points / video length, distance of the centres / video length,
  log2(dur_a / dur_v); for the prediction also: identical lists (same time strings),
  loop (>= 10 intervals, or cut by max_tokens), fraction of the video claimed per
  modality, cross IoUs (pred_a vs GT_a and GT_v, pred_v vs GT_v and GT_a; the
  same-modality ones equal the authors' IoUs, checked in selftest_score.py), Hit per
  modality, anchoring (IoU of the union of both predictions with GT_a minus with GT_v).
- aggregates, over the "evaluable" questions (output, both predicted lists non-empty,
  no loop), with the GT measured on the SAME questions: % identical lists, % twins
  (IoU(pred_a, pred_v) >= 0.8), % GT "same" (IoU(GT_a, GT_v) >= 0.8), excess = twins -
  GT same (percentage points), % twins among questions with separate GT (IoU <= 0.2),
  a sensitivity grid (0.7/0.8/0.9 x 0.1/0.2/0.3), mean cross IoUs, anchoring of the
  twins with separate GT (mean index; how many touch only GT_a / only GT_v / both /
  none), histograms of the number of intervals (prediction incl. loops, and GT).
- Sensitivity rows: twins / GT same / excess with the loops included when their
  lists are readable (`including_readable_loops`; matters for --constrained json runs,
  where loops end in complete 100-item lists), and a location-only anchoring index
  (share of the predicted time inside GT_a minus inside GT_v; the IoU-based index
  also depends on how long each GT is).
- First numbers (free greedy run `qwen3omni_av_greedy_maxtok-2048`): twins 68.7% vs
  GT same 41.7% on the same 913 questions (excess +26.9); Level 3: 89.8% vs 10.2%
  (+79.5), BUT only 88 of 153 Level-3 questions are evaluable (64 loops) and loops are
  less twin-like (JSON full run, Level 3: loops 52.5% twins, evaluable 87.2%), so the
  Level-3 excess is inflated by the exclusion; twins among separate GT 72.6%;
  identical lists 67.8%. Sampling (`qwen3omni-instr_av_sample-s1234_full`): twins
  40.9% only, vs 69.2% for the greedy run of the same date.
- All runs in custom/output were re-scored on 2026-12-01 with these measures:
  Acc. / C.G. / B.G. identical for every previously scored run (checked on RUNS.md);
  4 test runs with 0 successful answers, previously "(not scored)", now score 0.

Answer probabilities (`questions[i].probs`, `probs_summary`; evaluation.txt "ANSWER
PROBABILITIES"; runs made with the options above): per question the letters'
probabilities renormalised over the options, p(answer), p(GT letter), margin
(first - second), letter mass; aggregates: mean / median p(answer), mean p(GT),
tau = mean |logit p(answer)| (Yan's normaliser), accuracy of the letter at the answer
position, accuracy and n at p(answer) >= 0.3 / 0.5 / 0.7 / 0.9. Forced readout: mean
p(reference answer), % argmax = reference answer, and against the reference's own p:
delta logit = logit p_reference - logit p_this_run (> 0: this input supports the
reference answer less; the per-question quantity inside Yan's c), mean |delta p|.

`RUNS.md` has two new columns: twins % and mean p(answer).

GT-only statistics (do not depend on runs): `custom/tools/gt_stats.py` ->
`custom/dataset_stats/gt_stats.{json,txt}` (overall, per level, per capability).
GT same (IoU >= 0.8) 39.0%, separate (<= 0.2) 28.5%; Level 1 54.4% / 11.0%, Level 3
7.8% / 61.4%; Temporal Understanding 3.2% / 90.3%.

### Field order (`--field-order`, 2026-12-01) — NOT part of the replication

- Values (ans = answer, v = visual_evidence, a = audio_evidence): `ans-v-a` (default,
  the paper's Fig. 10 order), `ans-a-v`, `v-a-ans`, `a-v-ans`. The JSON block of the
  repository prompt is rewritten in that order (exact replacement of the block; every
  other character unchanged; refuses if the block is not found verbatim); with
  `--constrained json` the schema's properties and `required` follow the same order.
  Default prompt sha256 unchanged (eb7a65b9...). Added to [settings] only when not the
  default. Purpose: who copies whom between the two evidence lists (A vs A'), and
  evidence-first (B, C) so that the answer is conditioned on the written intervals.
- Test on check50 (`qwen3omni_av_greedy-json_check50_order-*_lp`, max_tokens 2048):
  xgrammar respects the order in every output; the answer position is found wherever
  the field is. BUT with max_tokens 2048 looping lists (100 + 100 intervals) are cut:
  answer-first loses only intervals, evidence-first loses the ANSWER (a-v-ans: 4/50).
  In json_full (max_tokens 16384) the outputs with a 100-item list needed up to 4228
  tokens. Hence: **--constrained json runs use max_tokens 8192** (the grammar then
  always closes both lists and writes the answer); free runs keep 2048.
- E0 runs (`custom/slurm/e0.sbatch`, one GPU each): `qwen3omni_av_greedy_full_lp`
  (free, 2048), `qwen3omni_av_greedy-json_full_lp` (JSON, 8192; = order A),
  `qwen3omni_av_greedy-json_full_order-{ans-a-v,v-a-ans,a-v-ans}_lp` (JSON, 8192).
  A first ref-json run launched with 2048 was cancelled at 136/1027 (11 cut) and its
  folder deleted. Full runs take ~2.5-4.5 h each with the deterministic settings.

## Masking the predicted intervals, audio + video together (2026-12-02)

E2 of the reliance plan (first cell: joint masking). `--pred-mask evidence / random`,
`custom/pred_mask.py`, `custom/slurm/pmask.sbatch`. Not combinable with `--audio-mask` /
`--video-mask`.

- Reference: `qwen3omni_av_greedy_full_lp`. Its predicted intervals are read from its
  `evaluation/results.json`, parser `diag_no_brackets` (733 timestamps of that run have
  no brackets: strict/permissive would see empty lists), and frozen in the run folder as
  `pred_mask_reference.json` (sha256 in [settings]). Coverage: 912 questions with both
  lists, 7 with one, 108 with none (100 loops cut by max_tokens, 4 failed, 4 empty).
  Questions with no interval: no mask, `no_pred_intervals: true` (exclude them, like
  `control_infeasible`). The readout is `--forced-answer-from` the same run:
  p(reference answer | masked input).
- evidence: in ONE request, audio replaced on pred_a +/- 1 s, frames on pred_v +/- 1 s
  (widened to whole pairs, as the GT video masking). Each stream only on its own
  intervals: under a masked visual interval the audio plays, unless pred_a covers it.
- random (placebo): per stream the same segments (number, lengths), moved by ONE shift of
  whole frame pairs common to audio and video, so the audio-video layout of the
  prediction is kept (twins stay twins, a 30 s gap stays 30 s). Valid shift = everything
  inside the video and outside pred_a U pred_v U GT_a U GT_v (+/- pad); uniform among the
  valid ones, seed (qa_id, k) with `--pred-mask-seed k`. None valid: independent
  placement per stream (`placebo_fallback`); nothing fits: no mask (`control_infeasible`).
  On the reference: 919 questions masked; placebo fallback 2, infeasible 1.
- Fills: `silence-black` (zeros + black frames) or `noise-noise` (Gaussian noise with the
  track's RMS + Gaussian frames with the video's per-channel mean/std); the generators of
  audio_mask / video_mask, noise seeded by qa_id (same noise for evidence and placebo).
- Recorded per question in `input.pred_mask`: reference intervals, segments (audio s,
  frames + s), masked seconds / frames, placebo shift, fallback flags, sha256 of the
  masked waveform and frames.
- Self-test `custom/selftest_pred_mask.py` (CPU, ~3 min): all pass, incl. evidence and
  placebo on all 1027 questions of the reference (placebo lengths = evidence lengths).
- Planned runs (max_num_seqs 8): check50 test (ev + rand k=1, silence-black); then per
  fill `pmaskev` + `pmaskrand_k1` + `pmaskrand_k2` on full (silence-black first, then
  noise-noise): 6 full runs. K = 2 for now, to see how much the placebo draw matters
  before adding more. No unmasked run (p on the intact input is in the reference, and
  the forced readout reproduces it exactly: E0 GPU test).
