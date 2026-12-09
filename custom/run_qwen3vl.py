#!/usr/bin/env python3
"""EvaOmni adapter for Qwen3-VL-8B-Instruct with vLLM (offline): a model that does not hear.

Qwen3-VL has no audio input at all. It is the "deaf" counterpart of Qwen3-Omni: its vision
encoder is the same kind (patch 16, merge 2, temporal patch 2), so the SAME frames give the
same number of visual tokens. Everything else is kept as in custom/run_qwen_omni.py, whose
helpers are imported (that file is not modified: queued Qwen3-Omni jobs read it at start).

Input modes (--input-mode):
  v           video frames only, repository prompt video_only (answer + visual_evidence).
              Same frames as qwen3omni_v_* runs. Scored as a video-only run.
  v-avprompt  video frames only, but the repository prompt video_audio ("based on the Video
              and Audio provided", answer + visual_evidence + audio_evidence): the model is
              asked for audio evidence it cannot hear. Scored as an av run (audio evidence
              scored normally): the audio grounding of a model with no audio.
  t           question and options only, repository prompt text_only.

Frames: read exactly as in the Qwen3-Omni runs (qwen_omni_utils.process_mm_info, 1 FPS
resized_video, at most 768 frames, sides multiples of 28), then passed to vLLM with their
metadata (source fps, kept frame indices, do_sample_frames=False: no resampling). The HF
Qwen3-VL video processor resizes them to multiples of 32 as the Qwen3-Omni processor does;
its default total-pixel budget (video_preprocessor_config size.longest_edge) would shrink
long videos, so it is raised (VIDEO_SIZE) to keep the Qwen3-Omni resolution.
Time encoding: Qwen3-VL's own, text timestamps "<t seconds>" before each frame pair,
computed from the real frame times (also correct when a long video is subsampled).

Deterministic as the Qwen3-Omni runs (custom/NOTE.md "Deterministic runs"): vLLM
batch-invariant mode + FLASH_ATTN, enforce_eager=True, global seeds.
Optional: --constrained json (schema with the prompt's fields), --answer-logprobs.

Run layout: as custom/run_qwen_omni.py (info.txt, output.jsonl, evaluation/ by score.py).

Example:
  CUDA_VISIBLE_DEVICES=2 python custom/run_qwen3vl.py --run-name qwen3vl8b_v_greedy_check50_lp \\
      --description "test" --subset check50 --input-mode v --max-tokens 2048 --answer-logprobs
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
# Weights (17 GB): only on the local disk of coruscant, ~/.cache/huggingface (checked
# 2026-12-07: 4/4 shards). Set before run_qwen_omni (which would pick its own copy) and
# before vllm/transformers are imported. An HF_HOME set from outside wins.
_LOCAL_HF = Path.home() / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(_LOCAL_HF))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import answer_probs  # noqa: E402
import run_qwen_omni as base  # noqa: E402  (helpers; also sets the vLLM / Triton cache folders)
import video_mask  # noqa: E402
from runinfo import append_record, latest_by_qa, load_outputs, read_run_meta  # noqa: E402,F401

_SNAPSHOT = (Path(os.environ["HF_HOME"]) / "hub" / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots"
             / MODEL_REVISION)

CUSTOM, REPO, OUTPUT_ROOT, ANNOTATION = base.CUSTOM, base.REPO, base.OUTPUT_ROOT, base.ANNOTATION
VIDEO_DIR = REPO / "data" / "resized_video"
FPS = base.FPS
# Total-pixel budget of the HF Qwen3-VL video processor (t x h x w): raised from the model's
# default so that no video is downscaled below the Qwen3-Omni frame size (largest video here:
# 768 frames x 288 x 480 after rounding to 32 = 106 M pixels).
VIDEO_SIZE = {"shortest_edge": 128 * 32 * 32, "longest_edge": 768 * 32 * 32 * 192}

MODES = {
    "v": {"prompt_key": "video_only", "video": True,
          "desc": "video frames only (the model has no audio input); prompt video_only"},
    "v-avprompt": {"prompt_key": "video_audio", "video": True,
                   "desc": ("video frames only (the model has no audio input), but the video+audio prompt: "
                            "asks for audio evidence too")},
    "t": {"prompt_key": "text_only", "video": False,
          "desc": "question and options only, no video; prompt text_only"},
}


def prompt_fields(mode: str) -> tuple[str, ...]:
    return base.PROMPT_FIELDS[MODES[mode]["prompt_key"]]


def build_settings(args, qa_ids) -> dict:
    """Everything that defines the experiment. Must be identical to resume."""
    m = MODES[args.input_mode]
    key = m["prompt_key"]
    template = base.load_prompt_template(key)
    s = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "engine": "vllm.LLM (offline, V1 engine)",
        "dtype": "bfloat16",
        "library_versions": {p: base.pkg_version(p) for p in
                             ("vllm", "torch", "transformers", "numpy", "qwen-omni-utils", "decord")},
        "annotation": str(ANNOTATION.relative_to(REPO)),
        "annotation_sha256": base.sha256_bytes(ANNOTATION.read_bytes()),
        "subset": args.subset,
        "subset_n": len(qa_ids),
        "subset_qa_ids_sha256": base.sha256_bytes(json.dumps(qa_ids).encode()),
        "video_dir": str(VIDEO_DIR.resolve()),
        "input_mode": args.input_mode,
        "input_description": m["desc"],
        "audio": "none: Qwen3-VL has no audio input",
        "fps": FPS if m["video"] else "n/a (no video input)",
        "video_frame_processing": (
            ("frames exactly as in the Qwen3-Omni runs: qwen_omni_utils.process_mm_info(use_audio_in_video=False) "
             "defaults (image_patch_size=14, max 768 frames, bicubic resize to multiples of 28); passed to vLLM as "
             "(frames, metadata: source fps, kept frame indices, do_sample_frames=False); then the HF Qwen3-VL "
             f"video processor (patch 16, merge 2, temporal patch 2, resize to multiples of 32) with size={VIDEO_SIZE}"
             " (default budget raised: no further downscaling)") if m["video"] else "n/a (no video input)"),
        "time_encoding": ("Qwen3-VL text timestamps '<t seconds>' before each frame pair, from the real frame "
                          "times (frame index / source fps, mean of the pair)") if m["video"] else "n/a",
        "system_prompt": None,
        "message_order": "video first, then question text" if m["video"] else "question text only",
        "prompt_key": key,
        "prompt_sha256": base.sha256_bytes(template.encode()),
        "prompt_fill": f"PROMPTS['{key}'].format(question=rec['question'], options=rec['options'])",
        "fields_asked": list(prompt_fields(args.input_mode)),
        "decoding": args.decoding,
        "sampling_params": base.sampling_settings(args),
        "seed": args.seed,
        "seed_scheme": "LLM(seed=seed), plus per-request SamplingParams(seed=sha256(f'{seed}-{qa_id}')) when sampling",
        "max_model_len": args.max_model_len,
        "limit_mm_per_prompt": {"image": 0, "video": 1},
        "mm_processor_cache_gb": 0,
        "enable_prefix_caching": True,
        "max_num_seqs": args.max_num_seqs,
        "long_video_policy": ("no truncation: prompts longer than max_model_len are recorded as status=error "
                              "(error_type=prompt_too_long) and score zero"),
        "determinism": {
            "batch_invariant": "VLLM_BATCH_INVARIANT=1 set in the worker before importing vLLM, "
                               "attention_backend=FLASH_ATTN",
            "enforce_eager": "LLM(enforce_eager=True): no CUDA graphs, no torch.compile",
            "global_seeds": ("in the worker, before importing vLLM: random/numpy/torch(.cuda) seeded with --seed, "
                             "cudnn.deterministic=True, cudnn.benchmark=False, CUBLAS_WORKSPACE_CONFIG=:16:8, "
                             "PYTHONHASHSEED=--seed"),
        },
    }
    if args.input_mode == "v-avprompt":
        s["scoring"] = ("as a video+audio run: audio_evidence scored normally (the model cannot hear: "
                        "its audio grounding is a no-audio baseline)")
    if args.constrained == "json":
        schema = base.evidence_schema(["<option letters of the question>"], prompt_fields(args.input_mode))
        s["structured_output"] = {
            "mode": "json",
            "how": "SamplingParams(structured_outputs=StructuredOutputsParams(json=schema)); prompt unchanged",
            "xgrammar_version": base.pkg_version("xgrammar"),
            "schema": schema,
            "schema_sha256": base.sha256_bytes(json.dumps(schema, sort_keys=True).encode()),
            "max_evidence_items": base.MAX_EVIDENCE_ITEMS,
        }
    if args.answer_logprobs:
        s["answer_logprobs"] = {
            "how": (f"SamplingParams(logprobs={answer_probs.TOP_K}), raw logprobs; does not change the output"),
            "position": "first generated token whose preceding text ends with '\"answer\": \"'",
            "stored": "output.answer_logprobs (as in custom/run_qwen_omni.py)",
        }
    return s


# ------------------------------------------------------------------ parent
def parent(args) -> None:
    if not (_SNAPSHOT / "model.safetensors.index.json").is_file():
        raise SystemExit(f"{MODEL_ID} not found at {_SNAPSHOT} (the weights are only on coruscant's local disk)")
    records = json.loads(ANNOTATION.read_text(encoding="utf-8"))
    by_id = {r["qa_id"]: r for r in records}
    qa_ids = base.load_subset(args.subset, records)
    settings = build_settings(args, qa_ids)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    if args.resume:
        run_dir = OUTPUT_ROOT / args.resume
        meta = read_run_meta(run_dir)
        if meta is None:
            raise SystemExit(f"--resume: no run settings found in {run_dir}/info.txt")
        if meta["settings"] != settings:
            old = meta["settings"]
            diff = {k: (old.get(k), settings.get(k)) for k in set(old) | set(settings) if old.get(k) != settings.get(k)}
            raise SystemExit("--resume refused: settings differ:\n" + json.dumps(diff, indent=1, default=str))
        run = meta["run"]
        base.append_info(run_dir, f"\nResumed      : {base.now()}  GPUs {base.gpu_names(gpus)}  "
                                  f"command: {shlex.join(sys.argv)}")
    else:
        if not args.run_name or not args.description:
            raise SystemExit("--run-name and --description are required for a new run")
        run_dir = base.unique_run_dir(args.run_name)
        run_dir.mkdir(parents=True)
        git = base.git_info()
        run = {"run_name": run_dir.name, "description": args.description, "started": base.now(),
               "command": shlex.join([sys.executable] + sys.argv), "host": socket.gethostname(),
               "python": sys.version.split()[0], "gpus": base.gpu_names(gpus), "num_workers": len(gpus),
               "gpu_memory_utilization": args.gpu_memory_utilization, "batch_size": args.batch_size,
               "git_commit": git["commit"], "originals_unmodified": git["originals_unmodified"],
               "git_status_outside_custom": git["status_outside_custom"]}
        base.write_info_header(run_dir, run, settings)
    print(f"Run dir: {run_dir}", flush=True)

    done = load_outputs(run_dir)
    pending = [by_id[q] for q in qa_ids if done.get(str(q), {}).get("status") != "ok"
               and done.get(str(q), {}).get("error_type") != "prompt_too_long"]
    print(f"Questions: {len(qa_ids)}  already done: {len(qa_ids) - len(pending)}  pending: {len(pending)}", flush=True)
    t0 = time.time()
    rcs: list[int] = []
    if pending:
        n = min(len(gpus), len(pending))
        shards = base.shard_by_video(pending, n, VIDEO_DIR)
        procs = []
        for k in range(n):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus[k]))
            cmd = [sys.executable, __file__, "--_worker", str(k), "--_run-dir", str(run_dir),
                   "--_shard", ",".join(map(str, shards[k]))] + _forward_args(args)
            procs.append(subprocess.Popen(cmd, env=env))
            print(f"  worker {k} on GPU {gpus[k]}: {len(shards[k])} questions", flush=True)
        base._monitor(run_dir, procs, len(qa_ids))
        rcs = [p.wait() for p in procs]
        if any(rcs):
            print(f"WARNING: worker exit codes {rcs}; see the worker output above", flush=True)

    final = load_outputs(run_dir)
    ok = sum(1 for q in qa_ids if final.get(str(q), {}).get("status") == "ok")
    errs: dict[str, int] = {}
    for q in qa_ids:
        rec = final.get(str(q))
        et = "missing" if rec is None else (None if rec.get("status") == "ok" else rec.get("error_type", "error"))
        if et:
            errs[et] = errs.get(et, 0) + 1
    ended = base.now()
    started = dt.datetime.fromisoformat(run["started"])
    base.append_info(run_dir, "\n".join([
        f"Finished     : {ended}  (this session {round((time.time() - t0) / 60, 1)} min; "
        f"since first start {round((dt.datetime.fromisoformat(ended) - started).total_seconds() / 60, 1)} min)",
        f"Questions    : {len(qa_ids)}  succeeded {ok}  failed {len(qa_ids) - ok} {errs or ''}"]))
    if not args.no_score:
        subprocess.run([sys.executable, str(CUSTOM / "score.py"), "--run-dir", str(run_dir)], check=False)
    real_failures = {k: v for k, v in errs.items() if k != "prompt_too_long"}
    if any(rcs) or real_failures:
        print(f"RUN FAILED: worker exit codes {rcs}, failures {real_failures}. "
              f"Resume with --resume {run_dir.name} and the same options.", flush=True)
        sys.exit(1)
    print(f"RUN OK: {ok}/{len(qa_ids)} answered" + (f", {errs}" if errs else ""), flush=True)


def _forward_args(args) -> list[str]:
    out = ["--subset", args.subset, "--input-mode", args.input_mode, "--decoding", args.decoding,
           "--seed", str(args.seed), "--max-tokens", str(args.max_tokens), "--max-model-len", str(args.max_model_len),
           "--gpu-memory-utilization", str(args.gpu_memory_utilization), "--max-num-seqs", str(args.max_num_seqs),
           "--batch-size", str(args.batch_size), "--constrained", args.constrained]
    if args.answer_logprobs:
        out.append("--answer-logprobs")
    return out


# ------------------------------------------------------------------ worker
def worker(args) -> None:
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import random

    import numpy as np
    import torch
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import decord
    from qwen_omni_utils import process_mm_info
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    k = args._worker
    run_dir = Path(args._run_dir)
    out_path = run_dir / base.OUTPUT_FILE
    records = {r["qa_id"]: r for r in json.loads(ANNOTATION.read_text(encoding="utf-8"))}
    shard = sorted((records[int(q)] for q in args._shard.split(",") if q), key=lambda r: (r["video_id"], r["qa_id"]))
    mode = MODES[args.input_mode]
    want_video = mode["video"]
    template = base.load_prompt_template(mode["prompt_key"])
    fields = prompt_fields(args.input_mode)
    print(f"[w{k}] {len(shard)} questions, mode {args.input_mode}", flush=True)

    llm = LLM(model=MODEL_ID, revision=MODEL_REVISION, dtype="bfloat16",
              gpu_memory_utilization=args.gpu_memory_utilization, tensor_parallel_size=1,
              limit_mm_per_prompt={"image": 0, "video": 1}, mm_processor_kwargs={"size": VIDEO_SIZE},
              max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len, seed=args.seed,
              mm_processor_cache_gb=0, enable_prefix_caching=True,
              enforce_eager=True, attention_backend="FLASH_ATTN")
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tok = processor.tokenizer
    video_pad = tok.convert_tokens_to_ids("<|video_pad|>")
    base_sp = base.sampling_settings(args)
    if args.answer_logprobs:
        base_sp = {**base_sp, "logprobs": answer_probs.TOP_K}
    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=False)  # noqa: E731
    decode_one = lambda t: tok.decode([t], skip_special_tokens=False)  # noqa: E731
    _letter_ids: dict[tuple, dict[str, int]] = {}

    def letter_ids(rec) -> dict[str, int]:
        letters = tuple(base.option_letters(rec["options"]))
        if letters not in _letter_ids:
            _letter_ids[letters] = answer_probs.letter_token_ids(tok, list(letters))
        return _letter_ids[letters]

    def preprocess(video_id: str):
        """Frames exactly as in the Qwen3-Omni v runs, plus their metadata. Cached per video."""
        path = VIDEO_DIR / f"{video_id}.mp4"
        t = time.time()
        meta = {"video_seconds": round(base.video_seconds(path), 2)}
        if not want_video:
            meta["preprocess_s"] = round(time.time() - t, 2)
            return None, meta
        messages = [{"role": "user", "content": [{"type": "video", "video": str(path), "fps": FPS}]}]
        _, _, videos, vkw = process_mm_info(messages, use_audio_in_video=False, return_video_kwargs=True)
        v = videos[0]
        vr = decord.VideoReader(str(path))
        total, vfps = len(vr), float(vr.get_avg_fps())
        idx = video_mask.frame_indices(total, vfps, FPS)
        if len(idx) != v.shape[0]:
            raise RuntimeError(f"{len(idx)} frame indices for {v.shape[0]} frames")
        vmeta = {"fps": vfps, "frames_indices": idx, "total_num_frames": total, "duration": total / vfps,
                 "video_backend": "decord", "do_sample_frames": False}
        meta.update({"frames": int(v.shape[0]), "frame_hw_after_qwen_omni_utils": [int(v.shape[2]), int(v.shape[3])],
                     "sample_fps": vkw.get("fps", [None])[0], "preprocess_s": round(time.time() - t, 2)})
        return (v, vmeta), meta

    def build_request(rec, video):
        prompt = template.format(question=rec["question"], options=rec["options"])
        content = ([{"type": "video", "video": str(VIDEO_DIR / f"{rec['video_id']}.mp4")}] if want_video else []) \
            + [{"type": "text", "text": prompt}]
        text = processor.apply_chat_template([{"role": "user", "content": content}],
                                             tokenize=False, add_generation_prompt=True)
        inputs = {"prompt": text}
        if want_video:
            inputs["multi_modal_data"] = {"video": [video]}
            inputs["mm_processor_kwargs"] = {"do_sample_frames": False}
        sp = dict(base_sp)
        if args.decoding == "sample":
            sp["seed"] = base.request_seed(args.seed, rec["qa_id"])
        if args.constrained == "json":
            from vllm.sampling_params import StructuredOutputsParams
            schema = base.evidence_schema(base.option_letters(rec["options"]), fields)
            return inputs, SamplingParams(**sp, structured_outputs=StructuredOutputsParams(json=schema))
        return inputs, SamplingParams(**sp)

    def record(rec, meta, out=None, error=None):
        r = {"qa_id": rec["qa_id"], "video_id": rec["video_id"], "level": rec["level"],
             "capability": rec["capability"], "time": base.now()}
        inp = dict(meta or {})
        if error is not None:
            etype = "prompt_too_long" if "longer than the maximum model length" in error else "error"
            r.update(status="error", error_type=etype, error=error[-2000:], input=inp)
            append_record(out_path, r)
            return
        ids = list(out.prompt_token_ids or [])
        o = out.outputs[0]
        n_out = len(o.token_ids)
        if o.finish_reason != "length":
            stop_cause = "natural_stop"
        elif len(ids) + n_out >= args.max_model_len:
            stop_cause = "max_model_len_reached"
        else:
            stop_cause = "max_tokens_reached"
        n_video = ids.count(video_pad)
        frames = inp.get("frames")
        inp.update(prompt_tokens=len(ids), video_tokens=n_video, text_and_special_tokens=len(ids) - n_video,
                   video_tokens_per_temporal_grid=n_video / (frames / 2) if frames else None,
                   context_fraction=round(len(ids) / args.max_model_len, 3))
        r["status"] = "ok"
        if (n_video > 0) != want_video:
            r.update(status="error", error_type="mm_tokens_missing",
                     error=f"prompt has {n_video} video tokens (expected video {want_video})")
        r["input"] = inp
        r["output"] = {"stop_cause": stop_cause, "n_output_tokens": n_out, "raw_response": o.text}
        if args.answer_logprobs:
            try:
                lps = [{int(t): float(lp.logprob) for t, lp in p.items()} for p in o.logprobs] if o.logprobs else None
                r["output"]["answer_logprobs"] = answer_probs.generation_block(
                    list(o.token_ids), lps, decode, decode_one, letter_ids(rec))
            except Exception:  # noqa: BLE001
                r["output"]["answer_logprobs"] = {"found": False,
                                                  "reason": "readout failed: " + traceback.format_exc()[-800:]}
        append_record(out_path, r)

    def abort_if_engine_dead(tb: str) -> None:
        if "EngineDeadError" in tb or "OutOfMemoryError" in tb or "Engine core" in tb:
            print(f"[w{k}] ENGINE DEAD, aborting worker without recording:\n{tb[-3000:]}", flush=True)
            os._exit(3)

    def flush(batch):
        if not batch:
            return
        t = time.time()
        try:
            outs = llm.generate([b[1] for b in batch], [b[2] for b in batch], use_tqdm=False)
            for (rec, _, _, meta), out in zip(batch, outs):
                record(rec, meta, out=out)
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            abort_if_engine_dead(tb)
            print(f"[w{k}] batch failed, retrying one by one:\n{tb[-1500:]}", flush=True)
            for rec, inputs, sparams, meta in batch:
                try:
                    out = llm.generate([inputs], [sparams], use_tqdm=False)[0]
                except Exception:  # noqa: BLE001
                    tb = traceback.format_exc()
                    abort_if_engine_dead(tb)
                    record(rec, meta, error=tb)
                    continue
                record(rec, meta, out=out)
        print(f"[w{k}] {base.now()} wrote {len(batch)} ({round(time.time() - t, 1)} s)", flush=True)

    videos_order = []
    by_video: dict[str, list[dict]] = {}
    for r in shard:
        if r["video_id"] not in by_video:
            videos_order.append(r["video_id"])
        by_video.setdefault(r["video_id"], []).append(r)
    pool = ThreadPoolExecutor(max_workers=3)
    futures = {vid: pool.submit(preprocess, vid) for vid in videos_order[:4]}
    next_i = 4
    batch: list[tuple] = []
    for vid in videos_order:
        try:
            video, meta = futures.pop(vid).result()
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()
            for rec in by_video[vid]:
                record(rec, None, error="preprocess failed: " + err)
            continue
        finally:
            if next_i < len(videos_order):
                futures[videos_order[next_i]] = pool.submit(preprocess, videos_order[next_i])
                next_i += 1
        for rec in by_video[vid]:
            inputs, sparams = build_request(rec, video)
            batch.append((rec, inputs, sparams, meta))
            if len(batch) >= args.batch_size:
                flush(batch)
                batch = []
    flush(batch)
    pool.shutdown()
    print(f"[w{k}] done", flush=True)


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name")
    ap.add_argument("--resume", help="exact name of an existing folder in custom/output/")
    ap.add_argument("--description")
    ap.add_argument("--subset", default="full")
    ap.add_argument("--input-mode", default="v", choices=list(MODES),
                    help="; ".join(f"{k} = {v['desc']}" for k, v in MODES.items()))
    ap.add_argument("--decoding", default="greedy", choices=["greedy", "sample"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--constrained", default="none", choices=["none", "json"])
    ap.add_argument("--answer-logprobs", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--gpus", default=None, help="physical GPU indices; default CUDA_VISIBLE_DEVICES")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--_worker", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--_run-dir", help=argparse.SUPPRESS)
    ap.add_argument("--_shard", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.resume and args.run_name:
        ap.error("use either --run-name or --resume")
    if args._worker is None:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if args.gpus is None:
            if not cvd:
                ap.error("say which GPU: CUDA_VISIBLE_DEVICES=N python ... (or --gpus N)")
            args.gpus = cvd
        elif cvd and cvd != args.gpus:
            ap.error(f"CUDA_VISIBLE_DEVICES={cvd} and --gpus {args.gpus} disagree")
        if not re.fullmatch(r"\d+(,\d+)*", args.gpus):
            ap.error(f"GPUs must be physical indices like 2 or 0,1 (got {args.gpus!r})")
        parent(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
