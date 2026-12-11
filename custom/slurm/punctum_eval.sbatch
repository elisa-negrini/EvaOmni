#!/bin/bash
# PunctumOmni step 2: reproduce the paper's EVA-Omni result with PunctumOmni's own code
# (/nfs/data_lambda/enegrini/PunctumOmni, commit 8b74e28; env punctumomni, custom/env/create_punctum_env.sh).
# Model, chosen with WHICH:
#   punctum3 (default)  Punctum3-Omni-SFT (HF abdurad/PunctumOmni @ 3a6fb85, custom/env/download_punctum.sh)
#   base                Qwen3-Omni-30B-A3B-Instruct @ 26291f79 (the revision of our runs): same code,
#                       prompt and frames, so the difference from punctum3 is the SFT alone
# Their settings: their EVA-Omni prompt (one "Evidence: [MM:SS - MM:SS]" line + "Answer: X"),
# <= 64 frames, transformers generate, greedy; the one interval is scored on both audio and video.
# LIMIT=8 for a quick check (first 8 questions), no LIMIT = all 1027. RESUME=1 continues a run.
# OPTIONS=four|reversed: the option variants of custom/option_variants.py (custom/subsets/options_<v>.json)
# instead of the original options; the run name gets _<v>.
# FPS=1: frames sampled as in our pipeline (qwen_omni_utils fps=1, default cap; local patch of their
# evaluation/models/qwen.py, env PUNCTUM_VIDEO_FPS) instead of <= 64 frames; the run name gets _fps1.
# Their settings.json still says max_frames 64: the name and this log say which.
# MASK=own|own-placebo|gt|gt-placebo: masked videos of custom/punctum_masks.py (generated beforehand in
# /nfs/data_lambda/enegrini/tmp/punctum_masked/<set>/; own* use the set of this WHICH); the run name gets
# _mask-<MASK>. The job stops if the set is not complete (masks.jsonl is written last).
# Output (inside the PunctumOmni clone): results/evaomni/<punctum3_sft|qwen3omni_base>[_limit<N>]/ with metrics.json.
# Launch from the login node, in the EvaOmni repo:
#     sbatch --export=ALL,LIMIT=8 custom/slurm/punctum_eval.sbatch
#     sbatch custom/slurm/punctum_eval.sbatch
#     sbatch --export=ALL,WHICH=base custom/slurm/punctum_eval.sbatch
#SBATCH --job-name=punctum
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=custom/slurm/logs/%j_punctum.out

set -euo pipefail
DATA=/nfs/data_lambda/enegrini
export HF_HOME=$DATA/.cache/huggingface PIP_CACHE_DIR=$DATA/.cache/pip TMPDIR=$DATA/tmp
source $DATA/miniconda3/etc/profile.d/conda.sh
conda activate punctumomni
HUB=$DATA/.cache/huggingface/hub
case ${WHICH:-punctum3} in
    punctum3) MODEL=$HUB/models--abdurad--PunctumOmni/snapshots/3a6fb85fc5357c81a590348802e5a6dd0862bcfa/Punctum3-Omni-SFT
              NAME=punctum3_sft ;;
    base)     MODEL=$HUB/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/snapshots/26291f793822fb6be9555850f06dfe95f2d7e695
              NAME=qwen3omni_base ;;
    *) echo "unknown WHICH=$WHICH"; exit 1 ;;
esac
ANN=()
if [ -n "${OPTIONS:-}" ]; then
    ANN=(--annotations /nfs/data_lambda/enegrini/EvaOmni/custom/subsets/options_$OPTIONS.json)
    NAME=${NAME}_$OPTIONS
fi
VIDEO_DIR=data/evaomni/videos
if [ -n "${MASK:-}" ]; then
    case $MASK in own|own-placebo) SET=$MASK-${WHICH:-punctum3} ;; gt|gt-placebo) SET=$MASK ;;
        *) echo "unknown MASK=$MASK"; exit 1 ;; esac
    MDIR=$DATA/tmp/punctum_masked/$SET
    [ -f $MDIR/masks.jsonl ] || { echo "mask set $SET not complete: no $MDIR/masks.jsonl"; exit 1; }
    ANN=(--annotations $MDIR/annotations.json)
    VIDEO_DIR=$MDIR/videos
    NAME=${NAME}_mask-$MASK
fi
if [ -n "${FPS:-}" ]; then
    export PUNCTUM_VIDEO_FPS=$FPS
    NAME=${NAME}_fps${FPS}
fi
OUT=results/evaomni/$NAME${LIMIT:+_limit$LIMIT}
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, WHICH=${WHICH:-punctum3} OPTIONS=${OPTIONS:-original} MASK=${MASK:-none} FPS=${FPS:-max64frames} LIMIT=${LIMIT:-all}, $(date)"
echo "model $MODEL"
cd $DATA/PunctumOmni
echo "PunctumOmni commit $(git rev-parse HEAD)"
python -m evaluation.run --benchmark evaomni --model "$MODEL" --family qwen3 \
    --video-dir "$VIDEO_DIR" --output-dir "$OUT" --gpus 1 "${ANN[@]}" \
    ${LIMIT:+--limit $LIMIT} ${RESUME:+--resume}
echo "== metrics ($OUT/metrics.json)"
cat "$OUT/metrics.json"
echo "done $(date)"
