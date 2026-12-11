#!/bin/bash
# Run C: Qwen3-Omni base in OUR pipeline (vLLM, deterministic, all frames at 1 FPS) with
# PunctumOmni's EVA-Omni prompt (--prompt-style punctum, custom/punctum_prompt.py: one
# "Evidence: [MM:SS - MM:SS]" line, then "Answer: X"). score.py copies the single interval to the
# audio and the visual list, as their scorer does.
# Compared with: B = their code at 1 FPS (punctum_eval.sbatch WHICH=base FPS=1) -> engine;
#                our JSON / free-output runs -> prompt (one interval vs two lists).
# Greedy, free output, max_tokens 2048, --max-num-seqs 8 (same answers as 1, custom/NOTE.md).
# WHICH (default c) chooses the run; P1 and P2 separate the wording from the number of lists:
#   c   their prompt, one interval                         qwen3omni_av-punctumprompt_greedy_<SUBSET>
#   p1  their prompt, two lines (audio, visual evidence)   qwen3omni_av-punctumprompt2_greedy_<SUBSET>
#       (--prompt-style punctum2; vs c = one vs two lists, same wording)
#   p2  our JSON prompt, ONE "evidence" list then answer   qwen3omni_av_greedy-json_<SUBSET>_order-e-ans
#       (--field-order e-ans, --constrained json, max_tokens 8192 as the a-v-ans run; vs a-v-ans = one vs
#       two lists, our wording; vs c = our wording vs theirs, one list)
# Launch from the login node, in the repo (RESUME=1 continues the run folder):
#     sbatch --export=ALL,WHICH=p1 custom/slurm/pprompt.sbatch
#SBATCH --job-name=pprompt
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=custom/slurm/logs/%j_pprompt.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
SUBSET=${SUBSET:-full}
WHICH=${WHICH:-c}
case $WHICH in
    c)  NAME=qwen3omni_av-punctumprompt_greedy_$SUBSET
        COMMON="--input-mode av --decoding greedy --max-tokens 2048 --max-num-seqs 8 --batch-size 8 --prompt-style punctum"
        DESC="Run C: PunctumOmni's EVA-Omni prompt (one interval for both streams, then the answer) in our pipeline, all frames at 1 FPS, $SUBSET" ;;
    p1) NAME=qwen3omni_av-punctumprompt2_greedy_$SUBSET
        COMMON="--input-mode av --decoding greedy --max-tokens 2048 --max-num-seqs 8 --batch-size 8 --prompt-style punctum2"
        DESC="Run P1: PunctumOmni's prompt with two evidence lines (Audio evidence, Visual evidence, then Answer), our pipeline, 1 FPS, $SUBSET; vs run C = one vs two lists with the same wording" ;;
    p2) NAME=qwen3omni_av_greedy-json_${SUBSET}_order-e-ans
        COMMON="--input-mode av --decoding greedy --max-tokens 8192 --max-num-seqs 8 --batch-size 8 --constrained json --field-order e-ans"
        DESC="Run P2: our video_audio prompt with ONE evidence list (copied to both streams by score.py) before the answer, --constrained json, 1 FPS, $SUBSET; vs order a-v-ans = one vs two lists with our wording" ;;
    *)  echo "unknown WHICH=$WHICH"; exit 2 ;;
esac
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, WHICH=$WHICH SUBSET=$SUBSET, $(date)"
if [ "${RESUME:-0}" = 1 ]; then
    python custom/run_qwen_omni.py --resume "$NAME" $COMMON --subset "$SUBSET"
else
    python custom/run_qwen_omni.py --run-name "$NAME" $COMMON --subset "$SUBSET" \
        --description "$DESC"
fi
echo "done (exit $?) $(date)"
