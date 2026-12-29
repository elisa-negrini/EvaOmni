#!/bin/bash
# Does the model need the order of the video? 10 s pieces (frames + audio) in random order. custom/video_shuffle.py
# Same settings as the reference qwen3omni_av_greedy_full_lp, but --max-num-seqs 8 (same answers, custom/NOTE.md).
#   WHICH=gtfixed   run A: the pieces with the GT stay in place, the others are shuffled
#   WHICH=all       run B: everything is shuffled
#                   (SUBSET, default full; PIECE, default 10; RESUME=1 continues the run folder of the same name)
#   WHICH=test      zero (must equal the reference), gtfixed and all on check10-l1
# Launch from the login node, in the repo, one job (one GPU) per run:
#     sbatch --export=ALL,WHICH=gtfixed custom/slurm/shuffle.sbatch
#SBATCH --job-name=shuffle
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=custom/slurm/logs/%j_shuffle.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
PIECE=${PIECE:-10}
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, WHICH=${WHICH:-} SUBSET=${SUBSET:-full} PIECE=$PIECE, $(date)"

run() {  # run MODE SUBSET
    local mode=$1 sub=$2 name="qwen3omni_av-shuf${1}-${PIECE}s_greedy_${2}_lp"
    local opts="--input-mode av --decoding greedy --max-tokens 2048 --answer-logprobs --max-num-seqs 8 --batch-size 8
                --subset $sub --shuffle $mode --shuffle-piece $PIECE"
    if [ "${RESUME:-0}" = 1 ]; then
        python custom/run_qwen_omni.py --resume "$name" $opts
    else
        python custom/run_qwen_omni.py --run-name "$name" $opts \
            --description "Video shuffled in $PIECE s pieces, frames + audio: $mode (custom/video_shuffle.py), $sub"
    fi
    local rc=$?
    echo "run $name done (exit $rc) $(date)"
    return $rc
}
case "${WHICH:-}" in
    test)        run zero check10-l1; run gtfixed check10-l1; run all check10-l1 ;;
    gtfixed|all) run "$WHICH" "${SUBSET:-full}" ;;
    *)           echo "unknown WHICH=${WHICH:-}"; exit 2 ;;
esac
