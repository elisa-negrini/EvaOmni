#!/bin/bash
# Is grounding bad when the GT is late because of where it is (model) or of the question (dataset)?
# The video is cut once and the piece pasted at the other end: GT in the first / last minute. custom/gt_shift.py
# Same settings as the reference qwen3omni_av_greedy_full_lp, but --max-num-seqs 8 (same answers, custom/NOTE.md).
#   WHICH=first | last    full run (SUBSET, default full; RESUME=1 continues the run folder of the same name)
#   WHICH=test            zero shift on check50 (must equal the reference), first and last on check10-l1
# Launch from the login node, in the repo, one job (one GPU) per run:
#     sbatch --export=ALL,WHICH=test custom/slurm/gtpos.sbatch
#     sbatch --export=ALL,WHICH=first custom/slurm/gtpos.sbatch
#     sbatch --export=ALL,WHICH=last custom/slurm/gtpos.sbatch
#SBATCH --job-name=gtpos
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=custom/slurm/logs/%j_gtpos.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, WHICH=${WHICH:-} SUBSET=${SUBSET:-full}, $(date)"

run() {  # run POSITION SUBSET
    local pos=$1 sub=$2 name="qwen3omni_av-gt${1}_greedy_${2}_lp"
    local opts="--input-mode av --decoding greedy --max-tokens 2048 --answer-logprobs --max-num-seqs 8 --batch-size 8
                --subset $sub --gt-position $pos"
    if [ "${RESUME:-0}" = 1 ]; then
        python custom/run_qwen_omni.py --resume "$name" $opts
    else
        python custom/run_qwen_omni.py --run-name "$name" $opts \
            --description "GT evidence moved: $pos (video cut once and the piece pasted at the other end, custom/gt_shift.py), $sub"
    fi
    local rc=$?
    echo "run $name done (exit $rc) $(date)"
    return $rc
}
case "${WHICH:-}" in
    test)       run zero check50; run first check10-l1; run last check10-l1 ;;
    first|last) run "$WHICH" "${SUBSET:-full}" ;;
    *)          echo "unknown WHICH=${WHICH:-}"; exit 2 ;;
esac
