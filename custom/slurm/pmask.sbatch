#!/bin/bash
# Masking of the model's own predicted intervals, audio and video together (custom/pred_mask.py;
# custom/NOTE.md "Masking the predicted intervals"). Reference = qwen3omni_av_greedy_full_lp: its
# predicted intervals are masked, and p(its answer | masked input) is read with --forced-answer-from.
# Greedy, free output, max_tokens 2048, --max-num-seqs 8 (custom/vllm_patch; same answers as 1).
# Choose with WHICH (+ FILL = silence-black | noise-noise, K = placebo draw, SUBSET, default full):
#   WHICH=check50        test: evidence + random k=1, silence-black, check50, one after the other
#   WHICH=ev             qwen3omni_av-pmaskev-<FILL>_greedy_<SUBSET>
#   WHICH=rand  K=1|2    qwen3omni_av-pmaskrand-<FILL>_greedy_<SUBSET>_k<K>
# Launch from the login node, in the repo:
#     sbatch --export=ALL,WHICH=check50 custom/slurm/pmask.sbatch
#     sbatch --export=ALL,WHICH=ev,FILL=silence-black custom/slurm/pmask.sbatch
#     sbatch --export=ALL,WHICH=rand,FILL=silence-black,K=1 custom/slurm/pmask.sbatch
#     RESUME=1: continue the existing run folder of the same name
#     MNS=4 BS=4: requests per engine step / per llm.generate call (default 8 / MNS);
#     TAG=x: appended to the run name (_x)
# Compare:  python custom/tools/compare_runs.py <ev run> <rand run>
#SBATCH --job-name=pmask
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=custom/slurm/logs/%j_pmask.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
REF=qwen3omni_av_greedy_full_lp
FILL=${FILL:-silence-black}
SUBSET=${SUBSET:-full}
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, WHICH=${WHICH:-} FILL=$FILL K=${K:-} SUBSET=$SUBSET MNS=${MNS:-8} BS=${BS:-} TAG=${TAG:-}, $(date)"

MNS=${MNS:-8}
BS=${BS:-$MNS}
COMMON="--input-mode av --decoding greedy --max-tokens 2048 --max-num-seqs $MNS --batch-size $BS
        --forced-answer-from $REF --pred-mask-pad 1.0"
run() {  # run NAME DESCRIPTION OPTIONS...   (fill: $FILL at call time)
    local name=$1 desc=$2; shift 2
    set -- --pred-mask-fill "$FILL" "$@"
    if [ "${RESUME:-0}" = 1 ]; then
        python custom/run_qwen_omni.py --resume "$name" $COMMON "$@"
    else
        python custom/run_qwen_omni.py --run-name "$name" $COMMON "$@" --description "$desc"
    fi
    echo "run $name done (exit $?) $(date)"
}
ev() {  # ev SUBSET
    run "qwen3omni_av-pmaskev-${FILL}_greedy_$1${TAG:+_$TAG}" \
        "Predicted-interval masking: audio on $REF's predicted audio intervals, frames on its predicted visual intervals (+/- 1 s, pairs), fill $FILL, $1; forced readout of $REF's answer" \
        --subset "$1" --pred-mask evidence
}
rand() {  # rand SUBSET K
    run "qwen3omni_av-pmaskrand-${FILL}_greedy_$1_k$2${TAG:+_$TAG}" \
        "Placebo for predicted-interval masking (draw k=$2): $REF's predicted audio/visual segments moved by one common random shift, outside predictions and GT, fill $FILL, $1; forced readout of $REF's answer" \
        --subset "$1" --pred-mask random --pred-mask-seed "$2"
}
case "${WHICH:-}" in
    check50) FILL=silence-black; ev check50; rand check50 1 ;;
    ev)      ev "$SUBSET" ;;
    rand)    rand "$SUBSET" "${K:?set K}" ;;
    *) echo "unknown WHICH=${WHICH:-}"; exit 2 ;;
esac
echo "done $(date)"
