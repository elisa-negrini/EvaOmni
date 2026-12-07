#!/bin/bash
# E0 runs (custom/NOTE.md, "E0"): greedy, --answer-logprobs, one GPU per job. max_tokens: 2048 for free
# output (stops loops early), 8192 with --constrained json: two looping lists of 100 intervals need up to
# ~4.3k tokens (json_full: max 4228), and with the answer last a cut output would lose the answer.
# Choose the runs with WHICH:
#   WHICH=ref-free      qwen3omni_av_greedy_full_lp                 all 1027, free output
#   WHICH=ref-json      qwen3omni_av_greedy-json_full_lp            all 1027, --constrained json
#                       (also field order A = the paper's order)
#   WHICH=order-check50 the three non-paper field orders on check50, one after the other:
#                       qwen3omni_av_greedy-json_check50_order-{ans-a-v,v-a-ans,a-v-ans}_lp
#   WHICH=order-ORDER   (ORDER = ans-a-v / v-a-ans / a-v-ans) qwen3omni_av_greedy-json_full_order-ORDER_lp
#   WHICH=free-order-ORDER  same three orders with FREE output (no grammar), max_tokens 2048 as
#                       ref-free, 8 requests per step: qwen3omni_av_greedy_full_order-ORDER_lp
#                       (evidence-first orders lose the answer when a loop is cut at 2048)
# Launch from the login node, in the repo:
#     sbatch --export=ALL,WHICH=ref-free custom/slurm/e0.sbatch
#     sbatch --export=ALL,WHICH=ref-json,RESUME=1 custom/slurm/e0.sbatch   (continue a stopped run)
# Follow it:  squeue -u $USER      log: custom/slurm/logs/<jobid>_e0.out
#SBATCH --job-name=e0
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=custom/slurm/logs/%j_e0.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, WHICH=${WHICH:-}, $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

COMMON="--input-mode av --decoding greedy --answer-logprobs"
JSON="--constrained json --max-tokens 8192"
run() {  # run NAME DESCRIPTION OPTIONS...   (RESUME=1: continue the existing run folder NAME)
    local name=$1 desc=$2; shift 2
    if [ "${RESUME:-0}" = 1 ]; then
        python custom/run_qwen_omni.py --resume "$name" $COMMON "$@"
    else
        python custom/run_qwen_omni.py --run-name "$name" $COMMON "$@" --description "$desc"
    fi
    echo "run $name done (exit $?) $(date)"
}
case "${WHICH:-}" in
    ref-free)
        run qwen3omni_av_greedy_full_lp \
            "E0 reference: greedy, all 1027, free output, max_tokens 2048, --answer-logprobs (answer-letter probabilities)" \
            --subset full --max-tokens 2048 ;;
    ref-json)
        run qwen3omni_av_greedy-json_full_lp \
            "E0 reference: greedy, all 1027, --constrained json, max_tokens 8192, --answer-logprobs; also field order A (paper)" \
            --subset full $JSON ;;
    order-check50)
        for o in ans-a-v v-a-ans a-v-ans; do
            run "qwen3omni_av_greedy-json_check50_order-${o}_lp" \
                "E0 field-order test: order $o, check50, greedy, --constrained json, max_tokens 8192, --answer-logprobs" \
                --subset check50 $JSON --field-order "$o"
        done ;;
    order-ans-a-v|order-v-a-ans|order-a-v-ans)
        o=${WHICH#order-}
        run "qwen3omni_av_greedy-json_full_order-${o}_lp" \
            "E0 field order $o: greedy, all 1027, --constrained json, max_tokens 8192, --answer-logprobs" \
            --subset full $JSON --field-order "$o" ;;
    free-order-ans-a-v|free-order-v-a-ans|free-order-a-v-ans)
        o=${WHICH#free-order-}
        run "qwen3omni_av_greedy_full_order-${o}_lp" \
            "E0 field order $o, FREE output: greedy, all 1027, max_tokens 2048 (as qwen3omni_av_greedy_full_lp), --answer-logprobs, max_num_seqs 8" \
            --subset full --max-tokens 2048 --field-order "$o" --max-num-seqs 8 --batch-size 8 ;;
    *) echo "unknown WHICH=${WHICH:-}"; exit 2 ;;
esac
echo "done $(date)"
