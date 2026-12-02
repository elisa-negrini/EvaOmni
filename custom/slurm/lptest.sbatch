#!/bin/bash
# Test of --answer-logprobs and --forced-answer-from (custom/answer_probs.py), 50 questions
# (subset check50), greedy, max_tokens 2048, deterministic settings (always on).
#   FORMAT=free (default)  three runs, one after the other on the same GPU:
#     ..._lptest-nolp    no logprobs                              (baseline)
#     ..._lptest-lp      --answer-logprobs                        (must equal -nolp token by token)
#     ..._lptest-forced  --forced-answer-from ..._lptest-lp       (generation must equal -lp; the forced
#                        p of the reference answer must match -lp's own p: same input, same text before
#                        the letter)
#   FORMAT=json  the same three runs with --constrained json.
# Launch from the login node, in the repo:
#     sbatch custom/slurm/lptest.sbatch                       (free format)
#     sbatch --export=ALL,FORMAT=json custom/slurm/lptest.sbatch
# Follow it:  squeue -u $USER      log: custom/slurm/logs/<jobid>_lptest.out
#SBATCH --job-name=lptest
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=custom/slurm/logs/%j_lptest.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, FORMAT=${FORMAT:-free}, $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

FORMAT=${FORMAT:-free}
if [ "$FORMAT" = json ]; then
    TAG="greedy-json"; EXTRA="--constrained json"; RUNS="nolp lp forced"
else
    TAG="greedy"; EXTRA=""; RUNS="nolp lp forced"
fi
BASE="qwen3omni_av_${TAG}_check50_lptest"
COMMON="--input-mode av --subset check50 --decoding greedy --max-tokens 2048 $EXTRA"
D="test of the answer-probability readout, check50, greedy, max_tokens 2048${EXTRA:+, $EXTRA}"

for r in $RUNS; do
    case $r in
        nolp)   OPT="";                                     DESC="no logprobs (baseline); $D" ;;
        lp)     OPT="--answer-logprobs";                    DESC="--answer-logprobs; $D" ;;
        forced) OPT="--forced-answer-from ${BASE}-lp";      DESC="--forced-answer-from ${BASE}-lp (same input: forced p must match); $D" ;;
    esac
    python custom/run_qwen_omni.py --run-name "${BASE}-${r}" $COMMON $OPT --description "$DESC"
    echo "run $r done (exit $?) $(date)"
done
echo "done $(date)"
