#!/bin/bash
# Determinism test across GPUs, Cut-To-The-Chase settings (--batch-invariant --enforce-eager
# --global-seeds; det48_ctc gave 48/48 identical on one GPU). Four copies of sub200 (200
# questions) with identical settings, in parallel, one per GPU:
#   qwen3omni_av_greedy_sub200_ctc_g01-a  GPU 0     qwen3omni_av_greedy_sub200_ctc_g01-b  GPU 1
#   qwen3omni_av_greedy_sub200_ctc_g23-a  GPU 2     qwen3omni_av_greedy_sub200_ctc_g23-b  GPU 3
# determinism_report.py compares each pair (two different GPUs); all 4 copies can then be
# compared with each other. Launch from the login node, in the repo:
#     sbatch custom/slurm/sub200_ctc_4gpu.sbatch
# Follow it:  squeue -u $USER      log: custom/slurm/logs/<jobid>_sub200_ctc.out
#SBATCH --job-name=sub200_ctc
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=03:00:00
#SBATCH --output=custom/slurm/logs/%j_sub200_ctc.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, $(date)"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv

IFS=, read -r -a G <<< "$CUDA_VISIBLE_DEVICES"
if [ "${#G[@]}" -lt 4 ]; then echo "need 4 GPUs, got ${CUDA_VISIBLE_DEVICES}"; exit 1; fi

COMMON="--subset sub200 --decoding greedy --max-tokens 2048 --batch-invariant --enforce-eager --global-seeds"
D="determinism test across GPUs with the Cut-To-The-Chase settings (batch-invariant + FLASH_ATTN + enforce_eager + global seeds), greedy, max_tokens 2048, sub200; 4 copies with identical settings, one per GPU"

run_copy() {  # $1 = run name, $2 = GPU index, $3 = log tag
    CUDA_VISIBLE_DEVICES=$2 python custom/run_qwen_omni.py --run-name "$1" --input-mode av $COMMON \
        --description "$1 on GPU $2; $D" > "custom/slurm/logs/${SLURM_JOB_ID}_$3.out" 2>&1
    echo "$1 (GPU $2) done, exit $? $(date)"
}

run_copy qwen3omni_av_greedy_sub200_ctc_g01-a "${G[0]}" g0 &
run_copy qwen3omni_av_greedy_sub200_ctc_g01-b "${G[1]}" g1 &
run_copy qwen3omni_av_greedy_sub200_ctc_g23-a "${G[2]}" g2 &
run_copy qwen3omni_av_greedy_sub200_ctc_g23-b "${G[3]}" g3 &
wait

python custom/tools/determinism_report.py
echo "done $(date)"
