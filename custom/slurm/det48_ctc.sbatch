#!/bin/bash
# Determinism test with the Cut-To-The-Chase settings (coruscant:~/Cut-To-The-Chase):
# batch-invariant mode + FLASH_ATTN (already tested alone: det48_batchinv, 20/48 identical)
# + enforce_eager=True + global seeds / cudnn deterministic / CUBLAS_WORKSPACE_CONFIG.
# Two copies (-a, -b) with identical settings, one after the other on the same GPU,
# then the determinism report. Launch from the login node, in the repo:
#     sbatch custom/slurm/det48_ctc.sbatch
# Follow it:  squeue -u $USER      log: custom/slurm/logs/<jobid>_det48_ctc.out
#SBATCH --job-name=det48_ctc
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=custom/slurm/logs/%j_det48_ctc.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

COMMON="--subset det48 --decoding greedy --max-tokens 2048 --batch-invariant --enforce-eager --global-seeds"
D="determinism test with the Cut-To-The-Chase settings (batch-invariant + FLASH_ATTN + enforce_eager + global seeds), greedy, max_tokens 2048, 48 questions; run twice with identical settings"

for c in a b; do
    python custom/run_qwen_omni.py --run-name qwen3omni_av_greedy_det48_ctc-$c --input-mode av $COMMON \
        --description "Cut-To-The-Chase determinism settings, copy $c; $D"
    echo "copy $c done (exit $?) $(date)"
done

python custom/tools/determinism_report.py
echo "done $(date)"
