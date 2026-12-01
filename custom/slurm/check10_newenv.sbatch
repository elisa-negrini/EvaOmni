#!/bin/bash
# Test of the shared env (NFS) on coruscant, 10 questions, as a batch job (no
# interactive shell). Launch from the login node, in the repo:
#     sbatch custom/slurm/check10_newenv.sbatch
# Follow it:  squeue -u $USER      log: custom/slurm/logs/<jobid>_check10.out
#SBATCH --job-name=check10
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=custom/slurm/logs/%j_check10.out

set -euo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python custom/run_qwen_omni.py --run-name qwen3omni_av_greedy_check10_sbatch \
    --subset check10-l1 --input-mode av --decoding greedy --max-tokens 2048 \
    --description "Test of the new shared env (NFS) on coruscant, 10 questions, sbatch job"
echo "done $(date)"
