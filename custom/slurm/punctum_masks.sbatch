#!/bin/bash
# CPU-only job (no GPU): generates the six PunctumOmni mask sets with custom/punctum_masks.py
# (one masked video per question; ffmpeg + decord). On the login node it was ~10x slower (shared, 8 cores).
# Sets in the order the mask runs need them; each set is complete when its masks.jsonl exists.
# Launch from the login node, in the repo:   sbatch custom/slurm/punctum_masks.sbatch
#SBATCH --job-name=pmasks
#SBATCH --partition=gpupart
#SBATCH --account=staff
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=custom/slurm/logs/%j_pmasks.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
export TMPDIR=/nfs/data_lambda/enegrini/tmp
echo "job $SLURM_JOB_ID on $(hostname), $SLURM_CPUS_PER_TASK CPUs, $(date)"
for s in ${SETS:-own-punctum3 own-base own-placebo-punctum3 own-placebo-base gt gt-placebo}; do
    echo "== $s $(date)"
    /nfs/data_lambda/enegrini/miniconda3/envs/av_env/bin/python custom/punctum_masks.py --set $s \
        --workers $((SLURM_CPUS_PER_TASK - 2)) || echo "FAILED $s"
done
echo "done $(date)"
