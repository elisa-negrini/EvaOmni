#!/bin/bash
# Test of the multi-request fix (custom/vllm_patch, --max-num-seqs > 1; custom/NOTE.md "Several
# requests per engine step"). Same settings as the reference qwen3omni_av_greedy_full_lp
# (max_num_seqs=1): greedy, max_tokens 2048, --answer-logprobs. Run name:
# qwen3omni_av_greedy_<SUBSET>_mns<MNS>[-audit][-<TAG>]. Compare with:
#   python custom/tools/compare_runs.py qwen3omni_av_greedy_full_lp RUN
#   sbatch --export=ALL,MNS=8,AUDIT=1 custom/slurm/mns.sbatch           (check50; also counts the steps
#                                                     where the original vLLM merge would be wrong)
#   sbatch --export=ALL,MNS=8,SUBSET=sub200 custom/slurm/mns.sbatch     (SUBSET=full: add --time=8:00:00)
#   MNS=1 BS=4: the unpatched max_num_seqs=1 baseline, for timing
#SBATCH --job-name=mns
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --output=custom/slurm/logs/%j_mns.out
set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
MNS=${MNS:?set MNS}
SUBSET=${SUBSET:-check50}
NAME="qwen3omni_av_greedy_${SUBSET}_mns${MNS}${AUDIT:+-audit}${TAG:+-$TAG}"
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, $NAME, $(date)"
[ "${AUDIT:-}" = 1 ] && export EVAOMNI_MM_MERGE_AUDIT=1
python custom/run_qwen_omni.py --run-name "$NAME" --input-mode av --subset "$SUBSET" --decoding greedy \
    --max-tokens 2048 --answer-logprobs --max-num-seqs "$MNS" --batch-size "${BS:-$MNS}" \
    --description "Test of custom/vllm_patch: max_num_seqs=$MNS, batch_size ${BS:-$MNS}${AUDIT:+, audit of the original vLLM merge}; otherwise as qwen3omni_av_greedy_full_lp (same settings, max_num_seqs=1)"
echo "exit $? $(date)"
