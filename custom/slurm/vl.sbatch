#!/bin/bash
# E5 (2026-12-07), "deaf" model: Qwen3-VL-8B-Instruct (no audio input), custom/run_qwen3vl.py.
# Deterministic, greedy, --answer-logprobs, max_tokens 2048 free / 8192 json (as E4).
# RUNS = space-separated list, run one after the other in this job; each item is MODE-FMT with
#   MODE = v          frames only, video_only prompt (same frames as qwen3omni_v_*)
#        | vavprompt  frames only, video_audio prompt (asks for audio evidence it cannot hear)
#        | t          question and options only, text_only prompt
#   FMT  = free | json
# SUBSET (default full). A run whose folder already exists is resumed (--resume). MNS overrides
# max_num_seqs (and batch size) and adds _mnsN to the name (test only).
# Run names: qwen3vl8b_<v|v-avprompt|t>_greedy[-json]_<SUBSET>_lp[_mnsN]
# The weights are only on coruscant's local disk. Launch from the login node, in the repo:
#     sbatch --export=ALL,RUNS="v-free t-free",SUBSET=check50 custom/slurm/vl.sbatch
#SBATCH --job-name=vl
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=custom/slurm/logs/%j_vl.out
#SBATCH --open-mode=append
#SBATCH --requeue

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
SUBSET=${SUBSET:-full}
MNS=${MNS:-8}
echo "job ${SLURM_JOB_ID:-} on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}, RUNS=${RUNS:-} SUBSET=$SUBSET MNS=$MNS, $(date)"
[ -n "${SLURM_JOB_ID:-}" ] && scontrol -d show job "$SLURM_JOB_ID" | grep -o "GRES=[^ ]*"

run() {  # run MODE-FMT
    local item=$1 mode fmt fmtopts tag fdesc name imode label
    mode=${item%-*}; fmt=${item##*-}
    case $fmt in
        free) fmtopts="--max-tokens 2048"; tag="greedy"; fdesc="free output, max_tokens 2048" ;;
        json) fmtopts="--constrained json --max-tokens 8192"; tag="greedy-json"; fdesc="--constrained json, max_tokens 8192" ;;
        *) echo "unknown format in $item"; return 2 ;;
    esac
    case $mode in
        v) imode=v; label="frames only, video_only prompt (same frames as qwen3omni_v)" ;;
        vavprompt) imode=v-avprompt; label="frames only, video_audio prompt (asks for audio evidence it cannot hear)" ;;
        t) imode=t; label="text only (question and options), text_only prompt" ;;
        *) echo "unknown mode in $item"; return 2 ;;
    esac
    local suffix=""; [ "$MNS" != 8 ] && suffix="_mns$MNS"
    name="qwen3vl8b_${imode}_${tag}_${SUBSET}_lp${suffix}"
    local desc="E5 deaf model Qwen3-VL-8B-Instruct, deterministic: $label; greedy, $fdesc, --answer-logprobs, $SUBSET"
    local common="--input-mode $imode --decoding greedy --answer-logprobs --subset $SUBSET --max-num-seqs $MNS --batch-size $(( MNS > 4 ? MNS : 4 ))"
    if [ -d "custom/output/$name" ]; then
        python custom/run_qwen3vl.py --resume "$name" $common $fmtopts
    else
        python custom/run_qwen3vl.py --run-name "$name" $common $fmtopts --description "$desc"
    fi
    local rc=$?
    echo "run $name done (exit $rc) $(date)"
    return $rc
}
status=0
for item in ${RUNS:-}; do run "$item" || status=1; done
echo "done $(date)"
exit $status
