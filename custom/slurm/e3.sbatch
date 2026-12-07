#!/bin/bash
# E3: sufficiency of the GT evidence (keep only the evidence, mask the rest), its placebos and floor,
# plus GT masking (necessity) redone with the forced readout. custom/audio_mask.py + video_mask.py
# targets keep-evidence / keep-random / all / evidence / random; fills silence + black, pad 1 s.
# Reference = qwen3omni_av_greedy_full_lp: p(its answer | modified input) with --forced-answer-from.
# Greedy, free output, max_tokens 2048, --max-num-seqs 8 (same answers as 1, custom/NOTE.md).
# Choose with WHICH (SUBSET, default full; RESUME=1 continues the run folder of the same name):
#   sufficiency       keepev  keeprand  keepev-audio  keeprand-audio  keepev-video  keeprand-video  maskall
#   necessity         maskev-silence  maskrand-silence  vmaskev-black  vmaskrand-black
#   check50           keepev, keeprand, maskall on check50, one after the other
# Run names: qwen3omni_av-<WHICH>_greedy_<SUBSET>_lp
# Launch from the login node, in the repo:
#     sbatch --export=ALL,WHICH=check50 custom/slurm/e3.sbatch
#     sbatch --export=ALL,WHICH=keepev custom/slurm/e3.sbatch
#SBATCH --job-name=e3
#SBATCH --partition=coruscant
#SBATCH --account=staff
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=custom/slurm/logs/%j_e3.out

set -uo pipefail
cd /nfs/data_lambda/enegrini/EvaOmni
source /nfs/data_lambda/enegrini/miniconda3/etc/profile.d/conda.sh
conda activate av_env
REF=qwen3omni_av_greedy_full_lp
SUBSET=${SUBSET:-full}
echo "job $SLURM_JOB_ID on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, WHICH=${WHICH:-} SUBSET=$SUBSET, $(date)"

COMMON="--input-mode av --decoding greedy --max-tokens 2048 --max-num-seqs 8 --batch-size 8
        --forced-answer-from $REF --mask-fill silence --video-fill black --mask-pad 1.0 --video-mask-pad 1.0"
run() {  # run WHICH SUBSET
    local w=$1 sub=$2 a v desc
    case $w in
        keepev)          a=keep-evidence v=keep-evidence desc="Sufficiency: audio kept only in the GT audio evidence, frames only in the GT visual evidence" ;;
        keeprand)        a=keep-random   v=keep-random   desc="Sufficiency placebo: audio and frames kept only in random segments with the GT lengths, outside the GT" ;;
        keepev-audio)    a=keep-evidence v=all           desc="Sufficiency of audio: audio kept only in the GT audio evidence, all frames black" ;;
        keeprand-audio)  a=keep-random   v=all           desc="Sufficiency of audio, placebo: audio kept only in random segments with the GT lengths, all frames black" ;;
        keepev-video)    a=all           v=keep-evidence desc="Sufficiency of video: frames kept only in the GT visual evidence, all audio silent" ;;
        keeprand-video)  a=all           v=keep-random   desc="Sufficiency of video, placebo: frames kept only in random segments with the GT lengths, all audio silent" ;;
        maskall)         a=all           v=all           desc="Floor: all audio silent, all frames black (same length and timing)" ;;
        maskev-silence)  a=evidence      v=none          desc="Necessity: GT audio evidence silenced" ;;
        maskrand-silence) a=random       v=none          desc="Necessity placebo: random audio segments with the GT lengths silenced" ;;
        vmaskev-black)   a=none          v=evidence      desc="Necessity: GT visual evidence frames black" ;;
        vmaskrand-black) a=none          v=random        desc="Necessity placebo: random frame segments with the GT lengths black" ;;
        *) echo "unknown WHICH=$w"; exit 2 ;;
    esac
    local name="qwen3omni_av-${w}_greedy_${sub}_lp"
    local opts="--subset $sub --audio-mask $a --video-mask $v"
    if [ "${RESUME:-0}" = 1 ]; then
        python custom/run_qwen_omni.py --resume "$name" $COMMON $opts
    else
        python custom/run_qwen_omni.py --run-name "$name" $COMMON $opts \
            --description "E3 $desc (pad 1 s, silence / black), $sub; forced readout of $REF's answer"
    fi
    echo "run $name done (exit $?) $(date)"
}
case "${WHICH:-}" in
    check50) for w in keepev keeprand maskall; do run $w check50; done ;;
    *)       run "${WHICH:-}" "$SUBSET" ;;
esac
echo "done $(date)"
